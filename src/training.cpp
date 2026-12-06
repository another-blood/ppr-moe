#include "ppr/training.hpp"

#include "training_db.hpp"
#include "training_files.hpp"

#include <algorithm>
#include <cmath>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#include <numeric>
#include <set>
#include <sstream>

namespace ppr {
namespace {

using training_db::execute;
using training_db::Statement;
using training_db::Transaction;
using training_files::digest;
using training_files::identifier;
namespace fs = std::filesystem;

constexpr std::size_t maximum_shard = 32 * 1024 * 1024;
constexpr std::size_t database_reserve = 8 * 1024 * 1024;

const char * schema = R"SQL(
CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS streams(
    id TEXT PRIMARY KEY, family TEXT NOT NULL, purpose INTEGER NOT NULL, origin INTEGER NOT NULL,
    pinned INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS shards(
    id TEXT PRIMARY KEY, stream TEXT NOT NULL REFERENCES streams(id),
    first INTEGER NOT NULL, last INTEGER NOT NULL, bytes INTEGER NOT NULL, available INTEGER NOT NULL DEFAULT 1,
    recorded INTEGER NOT NULL DEFAULT (unixepoch()));
CREATE INDEX IF NOT EXISTS stream_shards ON shards(stream,first);
CREATE TABLE IF NOT EXISTS shard_keys(
    id INTEGER PRIMARY KEY, hash TEXT NOT NULL UNIQUE REFERENCES shards(id));
CREATE TABLE IF NOT EXISTS windows(
    id INTEGER PRIMARY KEY, shard INTEGER NOT NULL REFERENCES shard_keys(id), site INTEGER NOT NULL,
    first INTEGER NOT NULL, last INTEGER NOT NULL, phase INTEGER NOT NULL,
    target_first INTEGER NOT NULL, target_last INTEGER NOT NULL, position INTEGER NOT NULL,
    UNIQUE(shard,site,first));
CREATE INDEX IF NOT EXISTS window_position ON windows(position,site);
CREATE TABLE IF NOT EXISTS jobs(
    id TEXT PRIMARY KEY, scope TEXT NOT NULL, mode INTEGER NOT NULL, base TEXT NOT NULL,
    state TEXT NOT NULL, rate REAL NOT NULL, maximum INTEGER NOT NULL,
    first INTEGER NOT NULL, last INTEGER NOT NULL, fresh INTEGER NOT NULL,
    steps INTEGER NOT NULL DEFAULT 0, targets INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 1, loss REAL NOT NULL DEFAULT 0, artifact TEXT NOT NULL DEFAULT '',
    checkpoint TEXT NOT NULL DEFAULT '', qualified INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS selection(
    job TEXT NOT NULL REFERENCES jobs(id), ordinal INTEGER NOT NULL,
    window INTEGER NOT NULL REFERENCES windows(id), PRIMARY KEY(job,ordinal), UNIQUE(job,window));
CREATE TABLE IF NOT EXISTS ledger(
    scope TEXT NOT NULL, window INTEGER NOT NULL REFERENCES windows(id), job TEXT NOT NULL,
    state TEXT NOT NULL, PRIMARY KEY(scope,window));
CREATE TABLE IF NOT EXISTS training_observation(
    job TEXT NOT NULL REFERENCES jobs(id), window INTEGER NOT NULL REFERENCES windows(id),
    target INTEGER NOT NULL, PRIMARY KEY(job,window,target));
CREATE TABLE IF NOT EXISTS manual_supervision(
    scope TEXT NOT NULL, window INTEGER NOT NULL REFERENCES windows(id), target INTEGER NOT NULL,
    PRIMARY KEY(scope,window,target));
CREATE TABLE IF NOT EXISTS selection_mask(
    job TEXT NOT NULL REFERENCES jobs(id), window INTEGER NOT NULL REFERENCES windows(id), target INTEGER NOT NULL,
    PRIMARY KEY(job,window,target));
CREATE TABLE IF NOT EXISTS artifacts(
    id TEXT PRIMARY KEY, base TEXT NOT NULL, bytes INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS exposure(
    artifact TEXT NOT NULL REFERENCES artifacts(id), family TEXT NOT NULL, PRIMARY KEY(artifact,family));
CREATE TABLE IF NOT EXISTS evaluations(
    id INTEGER PRIMARY KEY, job TEXT NOT NULL REFERENCES jobs(id), windows INTEGER NOT NULL,
    families INTEGER NOT NULL, targets INTEGER NOT NULL, recall REAL NOT NULL,
    traditional REAL NOT NULL, active REAL, independent INTEGER NOT NULL, qualified INTEGER NOT NULL);
)SQL";

struct Window {
    std::int64_t id;
    std::string shard, stream, family;
    std::size_t site, first, last;
    std::uint64_t position_first;
};

std::int64_t position_limit(std::size_t n) {
    return static_cast<std::int64_t>(std::min<std::size_t>(n, INT64_MAX));
}

std::string spec_key(const GruSpec & spec, const TrainingLimits & limits) {
    std::ostringstream out;
    out << spec.routes.model.size() << ':' << spec.routes.model << ':' << spec.embedding << ':' << spec.hidden
        << ':' << spec.horizon << ':' << limits.warmup << ':' << limits.unroll;
    for (std::size_t s = 0; s < spec.routes.experts.size(); ++s) {
        out << ':' << spec.routes.experts[s] << ':' << spec.routes.top_k[s];
    }
    return digest(out.str());
}

std::size_t count_hits(const Candidates & candidates, const ExpertSet & expected) {
    return std::count_if(candidates.begin(), candidates.end(), [&](const auto & candidate) {
        return std::binary_search(expected.begin(), expected.end(), candidate.expert);
    });
}

// Shard hashes resolve ties exactly as in the previous text window key.
template <typename Receive>
void window_pages(Statement & query, int bindings, int cursor_column, std::size_t maximum, Receive receive) {
    std::int64_t position = -1, site = -1;
    std::string shard;
    constexpr std::size_t page_size = 64;
    for (std::size_t seen = 0; seen < maximum;) {
        const auto limit = std::min(page_size, maximum - seen);
        query.integer(bindings, position).integer(bindings + 1, site)
            .text(bindings + 2, shard).integer(bindings + 3, limit);
        std::size_t count = 0;
        while (query.row()) {
            receive(query);
            position = query.integer(cursor_column);
            site = query.integer(cursor_column + 1);
            shard = query.text(cursor_column + 2);
            ++count;
        }
        query.reset();
        if (count < limit) {
            break;
        }
        seen += count;
    }
}

} // namespace

struct TrainingStore::Impl {
    fs::path root;
    GruSpec spec;
    TrainingLimits limits;
    struct Lock {
        int fd = -1;
        ~Lock() { if (fd != -1) close(fd); }
    } writer;
    std::unique_ptr<sqlite3, decltype(&sqlite3_close)> db{nullptr, sqlite3_close};
    mutable std::mutex mutex;
    std::string resident_job;
    std::optional<TrainingStatus> live;
    std::vector<std::pair<std::int64_t, std::vector<std::uint64_t>>> live_observations;
    std::unique_ptr<TinyGru> candidate;

    Impl(fs::path directory, GruSpec shape, TrainingLimits bounds,
         const StoreRecoveryBudget * recovery_budget = nullptr,
         StoreRecoveryReport * recovery_report = nullptr)
        : root(std::move(directory)), spec(std::move(shape)), limits(bounds) {
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        const bool bounded = (recovery_budget != nullptr);
        const auto deadline = bounded ? (start + recovery_budget->time_limit) : Clock::time_point::max();
        const auto budget_expired = [&]() -> bool {
            return bounded && Clock::now() >= deadline;
        };
        const auto remaining_ms = [&]() -> int {
            if (!bounded) {
                return 200;
            }
            const auto now = Clock::now();
            if (now >= deadline) {
                return 0;
            }
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            return static_cast<int>(std::clamp<std::int64_t>(ms, 1, 200));
        };

        spec.parameters();
        if (limits.store_bytes < 2 * database_reserve || limits.store_bytes > INT64_MAX ||
            !limits.job_windows || limits.job_windows > 1024 || !limits.unroll || limits.unroll > 128 ||
            limits.warmup > 128 || !limits.minimum_windows || limits.minimum_windows > limits.job_windows ||
            !limits.fresh_trigger || !limits.queued_jobs || limits.queued_jobs > 1024) {
            throw std::invalid_argument("invalid CPU training limits");
        }
        fs::create_directories(root / "routes");
        fs::create_directories(root / "weights");
        fs::create_directories(root / "checkpoints");
        writer.fd = open((root / "writer.lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
        if (writer.fd == -1 || flock(writer.fd, LOCK_EX | LOCK_NB) != 0) {
            throw std::runtime_error("training store already in use or writer lock unavailable");
        }
        sqlite3 * pointer = nullptr;
        const auto code = sqlite3_open_v2((root / "catalog.sqlite3").c_str(), &pointer,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, nullptr);
        db.reset(pointer);
        if (code != SQLITE_OK) {
            throw std::runtime_error(pointer ? sqlite3_errmsg(pointer) : "open training catalog");
        }
        sqlite3_busy_timeout(pointer, remaining_ms());
        execute(pointer, "PRAGMA foreign_keys=ON; PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;"
                         "PRAGMA temp_store=MEMORY; PRAGMA cache_size=-2048; PRAGMA wal_autocheckpoint=64;");
        if (bounded) {
            Statement qc(pointer, "PRAGMA quick_check(1)");
            if (!qc.row() || qc.text(0) != "ok") {
                throw std::runtime_error("training catalog quick_check failed");
            }
            if (budget_expired()) {
                if (recovery_report) {
                    recovery_report->budget_exhausted = true;
                }
                throw std::runtime_error("startup recovery time budget exhausted");
            }
        }
        const auto page_size = [&] {
            Statement query(pointer, "PRAGMA page_size");
            query.row();
            return query.integer(0);
        }();
        const auto cap = "PRAGMA max_page_count=" + std::to_string(limits.store_bytes / page_size);
        execute(pointer, cap.c_str());
        execute(pointer, "PRAGMA journal_size_limit=1048576;");
        {
            Transaction transaction(pointer);
            execute(pointer, "CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL)");
            const auto key = spec_key(spec, limits);
            Statement(pointer, "INSERT OR IGNORE INTO metadata VALUES('schema','6'),('spec',?1),('active',''),"
                               "('rollback',''),('lock','0'),('compact_pending','0')").text(1, key).done();
            if (meta("spec") != key) {
                throw std::runtime_error("training store model or window recipe mismatch");
            }
            const auto version = meta("schema");
            if (version == "3") {
                execute(pointer, "ALTER TABLE jobs ADD COLUMN attempts INTEGER NOT NULL DEFAULT 1;");
            }
            if (version == "3" || version == "4") {
                execute(pointer, "ALTER TABLE streams ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0;"
                                 "ALTER TABLE shards ADD COLUMN recorded INTEGER NOT NULL DEFAULT 0;");
            }
            if (version == "3" || version == "4" || version == "5") {
                migrate_catalog();
            } else if (version != "6") {
                throw std::runtime_error("unsupported training store schema");
            }
            execute(pointer, schema);
            transaction.commit();
        }
        if (meta("compact_pending") == "1" && !budget_expired()) {
            execute(pointer, "PRAGMA wal_checkpoint(TRUNCATE)");
            const auto bytes = fs::file_size(root / "catalog.sqlite3");
            // VACUUM may need both a rebuilt database and its journal alongside the existing store.
            if (used_space() <= limits.store_bytes &&
                    bytes <= (limits.store_bytes - used_space()) / 2 &&
                    bytes <= fs::space(root).available / 2) {
                execute(pointer, "VACUUM");
                execute(pointer, "PRAGMA wal_checkpoint(TRUNCATE)");
                set("compact_pending", "0");
            }
        }
        if (bounded) {
            const std::size_t max_scan = std::max<std::size_t>(1, recovery_budget->scan_limit);
            clean_orphans(max_scan, deadline, recovery_report);
            if (budget_expired()) {
                if (recovery_report) {
                    recovery_report->budget_exhausted = true;
                }
                throw std::runtime_error("startup recovery time budget exhausted");
            }
            const std::size_t scanned_so_far = recovery_report ? recovery_report->scanned_entries : 0;
            const std::size_t shard_budget = scanned_so_far < max_scan ? (max_scan - scanned_so_far) : 0;
            verify_committed_shards(shard_budget, deadline, recovery_report);
            if (budget_expired()) {
                if (recovery_report) {
                    recovery_report->budget_exhausted = true;
                }
                throw std::runtime_error("startup recovery time budget exhausted");
            }
        } else {
            clean_orphans(4096, Clock::time_point::max(), nullptr);
        }
    }

    void migrate_catalog() {
        constexpr const char * dependents[] = {
            "selection", "ledger", "training_observation", "manual_supervision", "selection_mask"
        };
        for (const auto * table : dependents) {
            const auto sql = std::string("ALTER TABLE ") + table + " RENAME TO " + table + "_old";
            execute(handle(), sql.c_str());
        }
        execute(handle(), "ALTER TABLE windows RENAME TO windows_old");
        execute(handle(), schema);
        execute(handle(), R"SQL(
INSERT INTO shard_keys(hash) SELECT id FROM shards ORDER BY rowid;
INSERT INTO windows
SELECT w.rowid,k.id,w.site,w.first,w.last,w.phase,w.target_first,w.target_last,s.first+w.first
FROM windows_old w JOIN shard_keys k ON k.hash=w.shard JOIN shards s ON s.id=w.shard;
INSERT INTO selection SELECT x.job,x.ordinal,w.rowid FROM selection_old x JOIN windows_old w ON w.id=x.window;
INSERT INTO ledger SELECT x.scope,w.rowid,x.job,x.state FROM ledger_old x JOIN windows_old w ON w.id=x.window;
INSERT INTO training_observation SELECT x.job,w.rowid,x.target FROM training_observation_old x JOIN windows_old w ON w.id=x.window;
INSERT INTO manual_supervision SELECT x.scope,w.rowid,x.target FROM manual_supervision_old x JOIN windows_old w ON w.id=x.window;
INSERT INTO selection_mask SELECT x.job,w.rowid,x.target FROM selection_mask_old x JOIN windows_old w ON w.id=x.window;
)SQL");
        for (const auto * table : dependents) {
            const auto count = std::string("SELECT (SELECT count(*) FROM ") + table +
                ")=(SELECT count(*) FROM " + table + "_old)";
            Statement equal(handle(), count.c_str());
            if (!equal.row() || !equal.integer(0)) {
                throw std::runtime_error("training catalog migration would lose window references");
            }
        }
        Statement windows_equal(handle(), "SELECT (SELECT count(*) FROM windows)=(SELECT count(*) FROM windows_old)");
        if (!windows_equal.row() || !windows_equal.integer(0)) {
            throw std::runtime_error("training catalog migration would lose windows");
        }
        windows_equal.reset();
        for (const auto * table : dependents) {
            const auto sql = std::string("DROP TABLE ") + table + "_old";
            execute(handle(), sql.c_str());
        }
        execute(handle(), "DROP TABLE windows_old");
        set("schema", "6");
        set("compact_pending", "1");
    }

    void clean_orphans(std::size_t scan_limit,
                       std::chrono::steady_clock::time_point deadline,
                       StoreRecoveryReport * report) {
        std::size_t checked = 0;
        for (const auto * directory : {"routes", "weights", "checkpoints"}) {
            std::error_code ec;
            for (const auto & file : fs::directory_iterator(root / directory, ec)) {
                if (checked >= scan_limit || std::chrono::steady_clock::now() >= deadline) {
                    return;
                }
                ++checked;
                if (report) {
                    ++report->scanned_entries;
                }
                if (!file.is_regular_file(ec)) {
                    continue;
                }
                const auto name = file.path().filename().string();
                bool orphan = name.rfind(".pending-", 0) == 0 && name.size() == 15;
                const auto id = file.path().stem().string();
                const std::string_view folder(directory);
                const auto extension = folder == "routes" ? ".ppr" : ".safetensors";
                if (id.size() == 64 && file.path().extension() == extension &&
                        id.find_first_not_of("0123456789abcdef") == id.npos) {
                    const auto * sql = folder == "routes" ? "SELECT 1 FROM shards WHERE id=?1 AND available=1" :
                        folder == "weights" ? "SELECT 1 FROM artifacts WHERE id=?1" :
                                             "SELECT 1 FROM jobs WHERE checkpoint=?1";
                    orphan = !Statement(handle(), sql).text(1, id).row();
                }
                if (orphan) {
                    std::error_code error;
                    if (fs::remove(file.path(), error) && !error && report) {
                        ++report->orphans_removed;
                    }
                }
            }
        }
    }

    void verify_committed_shards(std::size_t scan_budget,
                                 std::chrono::steady_clock::time_point deadline,
                                 StoreRecoveryReport * report) {
        if (scan_budget == 0) {
            return;
        }
        Statement query(handle(), "SELECT id, bytes FROM shards WHERE available=1 ORDER BY rowid LIMIT ?1");
        query.integer(1, static_cast<std::int64_t>(scan_budget));
        std::vector<std::string> bad_ids;
        while (query.row()) {
            if (std::chrono::steady_clock::now() >= deadline) {
                break;
            }
            if (report) {
                ++report->scanned_entries;
            }
            const auto id = query.text(0);
            const auto expected_bytes = static_cast<std::uint64_t>(std::max<std::int64_t>(0, query.integer(1)));
            const auto p = shard(id);
            std::error_code ec;
            if (!fs::exists(p, ec) || ec) {
                bad_ids.push_back(id);
                if (report) {
                    ++report->missing_shards_isolated;
                }
            } else if (!fs::is_regular_file(p, ec) || ec || fs::file_size(p, ec) != expected_bytes || ec) {
                bad_ids.push_back(id);
                if (report) {
                    ++report->corrupt_shards_isolated;
                }
            }
        }
        query.reset();
        if (!bad_ids.empty()) {
            Transaction tx(handle());
            Statement mark(handle(), "UPDATE shards SET available=0 WHERE id=?1");
            for (const auto & id : bad_ids) {
                mark.text(1, id).done();
                mark.reset();
            }
            tx.commit();
            if (report) {
                report->degraded = true;
                report->isolated_scope = "unreadable_shards";
                report->reason = "isolated missing or corrupt route shards while preserving committed catalog";
            }
        }
    }

    sqlite3 * handle() const { return db.get(); }

    std::string meta(const char * key) const {
        Statement read(handle(), "SELECT value FROM metadata WHERE key=?1");
        if (!read.text(1, key).row()) {
            throw std::runtime_error("missing training store metadata");
        }
        return read.text(0);
    }

    void set(const char * key, std::string_view value) {
        Statement(handle(), "UPDATE metadata SET value=?1 WHERE key=?2").text(1, value).text(2, key).done();
    }

    fs::path path(std::string_view id, const char * directory, const char * extension) const {
        if (!identifier(id)) {
            throw std::invalid_argument("invalid immutable training object ID");
        }
        return root / directory / (std::string(id) + extension);
    }

    fs::path artifact(std::string_view id) const { return path(id, "weights", ".safetensors"); }
    fs::path checkpoint(std::string_view id) const { return path(id, "checkpoints", ".safetensors"); }
    fs::path shard(std::string_view id) const { return path(id, "routes", ".ppr"); }

    std::uintmax_t used_space() const {
        std::uintmax_t catalog = 0;
        for (const auto * name : {"catalog.sqlite3", "catalog.sqlite3-wal", "catalog.sqlite3-shm", "catalog.sqlite3-journal"}) {
            if (fs::exists(root / name)) {
                catalog += fs::file_size(root / name);
            }
        }
        auto used = std::max<std::uintmax_t>(database_reserve, catalog);
        for (const auto * directory : {"routes", "weights", "checkpoints"}) {
            for (const auto & file : fs::directory_iterator(root / directory)) {
                if (file.is_regular_file()) {
                    const auto size = file.file_size();
                    if (size > UINTMAX_MAX - used) {
                        throw std::runtime_error("training store size overflow");
                    }
                    used += size;
                }
            }
        }
        return used;
    }

    void space(std::size_t bytes, bool reclaim_routes = false) {
        if (bytes > limits.store_bytes) {
            throw std::runtime_error("training object exceeds store capacity");
        }
        auto used = used_space();
        const auto remaining = limits.store_bytes - bytes;
        if (used <= remaining) {
            return;
        }
        if (!reclaim_routes) {
            throw std::runtime_error("training store capacity exhausted");
        }
        constexpr std::size_t max_reclaim = 64;
        std::vector<std::string> victims;
        {
            Statement rows(handle(),
                "SELECT s.id FROM shards s JOIN streams t ON t.id=s.stream "
                "WHERE s.available=1 AND t.pinned=0 AND NOT EXISTS ("
                "SELECT 1 FROM windows w JOIN selection x ON x.window=w.id JOIN jobs j ON j.id=x.job "
                "JOIN shard_keys k ON k.id=w.shard WHERE k.hash=s.id AND j.state IN ('queued','running','paused')) "
                "ORDER BY s.recorded,s.rowid LIMIT ?1");
            rows.integer(1, max_reclaim);
            while (rows.row() && used > remaining) {
                const auto id = rows.text(0);
                const auto file = shard(id);
                const auto size = fs::exists(file) ? fs::file_size(file) : 0;
                used -= std::min(used, size);
                victims.push_back(id);
            }
        }
        if (used > remaining) {
            throw std::runtime_error("training store capacity exhausted or routes protected");
        }
        Transaction transaction(handle());
        for (const auto & victim : victims) {
            Statement(handle(), "UPDATE shards SET available=0 WHERE id=?1").text(1, victim).done();
        }
        // Old selection and ledger facts survive eviction. The catalog makes
        // shards unavailable before unlink, so a crash cannot expose missing data.
        transaction.commit();
        for (const auto & victim : victims) {
            fs::remove(shard(victim));
        }
        if (used_space() > remaining) {
            throw std::runtime_error("training store could not reclaim enough physical bytes");
        }
    }

    std::vector<RoutePosition> read_shard(const std::string & id) const {
        const auto data = training_files::read(shard(id), maximum_shard);
        if (digest(data) != id) {
            throw std::runtime_error("immutable route shard hash mismatch");
        }
        return training_files::decode(spec.routes, data);
    }

    TrainingStatus status(std::string_view id) const {
        if (live && live->id == id) {
            return *live;
        }
        Statement query(handle(), "SELECT state,base,artifact,steps,targets,loss,"
            "(SELECT count(*) FROM selection WHERE job=jobs.id),attempts FROM jobs WHERE id=?1");
        if (!query.text(1, id).row()) {
            throw std::invalid_argument("unknown training job");
        }
        return {std::string(id), query.text(0), query.text(1), query.text(2),
                static_cast<std::size_t>(query.integer(6)), static_cast<std::size_t>(query.integer(3)),
                static_cast<std::size_t>(query.integer(4)), query.real(5), static_cast<std::size_t>(query.integer(7))};
    }

    static Window window(Statement & query) {
        return {query.integer(0), query.text(1), query.text(2), query.text(3),
                static_cast<std::size_t>(query.integer(4)), static_cast<std::size_t>(query.integer(5)),
                static_cast<std::size_t>(query.integer(6)),
                static_cast<std::uint64_t>(query.integer(7))};
    }

    Window selected(std::string_view job, std::size_t index) const {
        Statement row(handle(),
            "SELECT w.id,s.id,s.stream,t.family,w.site,w.first,w.last,s.first "
            "FROM selection x JOIN windows w ON w.id=x.window JOIN shard_keys k ON k.id=w.shard JOIN shards s ON s.id=k.hash "
            "JOIN streams t ON t.id=s.stream WHERE x.job=?1 AND x.ordinal=?2 AND s.available=1");
        if (!row.text(1, job).integer(2, index).row()) {
            throw std::runtime_error("training selection dependency missing");
        }
        return window(row);
    }

    GruExample example(const Window & item, const std::vector<RoutePosition> & route) const {
        GruExample sample{item.site, {}, {}, {}};
        if (item.site >= spec.routes.experts.size() || item.first >= item.last ||
            item.last > route.size() || item.first < limits.warmup) {
            throw std::runtime_error("training window extent invalid");
        }
        for (std::size_t i = item.first - limits.warmup; i < item.last; ++i) {
            if (!route[i].sites[item.site]) {
                throw std::runtime_error("gap in training window");
            }
            if (i && i > item.first - limits.warmup &&
                route[i].position != route[i - 1].position + 1) {
                throw std::runtime_error("discontinuous training window");
            }
            if (i < item.first) {
                sample.warmup.push_back(*route[i].sites[item.site]);
                continue;
            }
            sample.input.push_back(*route[i].sites[item.site]);
            auto & targets = sample.targets.emplace_back(spec.horizon);
            for (std::size_t h = 1; h <= spec.horizon && i + h < route.size(); ++h) {
                if (route[i + h].position != route[i].position + h || !route[i + h].sites[item.site]) {
                    break;
                }
                targets[h - 1] = route[i + h].sites[item.site];
            }
        }
        return sample;
    }

    std::size_t publish_weights(const TinyGru & model, const fs::path & file) {
        if (!fs::exists(file)) {
            space(model.weights().size() * 4 + 65536, true);
            training_files::publish(file, [&](const auto & temporary) { model.save(temporary); });
        }
        // This detects colliding names and interrupted or externally modified files.
        if (TinyGru::load(file, spec).identity() != model.identity()) {
            throw std::runtime_error("immutable training weights do not match their identity");
        }
        return fs::file_size(file);
    }

    void load_candidate(const TrainingStatus & job, const std::string & saved) {
        if (resident_job == job.id && candidate) {
            return;
        }
        if (candidate) {
            throw std::runtime_error("another job owns the resident training candidate");
        }
        if (saved.empty() && job.processed_steps != 0) {
            throw std::runtime_error("incomplete training checkpoint; explicit restart required");
        }
        if (!saved.empty()) {
            candidate = std::make_unique<TinyGru>(TinyGru::load(checkpoint(saved), spec));
            if (candidate->identity() != saved) {
                candidate.reset();
                throw std::runtime_error("checkpoint identity mismatch");
            }
        } else if (!job.base.empty()) {
            candidate = std::make_unique<TinyGru>(TinyGru::load(artifact(job.base), spec));
            if (candidate->identity() != job.base) {
                candidate.reset();
                throw std::runtime_error("fixed training base identity mismatch");
            }
        } else {
            candidate = std::make_unique<TinyGru>(spec, 1);
        }
        resident_job = job.id;
    }

    void release(std::string_view id) {
        if (resident_job == id) {
            candidate.reset();
            live.reset();
            live_observations.clear();
            resident_job.clear();
        }
    }

    void register_observations(std::string_view job) {
        Statement insert(handle(), "INSERT OR IGNORE INTO training_observation VALUES(?1,?2,?3)");
        for (const auto & [window, targets] : live_observations) {
            for (const auto position : targets) {
                insert.text(1, job).integer(2, window).integer(3, position).done();
                insert.reset();
            }
        }
    }

    void clean_checkpoint(const std::string & id) {
        if (id.empty()) {
            return;
        }
        Statement users(handle(), "SELECT count(*) FROM jobs WHERE checkpoint=?1");
        if (users.text(1, id).row() && users.integer(0) == 0) {
            std::error_code error;
            fs::remove(checkpoint(id), error);
        }
    }
};

TrainingStore::TrainingStore(const fs::path & directory, GruSpec spec, TrainingLimits limits)
    : impl_(std::make_unique<Impl>(directory, std::move(spec), limits)) {}

TrainingStore::TrainingStore(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

std::unique_ptr<TrainingStore> TrainingStore::open_with_recovery(
    const fs::path & directory, GruSpec spec,
    StoreRecoveryBudget budget, StoreRecoveryReport & report,
    TrainingLimits limits) noexcept {
    report = StoreRecoveryReport{};
    report.attempted = true;
    report.isolated_scope = "none";
    const auto t0 = std::chrono::steady_clock::now();
    const auto stamp_elapsed = [&] {
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        report.elapsed_ms = ms > 0 ? static_cast<std::uint64_t>(ms) : 0;
    };
    try {
        auto impl = std::make_unique<Impl>(directory, std::move(spec), limits, &budget, &report);
        stamp_elapsed();
        return std::unique_ptr<TrainingStore>(new TrainingStore(std::move(impl)));
    } catch (const std::exception & err) {
        stamp_elapsed();
        report.healthy = false;
        report.degraded = true;
        report.isolated_scope = "training_store";
        report.reason = err.what();
        return nullptr;
    } catch (...) {
        stamp_elapsed();
        report.healthy = false;
        report.degraded = true;
        report.isolated_scope = "training_store";
        report.reason = "unknown training store startup recovery failure";
        return nullptr;
    }
}

TrainingStore::~TrainingStore() = default;

const GruSpec & TrainingStore::spec() const { return impl_->spec; }

bool TrainingStore::record(std::string stream, std::string family, TrainingPurpose purpose,
                           TrainingOrigin origin, const std::vector<RoutePosition> & route) {
    return record_group(stream, family, purpose, origin, {std::cref(route)}) != 0;
}

std::size_t TrainingStore::record_batch(std::string stream, std::string family, TrainingPurpose purpose,
                                       TrainingOrigin origin, const std::vector<std::vector<RoutePosition>> & shards) {
    if (shards.empty() || shards.size() > record_batch_limit) {
        throw std::invalid_argument("invalid route capture batch size");
    }
    std::vector<std::reference_wrapper<const std::vector<RoutePosition>>> routes(shards.begin(), shards.end());
    return record_group(stream, family, purpose, origin, routes);
}

std::size_t TrainingStore::record_group(std::string_view stream, std::string_view family, TrainingPurpose purpose,
                                       TrainingOrigin origin,
                                       const std::vector<std::reference_wrapper<const std::vector<RoutePosition>>> & routes) {
    auto & s = *impl_;
    std::lock_guard lock(s.mutex);
    if (!identifier(stream) || !identifier(family) ||
        (purpose != TrainingPurpose::train && purpose != TrainingPurpose::holdout) ||
        (origin != TrainingOrigin::local && origin != TrainingOrigin::external)) {
        throw std::invalid_argument("invalid route stream or training purpose");
    }
    {
        Statement identity(s.handle(), "SELECT family,purpose,origin FROM streams WHERE id=?1");
        if (identity.text(1, stream).row() && (identity.text(0) != family ||
            identity.integer(1) != static_cast<int>(purpose) || identity.integer(2) != static_cast<int>(origin))) {
            throw std::runtime_error("route stream provenance conflict");
        }
    }
    struct Input {
        const std::vector<RoutePosition> & route;
        std::string data, hash;
        fs::path file;
        bool exists;
    };
    std::vector<Input> inputs;
    std::size_t bytes = 0;
    Statement known(s.handle(), "SELECT 1 FROM shards WHERE id=?1");
    Statement overlap(s.handle(), "SELECT 1 FROM shards WHERE stream=?1 AND first<=?2 AND last>=?3 LIMIT 1");
    for (const std::vector<RoutePosition> & route : routes) {
        auto data = training_files::encode(s.spec.routes, route);
        if (data.size() > maximum_shard || route.size() > 65536 / s.spec.routes.experts.size()) {
            throw std::invalid_argument("route shard byte or window-index work limit exceeded");
        }
        auto hash = digest(data);
        const bool duplicate = known.text(1, hash).row();
        known.reset();
        if (duplicate || std::any_of(inputs.begin(), inputs.end(), [&](const auto & item) { return hash == item.hash; })) {
            continue;
        }
        if (overlap.text(1, stream).integer(2, route.back().position).integer(3, route.front().position).row() ||
                std::any_of(inputs.begin(), inputs.end(), [&](const auto & item) {
                    return item.route.front().position <= route.back().position &&
                           item.route.back().position >= route.front().position;
                })) {
            throw std::runtime_error("route shard overlaps previously registered content");
        }
        overlap.reset();
        auto file = s.shard(hash);
        const bool exists = fs::exists(file);
        if (exists && training_files::read(file, maximum_shard) != data) {
            throw std::runtime_error("existing route file does not match its content identity");
        }
        bytes += exists ? 0 : data.size();
        inputs.push_back({route, std::move(data), std::move(hash), std::move(file), exists});
    }
    if (inputs.empty()) {
        return 0;
    }
    s.space(bytes, true);
    std::size_t recorded = 0;
    {
        Transaction transaction(s.handle());
        Statement(s.handle(), "INSERT OR IGNORE INTO streams(id,family,purpose,origin) VALUES(?1,?2,?3,?4)")
            .text(1, stream).text(2, family).integer(3, static_cast<int>(purpose)).integer(4, static_cast<int>(origin)).done();
        Statement add_shard(s.handle(), "INSERT INTO shards(id,stream,first,last,bytes,recorded)"
                                        " VALUES(?1,?2,?3,?4,?5,unixepoch())");
        Statement add_key(s.handle(), "INSERT INTO shard_keys(hash) VALUES(?1)");
        Statement add_window(s.handle(),
            "INSERT INTO windows(shard,site,first,last,phase,target_first,target_last,position)"
            " VALUES(?1,?2,?3,?4,?5,?6,?7,?8)");
        for (const auto & input : inputs) {
            const auto & route = input.route;
            add_shard.text(1, input.hash).text(2, stream).integer(3, route.front().position)
                .integer(4, route.back().position).integer(5, input.data.size()).done();
            add_shard.reset();
            add_key.text(1, input.hash).done();
            const auto shard = sqlite3_last_insert_rowid(s.handle());
            add_key.reset();
            for (std::size_t site = 0; site < s.spec.routes.experts.size(); ++site) {
                std::size_t begin = 0;
                while (begin < route.size()) {
                    if (!route[begin].sites[site]) {
                        ++begin;
                        continue;
                    }
                    auto end = begin + 1;
                    while (end < route.size() && route[end].sites[site] &&
                            route[end].position == route[end - 1].position + 1) {
                        ++end;
                    }
                    for (auto anchor = begin + s.limits.warmup; anchor + 1 < end; anchor += s.limits.unroll) {
                        const auto last = std::min(end - 1, anchor + s.limits.unroll);
                        add_window.integer(1, shard).integer(2, site).integer(3, anchor).integer(4, last)
                            .integer(5, static_cast<int>(route[anchor].phase)).integer(6, route[anchor + 1].position)
                            .integer(7, route[std::min(end - 1, last - 1 + s.spec.horizon)].position)
                            .integer(8, route.front().position + anchor).done();
                        add_window.reset();
                    }
                    begin = end;
                }
            }
            recorded += route.size();
        }
        for (auto & input : inputs) {
            if (!input.exists) {
                training_files::publish(input.file, input.data);
            }
        }
        transaction.commit();
    }
    return recorded;
}

TrainingStatus TrainingStore::admit(const TrainingSelection & request) {
    std::lock_guard lock(impl_->mutex);
    return admit_locked(request, nullptr);
}

TrainingStatus TrainingStore::admit_locked(const TrainingSelection & request, TrainingControl * control) {
    auto & s = *impl_;
    if (!identifier(request.id) || !identifier(request.scope) ||
        (request.mode != TrainingMode::automatic && request.mode != TrainingMode::manual &&
         request.mode != TrainingMode::external) ||
        (!request.base.empty() && !identifier(request.base)) ||
        !std::isfinite(request.learning_rate) || request.learning_rate <= 0 || request.learning_rate > 1 ||
        request.maximum_windows < s.limits.minimum_windows || request.maximum_windows > s.limits.job_windows ||
        request.first_target >= request.end_target || request.first_target >= INT64_MAX) {
        throw std::invalid_argument("invalid CPU training selection");
    }
    const bool automatic = request.mode == TrainingMode::automatic;
    Transaction transaction(s.handle());
    Statement existing(s.handle(), "SELECT scope,mode,base,rate,maximum,first,last FROM jobs WHERE id=?1");
    if (existing.text(1, request.id).row()) {
        if (existing.text(0) != request.scope || existing.integer(1) != static_cast<int>(request.mode) ||
            (!request.base.empty() && existing.text(2) != request.base) || existing.real(3) != request.learning_rate ||
            existing.integer(4) != static_cast<std::int64_t>(request.maximum_windows) ||
            existing.integer(5) != position_limit(request.first_target) || existing.integer(6) != position_limit(request.end_target)) {
            throw std::runtime_error("same job ID requested with different selection");
        }
        return s.status(request.id);
    }
    if (automatic) {
        Statement manual(s.handle(), "SELECT 1 FROM jobs WHERE scope=?1 AND mode=1 AND state IN ('queued','paused','running') LIMIT 1");
        if (manual.text(1, request.scope).row()) {
            throw std::runtime_error("manual control period is active");
        }
    }
    Statement queue(s.handle(), "SELECT count(*) FROM jobs WHERE state IN ('queued','running','paused')");
    queue.row();
    if (static_cast<std::size_t>(queue.integer(0)) >= s.limits.queued_jobs) {
        throw std::runtime_error("training queue capacity exhausted");
    }
    std::string base = request.base.empty() ? s.meta("active") : request.base;
    if (!base.empty()) {
        Statement known(s.handle(), "SELECT 1 FROM artifacts WHERE id=?1");
        if (!known.text(1, base).row()) {
            throw std::invalid_argument("unknown training base artifact");
        }
    }
    Statement choose(s.handle(),
        "SELECT w.id,w.position,w.site,s.id FROM windows w JOIN shard_keys k ON k.id=w.shard JOIN shards s ON s.id=k.hash JOIN streams t ON t.id=s.stream "
        "WHERE t.purpose=0 AND s.available=1 AND w.target_last>=?1 AND w.target_first<?2 "
        "AND (?3=0 OR (t.origin=0 AND NOT EXISTS(SELECT 1 FROM ledger l WHERE l.scope=?4 AND l.window=w.id) "
        "AND (SELECT count(*) FROM manual_supervision m WHERE m.scope=?4 AND m.window=w.id "
        "AND m.target>=?1 AND m.target<?2) < min(w.target_last,?2-1)-max(w.target_first,?1)+1)) "
        "AND w.position>=?5 AND (w.position,w.site,s.id)>(?5,?6,?7) "
        "ORDER BY w.position,w.site,s.id LIMIT ?8");
    choose.integer(1, position_limit(request.first_target)).integer(2, position_limit(request.end_target))
          .integer(3, automatic).text(4, request.scope);
    std::vector<std::int64_t> selected;
    window_pages(choose, 5, 1, request.maximum_windows,
                 [&](Statement & row) { selected.push_back(row.integer(0)); });
    if (selected.size() < s.limits.minimum_windows) {
        if (control) {
            return {};
        }
        throw std::runtime_error("not enough eligible training windows");
    }
    const auto permit = control ?
        control->claim(request.mode, false, selected.size() >= s.limits.fresh_trigger) : std::nullopt;
    if (control && !permit) {
        return {};
    }
    Statement(s.handle(), "INSERT INTO jobs(id,scope,mode,base,state,rate,maximum,first,last,fresh) "
              "VALUES(?1,?2,?3,?4,'queued',?5,?6,?7,?8,?9)")
        .text(1, request.id).text(2, request.scope).integer(3, static_cast<int>(request.mode)).text(4, base)
        .real(5, request.learning_rate).integer(6, request.maximum_windows).integer(7, position_limit(request.first_target))
        .integer(8, position_limit(request.end_target)).integer(9, selected.size() >= s.limits.fresh_trigger).done();
    for (std::size_t i = 0; i < selected.size(); ++i) {
        Statement(s.handle(), "INSERT INTO selection VALUES(?1,?2,?3)").text(1, request.id)
            .integer(2, i).integer(3, selected[i]).done();
        if (automatic) {
            Statement(s.handle(), "INSERT INTO ledger VALUES(?1,?2,?3,'assigned')")
                .text(1, request.scope).integer(2, selected[i]).text(3, request.id).done();
            Statement(s.handle(), "INSERT INTO selection_mask SELECT ?1,window,target FROM manual_supervision "
                "WHERE scope=?2 AND window=?3").text(1, request.id).text(2, request.scope).integer(3, selected[i]).done();
        }
    }
    transaction.commit();
    return s.status(request.id);
}

std::optional<TrainingStatus> TrainingStore::schedule(const TrainingSelection & automatic, TrainingControl & control) {
    if (automatic.mode != TrainingMode::automatic) {
        throw std::invalid_argument("scheduled admission requires an automatic recipe");
    }
    auto & s = *impl_;
    std::lock_guard lock(s.mutex);
    Statement current(s.handle(), "SELECT id FROM jobs WHERE scope=?1 AND state IN ('queued','paused','running') LIMIT 1");
    if (current.text(1, automatic.scope).row()) {
        return std::nullopt;
    }
    auto admitted = admit_locked(automatic, &control);
    return admitted.id.empty() ? std::nullopt : std::optional<TrainingStatus>(std::move(admitted));
}

std::optional<TrainingStatus> TrainingStore::run_next(TrainingControl & control) {
    auto & s = *impl_;
    std::lock_guard lock(s.mutex);
    std::string chosen;
    {
        Statement jobs(s.handle(),
            "SELECT id,mode,state,steps,fresh FROM jobs j WHERE state IN ('queued','paused','running') "
            "AND (mode!=0 OR NOT EXISTS (SELECT 1 FROM jobs m WHERE m.scope=j.scope AND m.mode=1 "
            "AND m.state IN ('queued','paused','running'))) "
            "ORDER BY CASE mode WHEN 1 THEN 0 WHEN 2 THEN 1 ELSE 2 END,rowid");
        while (jobs.row()) {
            const auto mode = static_cast<TrainingMode>(jobs.integer(1));
            if (control.eligible(mode, jobs.text(2) == "paused" || jobs.integer(3) != 0, jobs.integer(4))) {
                chosen = jobs.text(0);
                break;
            }
        }
    }
    if (chosen.empty()) {
        return std::nullopt;
    }
    if (s.candidate && s.resident_job != chosen) {
        // The caller can persist the yielded candidate outside the generation
        // gate before resuming work on a different job.
        return s.status(s.resident_job);
    }
    return step_locked(chosen, control);
}

std::size_t TrainingStore::pin_stream(std::string_view stream, bool protect) {
    auto & s = *impl_;
    std::lock_guard lock(s.mutex);
    Statement(s.handle(), "UPDATE streams SET pinned=?1 WHERE id=?2")
        .integer(1, protect).text(2, stream).done();
    return static_cast<std::size_t>(sqlite3_changes(s.handle()));
}

TrainingStatus TrainingStore::status(std::string_view job) const {
    auto & s = *impl_;
    std::lock_guard lock(s.mutex);
    return s.status(job);
}

TrainingStatus TrainingStore::step(std::string_view id, TrainingControl & control) {
    std::lock_guard lock(impl_->mutex);
    return step_locked(id, control);
}

TrainingStatus TrainingStore::step_locked(std::string_view id, TrainingControl & control) {
    auto & s = *impl_;
    auto job = s.status(id);
    if ((job.state != "queued" && job.state != "paused" && job.state != "running") ||
            job.processed_steps >= job.selected) {
        return job;
    }
    Statement fields(s.handle(), "SELECT mode,rate,checkpoint,fresh,scope,first,last FROM jobs WHERE id=?1");
    fields.text(1, id).row();
    const auto mode = static_cast<TrainingMode>(fields.integer(0));
    const auto rate = static_cast<float>(fields.real(1));
    const auto checkpoint = fields.text(2);
    const bool fresh = fields.integer(3);
    const auto scope = fields.text(4);
    const auto first = static_cast<std::uint64_t>(fields.integer(5));
    const auto last = static_cast<std::uint64_t>(fields.integer(6));
    if (mode == TrainingMode::automatic) {
        Statement manual(s.handle(), "SELECT 1 FROM jobs WHERE scope=?1 AND mode=1 AND state IN ('queued','paused','running') LIMIT 1");
        if (manual.text(1, scope).row()) {
            return job;
        }
    }
    if (!control.idle()) {
        return job;
    }
    const auto window = s.selected(id, job.processed_steps);
    const auto route = s.read_shard(window.shard);
    auto example = s.example(window, route);
    std::set<std::uint64_t> excluded, supervised;
    Statement mask(s.handle(), "SELECT target FROM selection_mask WHERE job=?1 AND window=?2");
    mask.text(1, id).integer(2, window.id);
    while (mask.row()) {
        excluded.insert(mask.integer(0));
    }
    for (std::size_t i = 0; i < example.targets.size(); ++i) {
        for (std::size_t h = 0; h < example.targets[i].size(); ++h) {
            const auto position = route[window.first + i].position + h + 1;
            if (position < first || position >= last || excluded.count(position)) {
                example.targets[i][h].reset();
            } else if (example.targets[i][h]) {
                supervised.insert(position);
            }
        }
    }
    const auto permit = control.claim(mode, job.state == "paused" || job.processed_steps != 0, fresh);
    if (!permit) {
        return job;
    }
    s.load_candidate(job, checkpoint);
    const auto gradient = s.candidate->gradient({std::move(example)});
    s.live_observations.emplace_back(window.id, std::vector<std::uint64_t>(supervised.begin(), supervised.end()));
    try {
        s.candidate->sgd(gradient, rate);
    } catch (...) {
        s.live_observations.pop_back();
        throw;
    }
    ++job.processed_steps;
    job.observed_targets += gradient.targets;
    job.last_loss = gradient.loss;
    job.state = "running";
    // Live progress is private until pause/finish can publish the corresponding
    // immutable weights. Keep cursor and weights in the same owner.
    s.live = job;
    return job;
}

TrainingStatus TrainingStore::pause(std::string_view id) {
    auto & s = *impl_;
    std::lock_guard lock(s.mutex);
    auto job = s.status(id);
    if (!s.candidate || s.resident_job != id) {
        return job;
    }
    const auto saved = s.candidate->identity();
    s.publish_weights(*s.candidate, s.checkpoint(saved));
    Transaction transaction(s.handle());
    Statement previous(s.handle(), "SELECT checkpoint FROM jobs WHERE id=?1");
    previous.text(1, id).row();
    const auto old = previous.text(0);
    s.register_observations(id);
    Statement(s.handle(), "UPDATE jobs SET state='paused',steps=?1,targets=?2,loss=?3,checkpoint=?4 WHERE id=?5")
        .integer(1, job.processed_steps).integer(2, job.observed_targets).real(3, job.last_loss).text(4, saved).text(5, id).done();
    transaction.commit();
    s.release(id);
    if (old != saved) {
        s.clean_checkpoint(old);
    }
    return s.status(id);
}

TrainingStatus TrainingStore::finish(std::string_view id, bool early_stop) {
    auto & s = *impl_;
    std::lock_guard lock(s.mutex);
    auto job = s.status(id);
    if (job.state == "done") {
        return job;
    }
    if ((job.state != "running" && job.state != "paused") || !job.observed_targets ||
        (job.processed_steps < job.selected && !early_stop)) {
        throw std::runtime_error("training job has no complete result to publish");
    }
    Statement fields(s.handle(), "SELECT checkpoint,scope,mode FROM jobs WHERE id=?1");
    fields.text(1, id).row();
    const auto saved = fields.text(0), scope = fields.text(1);
    const auto mode = static_cast<TrainingMode>(fields.integer(2));
    s.load_candidate(job, saved);
    const auto artifact = s.candidate->identity();
    const auto bytes = s.publish_weights(*s.candidate, s.artifact(artifact));
    Transaction transaction(s.handle());
    s.register_observations(id);
    Statement(s.handle(), "INSERT OR IGNORE INTO artifacts VALUES(?1,?2,?3)").text(1, artifact)
        .text(2, job.base).integer(3, bytes).done();
    if (!job.base.empty()) {
        Statement(s.handle(), "INSERT OR IGNORE INTO exposure SELECT ?1,family FROM exposure WHERE artifact=?2")
            .text(1, artifact).text(2, job.base).done();
    }
    Statement(s.handle(), "INSERT OR IGNORE INTO exposure SELECT ?1,t.family FROM selection x "
              "JOIN windows w ON w.id=x.window JOIN shard_keys k ON k.id=w.shard JOIN shards s ON s.id=k.hash JOIN streams t ON t.id=s.stream "
              "WHERE x.job=?2 AND x.ordinal<?3").text(1, artifact).text(2, id).integer(3, job.processed_steps).done();
    if (mode == TrainingMode::automatic) {
        Statement(s.handle(), "UPDATE ledger SET state='processed' WHERE scope=?1 AND job=?2 AND state='assigned'")
            .text(1, scope).text(2, id).done();
    } else {
        Statement(s.handle(), "INSERT OR IGNORE INTO manual_supervision SELECT ?1,window,target "
            "FROM training_observation WHERE job=?2").text(1, scope).text(2, id).done();
    }
    Statement(s.handle(), "UPDATE jobs SET state='done',steps=?1,targets=?2,loss=?3,artifact=?4,checkpoint='' WHERE id=?5")
        .integer(1, job.processed_steps).integer(2, job.observed_targets).real(3, job.last_loss).text(4, artifact).text(5, id).done();
    transaction.commit();
    s.release(id);
    s.clean_checkpoint(saved);
    return s.status(id);
}

TrainingStatus TrainingStore::cancel(std::string_view id) {
    auto & s = *impl_;
    std::lock_guard lock(s.mutex);
    const auto job = s.status(id);
    if (job.state == "done" || job.state == "cancelled" || job.state == "failed") {
        return job;
    }
    Transaction transaction(s.handle());
    Statement lookup(s.handle(), "SELECT checkpoint FROM jobs WHERE id=?1");
    lookup.text(1, id).row();
    const auto saved = lookup.text(0);
    Statement(s.handle(), "UPDATE ledger SET state='suppressed' WHERE job=?1 AND state='assigned'").text(1, id).done();
    Statement(s.handle(), "UPDATE jobs SET state='cancelled',checkpoint='' WHERE id=?1").text(1, id).done();
    transaction.commit();
    s.release(id);
    s.clean_checkpoint(saved);
    return s.status(id);
}

TrainingStatus TrainingStore::restart(std::string_view id) {
    auto & s = *impl_;
    std::lock_guard lock(s.mutex);
    const auto job = s.status(id);
    if (job.state != "paused" && job.state != "running" && job.state != "queued") {
        throw std::runtime_error("job is outside the restartable training states");
    }
    Transaction transaction(s.handle());
    Statement lookup(s.handle(), "SELECT checkpoint FROM jobs WHERE id=?1");
    lookup.text(1, id).row();
    const auto saved = lookup.text(0);
    if (job.attempts >= 3) {
        Statement(s.handle(), "UPDATE ledger SET state='suppressed' WHERE job=?1 AND state='assigned'")
            .text(1, id).done();
        Statement(s.handle(), "UPDATE jobs SET state='failed',checkpoint='' WHERE id=?1").text(1, id).done();
    } else {
        Statement(s.handle(), "DELETE FROM training_observation WHERE job=?1").text(1, id).done();
        Statement(s.handle(), "UPDATE jobs SET state='queued',attempts=attempts+1,"
                  "checkpoint='',steps=0,targets=0,loss=0 WHERE id=?1").text(1, id).done();
    }
    transaction.commit();
    s.release(id);
    s.clean_checkpoint(saved);
    return s.status(id);
}

TrainingEvaluation TrainingStore::evaluate(std::string_view id, std::size_t candidates,
                                           std::size_t minimum_groups, double min_recall) {
    auto & s = *impl_;
    std::lock_guard lock(s.mutex);
    const auto job = s.status(id);
    if (job.state != "done" || !candidates || candidates > 1024 || minimum_groups < 2 ||
            !std::isfinite(min_recall) || min_recall <= 0 || min_recall > 1 || s.candidate) {
        throw std::invalid_argument("invalid evaluation or resident training candidate");
    }
    const auto model = TinyGru::load(s.artifact(job.artifact), s.spec);
    if (model.identity() != job.artifact) {
        throw std::runtime_error("candidate evaluation identity mismatch");
    }
    const auto active = s.meta("active");
    std::optional<TinyGru> active_model;
    if (!active.empty() && active != job.artifact) {
        active_model.emplace(TinyGru::load(s.artifact(active), s.spec));
        if (active_model->identity() != active) {
            throw std::runtime_error("active evaluation identity mismatch");
        }
    }
    Statement query(s.handle(),
        "SELECT w.id,x.id,x.stream,t.family,w.site,w.first,w.last,x.first,w.position,w.site,x.id "
        "FROM windows w JOIN shard_keys k ON k.id=w.shard JOIN shards x ON x.id=k.hash JOIN streams t ON t.id=x.stream "
        "WHERE t.purpose=1 AND x.available=1 AND NOT EXISTS "
        "(SELECT 1 FROM exposure e WHERE (e.artifact=?1 OR e.artifact=?2) AND e.family=t.family) "
        "AND w.position>=?3 AND (w.position,w.site,x.id)>(?3,?4,?5) "
        "ORDER BY w.position,w.site,x.id LIMIT ?6");
    query.text(1, job.artifact).text(2, active);
    std::vector<Window> windows;
    window_pages(query, 3, 8, s.limits.job_windows,
                 [&](Statement & row) { windows.push_back(Impl::window(row)); });

    TrainingEvaluation result;
    result.active_compared = active_model.has_value();
    std::set<std::string> families;
    std::string last_shard;
    std::vector<RoutePosition> routes;
    double neural = 0, traditional = 0, incumbent = 0;
    for (const auto & window : windows) {
        if (window.shard != last_shard) {
            routes = s.read_shard(window.shard);
            last_shard = window.shard;
        }
        const auto sample = s.example(window, routes);
        auto state = model.zero();
        auto incumbent_state = model.zero();
        RouteLayout one_site{s.spec.routes.model, {s.spec.routes.experts[sample.site]}, {s.spec.routes.top_k[sample.site]}};
        TraditionalPredictor baseline(one_site, {16, 8, 0, 0});
        std::uint64_t position = window.position_first + window.first - sample.warmup.size();
        for (const auto & actual : sample.warmup) {
            state = model.advance(sample.site, actual, state);
            if (active_model) {
                incumbent_state = active_model->advance(sample.site, actual, incumbent_state);
            }
            baseline.update({position++, RoutePhase::prefill, {actual}});
        }
        ++result.windows;
        families.insert(window.family);
        for (std::size_t i = 0; i < sample.input.size(); ++i) {
            const auto & actual = sample.input[i];
            state = model.advance(sample.site, actual, state);
            if (active_model) {
                incumbent_state = active_model->advance(sample.site, actual, incumbent_state);
            }
            baseline.update({position++, RoutePhase::decode, {actual}});
            for (std::size_t h = 0; h < sample.targets[i].size(); ++h) {
                const auto & expected = sample.targets[i][h];
                if (!expected) {
                    continue;
                }
                const auto count = std::min(candidates, one_site.experts[0]);
                neural += static_cast<double>(count_hits(model.predict(sample.site, h, actual, state, count), *expected)) /
                          expected->size();
                traditional += static_cast<double>(count_hits(baseline.temporal(0, count, h + 1), *expected)) /
                               expected->size();
                if (active_model) {
                    incumbent += static_cast<double>(count_hits(active_model->predict(sample.site, h, actual, incumbent_state, count), *expected)) /
                                 expected->size();
                }
                ++result.targets;
            }
        }
    }
    result.groups = families.size();
    result.independent = result.groups >= minimum_groups;
    if (result.targets) {
        result.recall = neural / result.targets;
        result.traditional_recall = traditional / result.targets;
        result.active_recall = incumbent / result.targets;
        result.eligible = result.independent && result.recall >= min_recall &&
                          result.recall >= result.traditional_recall &&
                          (!result.active_compared || result.recall >= result.active_recall);
    }

    Transaction transaction(s.handle());
    if (s.meta("active") != active) {
        throw std::runtime_error("active version changed during evaluation");
    }
    Statement(s.handle(), "INSERT INTO evaluations(job,windows,families,targets,recall,traditional,active,independent,qualified)"
              " VALUES(?1,?2,?3,?4,?5,?6,CASE WHEN ?7 THEN ?8 ELSE NULL END,?9,?10)")
        .text(1, id).integer(2, result.windows).integer(3, result.groups).integer(4, result.targets)
        .real(5, result.recall).real(6, result.traditional_recall).integer(7, result.active_compared)
        .real(8, result.active_recall).integer(9, result.independent).integer(10, result.eligible).done();
    Statement(s.handle(), "UPDATE jobs SET qualified=?1 WHERE id=?2").integer(1, result.eligible).text(2, id).done();
    transaction.commit();
    return result;
}

bool TrainingStore::activate(std::string_view id, TrainingControl & control) {
    auto & s = *impl_;
    std::lock_guard lock(s.mutex);
    const auto job = s.status(id);
    if (job.state != "done" || s.meta("lock") == "1") {
        return false;
    }
    Statement qualified(s.handle(), "SELECT qualified FROM jobs WHERE id=?1");
    if (!qualified.text(1, id).row() || !qualified.integer(0)) {
        return false;
    }
    if (TinyGru::load(s.artifact(job.artifact), s.spec).identity() != job.artifact) {
        throw std::runtime_error("cannot activate a changed weight file");
    }
    return control.publish_if_idle([&] {
        Transaction transaction(s.handle());
        const auto active = s.meta("active");
        if (active != job.artifact) {
            s.set("rollback", active);
            s.set("active", job.artifact);
            execute(s.handle(), "UPDATE jobs SET qualified=0");
        }
        transaction.commit();
    });
}

bool TrainingStore::rollback(TrainingControl & control) {
    auto & s = *impl_;
    std::lock_guard lock(s.mutex);
    const auto old = s.meta("rollback");
    if (old.empty() || s.meta("lock") == "1") {
        return false;
    }
    if (TinyGru::load(s.artifact(old), s.spec).identity() != old) {
        throw std::runtime_error("cannot restore a changed rollback weight file");
    }
    return control.publish_if_idle([&] {
        Transaction transaction(s.handle());
        s.set("rollback", s.meta("active"));
        s.set("active", old);
        execute(s.handle(), "UPDATE jobs SET qualified=0");
        transaction.commit();
    });
}

std::string TrainingStore::active() const {
    auto & s = *impl_;
    std::lock_guard lock(s.mutex);
    return s.meta("active");
}

void TrainingStore::lock_active(bool lock) {
    auto & s = *impl_;
    std::lock_guard guard(s.mutex);
    s.set("lock", lock ? "1" : "0");
}

fs::path TrainingStore::weights(std::string_view artifact) const {
    auto & s = *impl_;
    std::lock_guard lock(s.mutex);
    Statement read(s.handle(), "SELECT 1 FROM artifacts WHERE id=?1");
    if (!read.text(1, artifact).row()) {
        throw std::invalid_argument("unregistered training artifact");
    }
    return s.artifact(artifact);
}

} // namespace ppr
