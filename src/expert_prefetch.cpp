#include "ppr/expert_prefetch.hpp"
#include "ppr/runtime_config.hpp"
#include "ppr/slot_pool.hpp"
#include "ppr/startup_capacity.hpp"

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unistd.h>
#include <utility>

namespace ppr {
namespace {

bool env_flag_enabled(const char * name) {
    const char * value = std::getenv(name);
    if (!value || *value == '\0' || std::strcmp(value, "0") == 0) {
        return false;
    }
    if (std::strcmp(value, "1") == 0) {
        return true;
    }
    throw Error(Failure::invalid_group, std::string("invalid boolean env flag ") + name + " (expected 0 or 1)");
}

bool same(const ExpertRequest & a, const ExpertRequest & b) {
    return a.layer == b.layer && a.expert == b.expert && a.target == b.target;
}

std::size_t prefetch_stride(const ExpertSource & source) {
    std::size_t stride = 0;
    for (std::size_t layer = 0; layer < source.layers(); ++layer) {
        if (!source.is_moe_layer(layer)) {
            continue;
        }
        std::size_t bytes = 0;
        for (const auto role : roles) {
            if (source.has_role(layer, role)) {
                bytes = capacity_add(bytes, source.block(layer, 0, role).bytes);
            }
        }
        stride = std::max(stride, bytes);
    }
    return stride;
}

std::size_t max_role_bytes(const ExpertSource & source) {
    std::size_t maximum = 0;
    for (std::size_t layer = 0; layer < source.layers(); ++layer) {
        for (const auto role : roles) {
            if (source.has_role(layer, role)) {
                maximum = std::max(maximum, source.block(layer, 0, role).bytes);
            }
        }
    }
    return maximum;
}

std::size_t align_up_sz(std::size_t value, std::size_t alignment) {
    const std::size_t rem = value % alignment;
    return rem == 0 ? value : capacity_add(value, alignment - rem);
}

bool resolve_prefetch_direct() {
    if (const auto opts = active_local_or_server_explicit_options(); opts && opts->prefetch_direct.has_value()) {
        return *opts->prefetch_direct;
    }
    return env_flag_enabled("PPR_PREFETCH_DIRECT");
}

std::size_t direct_bounce_alloc_bytes(const ExpertSource & source) {
    const auto page = static_cast<std::size_t>(source.page_size());
    const auto usable = align_up_sz(capacity_add(max_role_bytes(source), capacity_mul(2, page)), page);
    return capacity_add(usable, page);
}

std::size_t read_role_direct(const ExpertSource & source, std::size_t layer, std::size_t expert, Role role,
                             void * destination, std::size_t bytes,
                             unsigned char * bounce_aligned, std::size_t bounce_usable) {
    const auto block = source.block(layer, expert, role);
    if (block.bytes != bytes) {
        throw Error(Failure::invalid_group, "direct prefetch role size mismatch");
    }
    const auto page = static_cast<std::size_t>(source.page_size());
    const auto page_mask = static_cast<std::uint64_t>(page - 1);
    const std::uint64_t aligned_off = block.offset & ~page_mask;
    const std::size_t head = static_cast<std::size_t>(block.offset - aligned_off);
    const std::size_t need_end = capacity_add(head, block.bytes);
    const std::size_t aligned_len = align_up_sz(need_end, page);
    if (aligned_len > bounce_usable) {
        throw Error(Failure::insufficient_budget, "direct prefetch bounce buffer too small");
    }
    source.check_pre_read_identity(block.offset, block.bytes, block.shard);
    source.record_read_request(1);

    const int dfd = source.shard_direct_fd(block.shard);
    std::size_t done = 0;
    int sys_err = 0;
    while (done < aligned_len) {
        const ssize_t n = ::pread(dfd, bounce_aligned + done, aligned_len - done,
                                  static_cast<off_t>(aligned_off + done));
        if (n > 0) {
            done += static_cast<std::size_t>(n);
            if (done >= need_end && done < aligned_len) {
                // O_DIRECT read near EOF may return exact remaining bytes up to file size.
                break;
            }
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            sys_err = errno;
            break;
        }
    }
    if (sys_err != 0 || done < need_end) {
        const std::size_t got_payload = done > head ? std::min(done - head, block.bytes) : 0;
        throw Error(sys_err ? Failure::io : Failure::short_read,
                    "direct prefetch read failed for layer " + std::to_string(layer) +
                    ", expert " + std::to_string(expert) + ", role " + role_name(role),
                    got_payload, sys_err, block.offset);
    }
    std::memcpy(destination, bounce_aligned + head, block.bytes);
    source.validate_and_advise_extent(layer, expert, 1, role, destination, block.bytes,
                                      /*verify_block_identity=*/true, /*apply_fadv_dontneed=*/false);
    return block.bytes;
}

std::uint8_t role_bit(Role role) {
    return static_cast<std::uint8_t>(1u << static_cast<std::size_t>(role));
}

} // namespace

ExpertPrefetch::DemandIoGuard::DemandIoGuard(ExpertPrefetch * owner) : owner_(owner) {
    if (owner_) {
        owner_->pause_for_demand();
    }
}

ExpertPrefetch::DemandIoGuard::~DemandIoGuard() {
    release();
}

ExpertPrefetch::DemandIoGuard::DemandIoGuard(DemandIoGuard && other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)) {}

ExpertPrefetch::DemandIoGuard & ExpertPrefetch::DemandIoGuard::operator=(DemandIoGuard && other) noexcept {
    if (this != &other) {
        release();
        owner_ = std::exchange(other.owner_, nullptr);
    }
    return *this;
}

void ExpertPrefetch::DemandIoGuard::release() noexcept {
    if (owner_) {
        owner_->resume_after_demand();
        owner_ = nullptr;
    }
}

std::size_t ExpertPrefetch::allocation_size(const ExpertSource & source, std::size_t slots) {
    if (slots > 64) {
        throw Error(Failure::invalid_group, "invalid CPU prefetch capacity");
    }
    if (slots == 0) {
        return 0;
    }
    std::size_t total = aligned_allocation_size(capacity_mul(prefetch_stride(source), slots));
    if (resolve_prefetch_direct()) {
        total = capacity_add(total, aligned_allocation_size(direct_bounce_alloc_bytes(source)));
    }
    return total;
}

std::size_t ExpertPrefetch::slots_for_budget(const ExpertSource & source, std::size_t bytes, std::size_t maximum) {
    std::size_t usable = bytes;
    if (resolve_prefetch_direct()) {
        const std::size_t bounce = aligned_allocation_size(direct_bounce_alloc_bytes(source));
        if (usable <= bounce) {
            return 0;
        }
        usable -= bounce;
    }
    return budget_slots(usable, prefetch_stride(source), std::min<std::size_t>(64, maximum));
}

std::size_t ExpertPrefetch::direct_slot_pool_allocation_size(const ExpertSource & source) {
    if (!resolve_prefetch_direct()) {
        return 0;
    }
    return aligned_allocation_size(direct_bounce_alloc_bytes(source));
}

ExpertPrefetch::ExpertPrefetch(std::shared_ptr<const ExpertSource> source,
                               std::shared_ptr<AllocationLedger> ledger,
                               SlotPool * direct_slot_pool,
                               std::size_t max_pending_requests)
    : source_(std::move(source)),
      direct_slot_pool_(direct_slot_pool),
      max_pending_requests_(max_pending_requests) {
    if (!source_ || !ledger || !direct_slot_pool_ || !max_pending_requests_ || max_pending_requests_ > 64) {
        throw Error(Failure::invalid_group, "invalid direct-SlotPool prefetch configuration");
    }
    const auto opts = active_local_or_server_explicit_options();
    const bool d21_all = (opts && opts->sched_d21.has_value()) ? *opts->sched_d21 : env_flag_enabled("PPR_SCHED_D21");
    pause_p2_ = d21_all || ((opts && opts->p0_pause_p2.has_value()) ? *opts->p0_pause_p2 : env_flag_enabled("PPR_P0_PAUSE_P2"));
    cancel_roles_ = d21_all || ((opts && opts->p2_cancel_roles.has_value()) ? *opts->p2_cancel_roles : env_flag_enabled("PPR_P2_CANCEL_ROLES"));
    role_ready_ = d21_all || ((opts && opts->p2_role_ready.has_value()) ? *opts->p2_role_ready : env_flag_enabled("PPR_P2_ROLE_READY"));
    direct_mode_ = resolve_prefetch_direct();
    if (direct_mode_) {
        if (!source_->has_direct_io()) {
            throw Error(Failure::unsupported,
                        "PPR_PREFETCH_DIRECT / prefetch-direct requires an O_DIRECT-capable expert source");
        }
        const auto page = static_cast<std::size_t>(source_->page_size());
        const auto alloc_bytes = direct_bounce_alloc_bytes(*source_);
        direct_bounce_ = ledger->allocate(alloc_bytes);
        const auto raw = reinterpret_cast<std::uintptr_t>(direct_bounce_.data());
        const auto aligned = (raw + static_cast<std::uintptr_t>(page - 1)) &
                             ~static_cast<std::uintptr_t>(page - 1);
        direct_bounce_aligned_ = reinterpret_cast<unsigned char *>(aligned);
        direct_bounce_usable_ = alloc_bytes - static_cast<std::size_t>(aligned - raw);
    }
    stride_ = prefetch_stride(*source_);
    worker_ = std::thread(&ExpertPrefetch::work_direct_slot_pool, this);
}

ExpertPrefetch::ExpertPrefetch(std::shared_ptr<const ExpertSource> source,
                               std::shared_ptr<AllocationLedger> ledger, std::size_t slots)
    : source_(std::move(source)) {
    if (!source_ || !ledger || !slots || slots > 64) {
        throw Error(Failure::invalid_group, "invalid CPU prefetch capacity");
    }
    const auto opts = active_local_or_server_explicit_options();
    const bool d21_all = (opts && opts->sched_d21.has_value()) ? *opts->sched_d21 : env_flag_enabled("PPR_SCHED_D21");
    pause_p2_ = d21_all || ((opts && opts->p0_pause_p2.has_value()) ? *opts->p0_pause_p2 : env_flag_enabled("PPR_P0_PAUSE_P2"));
    cancel_roles_ = d21_all || ((opts && opts->p2_cancel_roles.has_value()) ? *opts->p2_cancel_roles : env_flag_enabled("PPR_P2_CANCEL_ROLES"));
    role_ready_ = d21_all || ((opts && opts->p2_role_ready.has_value()) ? *opts->p2_role_ready : env_flag_enabled("PPR_P2_ROLE_READY"));
    direct_mode_ = resolve_prefetch_direct();
    if (direct_mode_) {
        if (!source_->has_direct_io()) {
            throw Error(Failure::unsupported,
                        "PPR_PREFETCH_DIRECT / prefetch-direct requires an O_DIRECT-capable expert source");
        }
        const auto page = static_cast<std::size_t>(source_->page_size());
        const auto alloc_bytes = direct_bounce_alloc_bytes(*source_);
        direct_bounce_ = ledger->allocate(alloc_bytes);
        const auto raw = reinterpret_cast<std::uintptr_t>(direct_bounce_.data());
        const auto aligned = (raw + static_cast<std::uintptr_t>(page - 1)) &
                             ~static_cast<std::uintptr_t>(page - 1);
        direct_bounce_aligned_ = reinterpret_cast<unsigned char *>(aligned);
        direct_bounce_usable_ = alloc_bytes - static_cast<std::size_t>(aligned - raw);
    }
    stride_ = prefetch_stride(*source_);
    payload_ = ledger->allocate(capacity_mul(stride_, slots));
    entries_.resize(slots);
    worker_ = std::thread(&ExpertPrefetch::work, this);
}

ExpertPrefetch::~ExpertPrefetch() {
    {
        std::lock_guard lock(mutex_);
        closing_ = true;
    }
    changed_.notify_all();
    worker_.join();
}

void ExpertPrefetch::pause_for_demand() {
    if (!pause_p2_) {
        return;
    }
    {
        std::lock_guard lock(mutex_);
        if (p0_active_count_++ == 0) {
            ++stats_.p0_demand_pause_events;
        }
    }
    changed_.notify_all();
}

void ExpertPrefetch::resume_after_demand() noexcept {
    if (!pause_p2_) {
        return;
    }
    bool notify = false;
    {
        std::lock_guard lock(mutex_);
        if (p0_active_count_ > 0) {
            --p0_active_count_;
            notify = (p0_active_count_ == 0);
        }
    }
    if (notify) {
        changed_.notify_all();
    }
}

bool ExpertPrefetch::wanted(const ExpertRequest & request) const {
    return std::any_of(requests_.begin(), requests_.end(), [&](const auto & item) {
        return same(request, item);
    });
}

bool ExpertPrefetch::expired(const ExpertRequest & r) const {
    if (!progress_valid_) {
        return false;
    }
    return r.target < progress_end_ && (r.target < progress_first_ || r.layer <= progress_layer_);
}

bool ExpertPrefetch::entry_matches_locked(const Entry & entry, std::uint64_t first, std::uint64_t end,
                                          std::size_t layer, std::int32_t expert) const {
    return entry.state != State::free && (entry.demanded || entry.revision == revision_) && !entry.retired &&
           entry.request.layer == layer && entry.request.expert == expert &&
           entry.request.target >= first && entry.request.target < end;
}

bool ExpertPrefetch::has_ready_expert(std::uint64_t first, std::uint64_t end,
                                      std::size_t layer, std::int32_t expert) const {
    if (direct_slot_pool_ || first >= end) {
        return false;
    }
    std::lock_guard lock(mutex_);
    return std::any_of(entries_.begin(), entries_.end(), [&](const Entry & entry) {
        return entry.state == State::ready && entry_matches_locked(entry, first, end, layer, expert);
    });
}

bool ExpertPrefetch::is_inflight_expert(std::uint64_t first, std::uint64_t end,
                                        std::size_t layer, std::int32_t expert) const {
    if (direct_slot_pool_ || first >= end) {
        return false;
    }
    std::lock_guard lock(mutex_);
    return std::any_of(entries_.begin(), entries_.end(), [&](const Entry & entry) {
        return entry.state == State::reading && entry_matches_locked(entry, first, end, layer, expert);
    });
}

void ExpertPrefetch::begin_demand(std::uint64_t first, std::uint64_t end, std::size_t layer,
                                  const bool * needed, std::size_t count) {
    if (first >= end) {
        return;
    }
    std::lock_guard lock(mutex_);
    progress_valid_ = true;
    progress_first_ = first;
    progress_end_ = end;
    progress_layer_ = layer;
    for (auto & e : entries_) {
        if (e.state == State::free) {
            continue;
        }
        if (e.request.layer == layer && e.request.target >= first && e.request.target < end &&
            e.request.expert >= 0 && static_cast<std::size_t>(e.request.expert) < count && needed[e.request.expert]) {
            e.demanded = true;
            e.retired = false;
        }
    }
}

void ExpertPrefetch::end_demand() {
    std::lock_guard lock(mutex_);
    for (auto & e : entries_) {
        e.demanded = false;
    }
}

bool ExpertPrefetch::replace(std::uint64_t revision, std::vector<ExpertRequest> requests) {
    if (requests.size() > slots()) {
        throw Error(Failure::insufficient_budget, "prefetch request exceeds reserved slots");
    }
    for (const auto & r : requests) {
        if (r.layer >= source_->layers() || r.expert < 0 ||
                static_cast<std::size_t>(r.expert) >= source_->experts()) {
            throw Error(Failure::out_of_range, "invalid prefetch request");
        }
    }
    {
        std::lock_guard lock(mutex_);
        if (revision <= revision_) {
            return revision == revision_;
        }
        // Coalesce exact duplicate submissions before they consume a slot.
        std::vector<ExpertRequest> unique;
        unique.reserve(requests.size());
        for (const auto & r : requests) {
            if (std::none_of(unique.begin(), unique.end(), [&](const auto & item) { return same(item, r); })) {
                unique.push_back(r);
            }
        }
        requests = std::move(unique);
        revision_ = revision;
        requests.erase(std::remove_if(requests.begin(), requests.end(), [&](const auto & r) {
            return expired(r);
        }), requests.end());
        requests_ = std::move(requests);
        cursor_ = 0;
        for (auto & entry : entries_) {
            if (entry.state == State::free) {
                continue;
            }
            if (!entry.demanded && !wanted(entry.request)) {
                const auto compatible = std::find_if(requests_.begin(), requests_.end(), [&](const auto & r) {
                    return r.layer == entry.request.layer && r.expert == entry.request.expert;
                });
                if (compatible != requests_.end()) {
                    entry.request = *compatible;
                    entry.retired = false;
                }
            }
            if (entry.state == State::reading) {
                // Reading slots are owned exclusively by the prefetch worker until
                // pread returns; replace() only updates revision or marks retired.
                if (entry.demanded || (!entry.retired && wanted(entry.request))) {
                    entry.revision = revision_;
                } else {
                    entry.retired = true;
                }
            } else if (!entry.demanded && !wanted(entry.request)) {
                assert(entry.state != State::reading);
                entry.state = State::free;
                entry.ready_roles_mask = 0;
                ++stats_.expired;
            } else {
                entry.revision = revision_;
            }
        }
    }
    changed_.notify_all();
    return true;
}

bool ExpertPrefetch::copy(std::uint64_t first, std::uint64_t end, std::size_t layer, std::int32_t expert,
                          Role role, void * destination, std::size_t bytes) {
    if (direct_slot_pool_) {
        return false;
    }
    std::unique_lock lock(mutex_);
    const auto mask = role_bit(role);
    const auto matches = [&](const Entry & entry) {
        return entry_matches_locked(entry, first, end, layer, expert);
    };
    const auto clear = [&] {
        if (closing_) {
            return true;
        }
        const bool has_ready = std::any_of(entries_.begin(), entries_.end(), [&](const auto & entry) {
            return (entry.state == State::ready ||
                    (role_ready_ && entry.state == State::reading && (entry.ready_roles_mask & mask) != 0)) &&
                   matches(entry);
        });
        if (has_ready) {
            return true;
        }
        return std::none_of(entries_.begin(), entries_.end(), [&](const auto & entry) {
            return entry.state == State::reading && matches(entry);
        });
    };
    changed_.wait(lock, clear);
    for (std::size_t index = 0; index < entries_.size(); ++index) {
        const auto & entry = entries_[index];
        const bool role_available =
            entry.state == State::ready ||
            (role_ready_ && entry.state == State::reading && (entry.ready_roles_mask & mask) != 0);
        if (!role_available || !matches(entry)) {
            continue;
        }
        std::size_t offset = index * stride_;
        for (const auto r : roles) {
            if (!source_->has_role(layer, r)) {
                continue;
            }
            const auto block = source_->block(layer, expert, r);
            if (r == role) {
                if (block.bytes != bytes) {
                    throw Error(Failure::invalid_group, "prefetched extent differs from demand");
                }
                std::memcpy(destination, static_cast<const char *>(payload_.data()) + offset, bytes);
                ++stats_.hit_blocks;
                stats_.bytes_copied += bytes;
                if (entry.state == State::reading) {
                    ++stats_.p0_role_ready_hits;
                }
                return true;
            }
            offset += block.bytes;
        }
    }
    return false;
}

void ExpertPrefetch::work() {
    std::unique_lock lock(mutex_);
    while (true) {
        bool yielded_this_wait = false;
        changed_.wait(lock, [&] {
            if (closing_) {
                return true;
            }
            if (cursor_ >= requests_.size()) {
                return false;
            }
            // P1 deterministic requests are never paused by the P2 gate (single FIFO
            // cursor_ in v0.2; P2 speculative requests yield while P0 demand I/O is active).
            if (pause_p2_ && p0_active_count_ > 0 &&
                requests_[cursor_].priority == PrefetchPriority::p2_speculative) {
                if (!yielded_this_wait) {
                    yielded_this_wait = true;
                    ++stats_.p2_yielded_for_p0;
                }
                return false;
            }
            return true;
        });
        if (closing_) {
            break;
        }
        const auto request = requests_[cursor_++];
        if (expired(request)) {
            continue;
        }
        if (std::any_of(entries_.begin(), entries_.end(), [&](const auto & entry) {
            return !entry.retired && (entry.state == State::ready || entry.state == State::reading) &&
                   same(entry.request, request);
        })) {
            continue;
        }
        const auto free = std::find_if(entries_.begin(), entries_.end(), [](const auto & entry) {
            return entry.state == State::free;
        });
        if (free == entries_.end()) {
            continue;
        }
        auto * output = static_cast<char *>(payload_.data()) + (free - entries_.begin()) * stride_;
        free->request = request;
        free->revision = revision_;
        free->state = State::reading;
        free->retired = false;
        free->demanded = false;
        free->ready_roles_mask = 0;
        ++stats_.admitted;
        lock.unlock();

        std::uint64_t bytes = 0;
        std::size_t expected_offset = 0;
        std::uint64_t direct_roles_done = 0;
        bool ready = false;
        bool cancelled = false;
        try {
            for (std::size_t role_idx = 0; role_idx < roles.size(); ++role_idx) {
                const auto role = roles[role_idx];
                if (!source_->has_role(request.layer, role)) {
                    continue;
                }
                if (role_idx > 0 || cancel_roles_) {
                    lock.lock();
                    const bool stop_closing = closing_;
                    const bool stop_cancel = cancel_roles_ &&
                        (free->retired ||
                         (pause_p2_ && p0_active_count_ > 0 && !free->demanded &&
                          request.priority == PrefetchPriority::p2_speculative));
                    if (stop_closing || stop_cancel) {
                        cancelled = true;
                        if (stop_cancel) {
                            for (std::size_t rem = role_idx; rem < roles.size(); ++rem) {
                                if (!source_->has_role(request.layer, roles[rem])) {
                                    continue;
                                }
                                ++stats_.p2_cancelled_roles;
                                stats_.p2_cancelled_bytes_saved +=
                                    source_->block(request.layer, request.expert, roles[rem]).bytes;
                            }
                        }
                        lock.unlock();
                        break;
                    }
                    lock.unlock();
                }
                const auto block = source_->block(request.layer, request.expert, role);
                if (bytes != expected_offset) {
                    throw Error(Failure::io, "prefetch offset desync", static_cast<std::size_t>(bytes));
                }
                const auto got = direct_mode_
                    ? read_role_direct(*source_, request.layer, request.expert, role,
                                       output + bytes, block.bytes,
                                       direct_bounce_aligned_, direct_bounce_usable_)
                    : source_->read(request.layer, request.expert, role, output + bytes, block.bytes);
                if (got != block.bytes) {
                    throw Error(Failure::io, "short prefetch read", got);
                }
                if (direct_mode_) {
                    ++direct_roles_done;
                }
                bytes += got;
                expected_offset += block.bytes;
                if (role_ready_) {
                    lock.lock();
                    free->ready_roles_mask |= role_bit(role);
                    lock.unlock();
                    changed_.notify_all();
                }
            }
            ready = !cancelled;
        } catch (const Error & error) {
            bytes += error.bytes_read;
        } catch (...) {
            // Future preparation is optional. Current demand retries via the normal source.
        }

        lock.lock();
        stats_.bytes_read += bytes;
        stats_.direct_reads += direct_roles_done;
        if (!ready && !cancelled) {
            ++stats_.failed;
        }
        if (ready && !free->retired && (free->demanded || free->revision == revision_) && !closing_) {
            free->state = State::ready;
            free->ready_roles_mask = static_cast<std::uint8_t>((1u << roles.size()) - 1);
            ++stats_.ready;
        } else {
            free->state = State::free;
            free->ready_roles_mask = 0;
            if (ready || cancelled) {
                ++stats_.expired;
            }
        }
        changed_.notify_all();
    }
}

void ExpertPrefetch::work_direct_slot_pool() {
    std::unique_lock lock(mutex_);
    while (true) {
        bool yielded_this_wait = false;
        changed_.wait(lock, [&] {
            if (closing_) {
                return true;
            }
            if (cursor_ >= requests_.size()) {
                return false;
            }
            if (pause_p2_ && p0_active_count_ > 0 &&
                requests_[cursor_].priority == PrefetchPriority::p2_speculative) {
                if (!yielded_this_wait) {
                    yielded_this_wait = true;
                    ++stats_.p2_yielded_for_p0;
                }
                return false;
            }
            return true;
        });
        if (closing_) {
            break;
        }
        const auto request = requests_[cursor_++];
        if (expired(request)) {
            ++stats_.expired;
            continue;
        }
        lock.unlock();

        auto lease = direct_slot_pool_->acquire_prefetch_slot(
            request.layer, static_cast<std::size_t>(request.expert));
        if (!lease.valid()) {
            lock.lock();
            continue;
        }

        std::uint64_t bytes = 0;
        std::uint64_t direct_roles_done = 0;
        bool ready = false;
        bool cancelled = false;
        try {
            for (std::size_t role_idx = 0; role_idx < roles.size(); ++role_idx) {
                const auto role = roles[role_idx];
                if (!source_->has_role(request.layer, role)) {
                    continue;
                }
                if (role_idx > 0 || cancel_roles_) {
                    lock.lock();
                    const bool stop_closing = closing_;
                    const bool stop_cancel = cancel_roles_ &&
                        (expired(request) ||
                         (pause_p2_ && p0_active_count_ > 0 &&
                          request.priority == PrefetchPriority::p2_speculative));
                    if (stop_closing || stop_cancel) {
                        cancelled = true;
                        if (stop_cancel) {
                            for (std::size_t rem = role_idx; rem < roles.size(); ++rem) {
                                if (!source_->has_role(request.layer, roles[rem])) {
                                    continue;
                                }
                                ++stats_.p2_cancelled_roles;
                                stats_.p2_cancelled_bytes_saved +=
                                    source_->block(request.layer, request.expert, roles[rem]).bytes;
                            }
                        }
                        lock.unlock();
                        break;
                    }
                    lock.unlock();
                }
                const auto block = source_->block(request.layer, request.expert, role);
                auto * dst = lease.dest_ptrs()[role_idx];
                const auto got = direct_mode_
                    ? read_role_direct(*source_, request.layer, request.expert, role,
                                       dst, block.bytes,
                                       direct_bounce_aligned_, direct_bounce_usable_)
                    : source_->read(request.layer, request.expert, role, dst, block.bytes);
                if (got != block.bytes) {
                    throw Error(Failure::io, "short direct-SlotPool prefetch read", got);
                }
                bytes += got;
                if (direct_mode_) {
                    ++direct_roles_done;
                }
            }
            ready = !cancelled;
        } catch (const Error & error) {
            bytes += error.bytes_read;
        } catch (...) {
            // Optional speculative preparation; demand path retries normally.
        }

        bool committed = false;
        if (ready) {
            lock.lock();
            const bool still_open = !closing_;
            lock.unlock();
            if (still_open) {
                lease.commit(0);
                committed = true;
            }
        }
        if (!committed) {
            lease.rollback();
        }

        lock.lock();
        ++stats_.admitted;
        stats_.bytes_read += bytes;
        stats_.direct_reads += direct_roles_done;
        if (committed) {
            ++stats_.ready;
        } else if (cancelled) {
            ++stats_.expired;
        } else {
            ++stats_.failed;
        }
    }
}

PrefetchStats ExpertPrefetch::stats() const {
    std::lock_guard lock(mutex_);
    return stats_;
}

} // namespace ppr
