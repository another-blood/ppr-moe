#include "ppr/hotspot_profile.hpp"
#include "ppr/expert_source.hpp"

#include "sha256_port.hpp"

#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <unordered_map>

#ifdef _WIN32
#include <io.h>
#include <process.h>
#include <sys/stat.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ppr {
namespace {

constexpr char kHotspotMagic[8] = {'P', 'P', 'R', 'H', 'O', 'T', '0', '1'};
constexpr std::uint32_t kHotspotVersion = 1U;
constexpr std::size_t kHotspotHeaderBytes = 64U;
constexpr std::size_t kHotspotHashBytes = 32U;
constexpr std::size_t kMaxHotspotFileBytes = 4U * 1024U * 1024U; // 4 MiB hard bound

void append_u16_le(std::vector<std::uint8_t> & dst, std::uint16_t v) {
    dst.push_back(static_cast<std::uint8_t>(v & 0xFFU));
    dst.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFU));
}

void append_u32_le(std::vector<std::uint8_t> & dst, std::uint32_t v) {
    dst.push_back(static_cast<std::uint8_t>(v & 0xFFU));
    dst.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFU));
    dst.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFU));
    dst.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFU));
}

std::uint16_t read_u16_le(const std::uint8_t * p) noexcept {
    return static_cast<std::uint16_t>(p[0]) |
           (static_cast<std::uint16_t>(p[1]) << 8);
}

std::uint32_t read_u32_le(const std::uint8_t * p) noexcept {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) |
           (static_cast<std::uint32_t>(p[3]) << 24);
}

void set_err(std::string * out_error, const std::string & msg) noexcept {
    if (out_error) {
        try {
            *out_error = msg;
        } catch (...) {
        }
    }
}

std::vector<std::string> collect_gguf_shard_candidates(const std::string & model_path) {
    std::vector<std::string> candidates;
    candidates.push_back(model_path);
    const auto of_pos = model_path.rfind("-of-");
    const auto ext_pos = model_path.rfind(".gguf");
    if (of_pos != std::string::npos && ext_pos != std::string::npos && of_pos >= 6 &&
        ext_pos > of_pos + 4 && model_path[of_pos - 6] == '-') {
        const std::string total_str = model_path.substr(of_pos + 4, ext_pos - (of_pos + 4));
        const std::string prefix = model_path.substr(0, of_pos - 5);
        const std::string suffix = model_path.substr(of_pos);
        try {
            const int total_shards = std::stoi(total_str);
            if (total_shards > 1 && total_shards <= 256) {
                for (int s = 1; s <= total_shards; ++s) {
                    std::ostringstream oss;
                    oss << prefix << std::setw(5) << std::setfill('0') << s << suffix;
                    const std::string sp = oss.str();
                    if (sp != model_path) {
                        candidates.push_back(sp);
                    }
                }
            }
        } catch (...) {
        }
    }
    return candidates;
}

std::uint32_t read_gguf_u32_opt(const gguf_context * ctx, const std::string & key) {
    const std::int64_t kid = gguf_find_key(ctx, key.c_str());
    if (kid < 0) return 0;
    const gguf_type t = gguf_get_kv_type(ctx, kid);
    if (t == GGUF_TYPE_UINT32) return gguf_get_val_u32(ctx, kid);
    if (t == GGUF_TYPE_INT32) return static_cast<std::uint32_t>(std::max<std::int32_t>(0, gguf_get_val_i32(ctx, kid)));
    if (t == GGUF_TYPE_UINT64) return static_cast<std::uint32_t>(gguf_get_val_u64(ctx, kid));
    return 0;
}

std::string read_gguf_str_opt(const gguf_context * ctx, const std::string & key) {
    const std::int64_t kid = gguf_find_key(ctx, key.c_str());
    if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_STRING) return {};
    const char * s = gguf_get_val_str(ctx, kid);
    return s ? std::string(s) : std::string{};
}

} // namespace

bool is_nonzero_fingerprint(const std::array<std::uint8_t, 32> & fp) noexcept {
    for (std::uint8_t b : fp) {
        if (b != 0) return true;
    }
    return false;
}

std::string fingerprint_to_hex(const std::array<std::uint8_t, 32> & fp) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (std::size_t i = 0; i < 32; ++i) {
        out[2 * i]     = kHex[(fp[i] >> 4) & 0xFU];
        out[2 * i + 1] = kHex[fp[i] & 0xFU];
    }
    return out;
}

ModelFingerprintInfo compute_model_fingerprint_from_gguf(const std::string & model_path) {
    ModelFingerprintInfo info;
    const auto candidates = collect_gguf_shard_candidates(model_path);

    std::string embd_shard;
    std::uint64_t embd_off = 0;
    std::size_t embd_probe_bytes = 0;
    bool got_meta = false;

    for (const auto & cand : candidates) {
        ggml_context * meta_ctx = nullptr;
        gguf_init_params params{/*no_alloc=*/true, &meta_ctx};
        gguf_context * gguf = gguf_init_from_file(cand.c_str(), params);
        if (!gguf || !meta_ctx) {
            if (meta_ctx) ggml_free(meta_ctx);
            if (gguf) gguf_free(gguf);
            if (cand == model_path) {
                throw Error(Failure::io, "compute_model_fingerprint_from_gguf: failed to open " + model_path);
            }
            continue;
        }
        if (!got_meta) {
            info.arch = read_gguf_str_opt(gguf, "general.architecture");
            info.model_name = read_gguf_str_opt(gguf, "general.name");
            if (!info.arch.empty()) {
                info.n_layer       = read_gguf_u32_opt(gguf, info.arch + ".block_count");
                info.n_expert      = read_gguf_u32_opt(gguf, info.arch + ".expert_count");
                info.n_expert_used = read_gguf_u32_opt(gguf, info.arch + ".expert_used_count");
                info.n_embd        = read_gguf_u32_opt(gguf, info.arch + ".embedding_length");
                got_meta = true;
            }
        }
        if (embd_shard.empty()) {
            const std::int64_t tid = gguf_find_tensor(gguf, "token_embd.weight");
            const ggml_tensor * t = tid >= 0 ? ggml_get_tensor(meta_ctx, "token_embd.weight") : nullptr;
            if (t) {
                embd_shard = cand;
                embd_off = gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, tid);
                info.embd_type = static_cast<std::uint32_t>(t->type);
                info.vocab_size = static_cast<std::uint64_t>(std::max<std::int64_t>(0, t->ne[1]));
                if (info.n_embd == 0 && t->ne[0] > 0) {
                    info.n_embd = static_cast<std::uint32_t>(t->ne[0]);
                }
                const std::size_t total_b = ggml_nbytes(t);
                embd_probe_bytes = std::min<std::size_t>(total_b, 4096U);
            }
        }
        ggml_free(meta_ctx);
        gguf_free(gguf);
        if (got_meta && !embd_shard.empty()) {
            break;
        }
    }

    Sha256 sha;
    std::ostringstream canonical;
    canonical << "PPR_MODEL_FP_V1|arch=" << info.arch
              << "|L=" << info.n_layer
              << "|E=" << info.n_expert
              << "|K=" << info.n_expert_used
              << "|H=" << info.n_embd
              << "|V=" << info.vocab_size
              << "|ET=" << info.embd_type;
    const std::string cstr = canonical.str();
    sha.update(cstr.data(), cstr.size());

    if (!embd_shard.empty() && embd_probe_bytes > 0) {
#ifdef _WIN32
        const int fd = _open(embd_shard.c_str(), _O_RDONLY | _O_BINARY);
#else
        const int fd = ::open(embd_shard.c_str(), O_RDONLY | O_CLOEXEC);
#endif
        if (fd >= 0) {
            std::vector<std::uint8_t> probe(embd_probe_bytes);
            std::size_t done = 0;
            while (done < embd_probe_bytes) {
#ifdef _WIN32
                if (_lseeki64(fd, static_cast<long long>(embd_off + done), SEEK_SET) < 0) break;
                const int n = _read(fd, probe.data() + done, static_cast<unsigned int>(embd_probe_bytes - done));
#else
                const ssize_t n = ::pread(fd, probe.data() + done, embd_probe_bytes - done,
                                          static_cast<off_t>(embd_off + done));
#endif
                if (n > 0) done += static_cast<std::size_t>(n);
                else if (n == 0 || errno != EINTR) break;
            }
#ifdef _WIN32
            _close(fd);
#else
            ::close(fd);
#endif
            if (done > 0) {
                sha.update(probe.data(), done);
            }
        }
    }
    sha.finish(info.sha256.data());
    return info;
}

HotspotProfile build_hotspot_profile_from_freq(
    const std::array<std::uint8_t, 32> & model_fingerprint,
    const std::vector<std::vector<std::uint16_t>> & expert_freq,
    std::size_t max_per_layer) {
    HotspotProfile out;
    out.model_fingerprint = model_fingerprint;
    out.n_layers = static_cast<std::uint32_t>(expert_freq.size());
    out.layers.resize(expert_freq.size());
    for (std::size_t il = 0; il < expert_freq.size(); ++il) {
        const auto & lf = expert_freq[il];
        auto & dst = out.layers[il];
        dst.reserve(std::min(lf.size(), max_per_layer));
        for (std::size_t e = 0; e < lf.size() && e <= UINT16_MAX; ++e) {
            if (lf[e] > 0U) {
                dst.push_back(HotspotProfileEntry{static_cast<std::uint16_t>(e), lf[e]});
            }
        }
        std::sort(dst.begin(), dst.end(), [](const HotspotProfileEntry & a, const HotspotProfileEntry & b) {
            if (a.weight != b.weight) {
                return a.weight > b.weight;
            }
            return a.expert_id < b.expert_id;
        });
        if (dst.size() > max_per_layer) {
            dst.resize(max_per_layer);
        }
    }
    return out;
}

HotspotProfile merge_hotspot_profiles(
    const HotspotProfile & previous,
    const HotspotProfile & current,
    unsigned int decay_shift,
    std::size_t max_per_layer) {
    if (previous.n_layers != current.n_layers ||
        previous.model_fingerprint != current.model_fingerprint) {
        return current;
    }
    HotspotProfile merged;
    merged.model_fingerprint = current.model_fingerprint;
    merged.n_layers = current.n_layers;
    merged.layers.resize(current.layers.size());
    for (std::size_t il = 0; il < current.layers.size(); ++il) {
        std::unordered_map<std::uint16_t, std::uint32_t> acc;
        if (il < previous.layers.size()) {
            for (const auto & ent : previous.layers[il]) {
                const std::uint32_t w = decay_shift < 16U ? (static_cast<std::uint32_t>(ent.weight) >> decay_shift) : 0U;
                if (w > 0U) {
                    acc[ent.expert_id] += w;
                }
            }
        }
        for (const auto & ent : current.layers[il]) {
            if (ent.weight > 0U) {
                acc[ent.expert_id] += static_cast<std::uint32_t>(ent.weight);
            }
        }
        auto & dst = merged.layers[il];
        dst.reserve(acc.size());
        for (const auto & kv : acc) {
            const std::uint16_t w = static_cast<std::uint16_t>(std::min<std::uint32_t>(kv.second, 65535U));
            if (w > 0U) {
                dst.push_back(HotspotProfileEntry{kv.first, w});
            }
        }
        std::sort(dst.begin(), dst.end(), [](const HotspotProfileEntry & a, const HotspotProfileEntry & b) {
            if (a.weight != b.weight) {
                return a.weight > b.weight;
            }
            return a.expert_id < b.expert_id;
        });
        if (dst.size() > max_per_layer) {
            dst.resize(max_per_layer);
        }
    }
    return merged;
}

bool save_hotspot_profile(const std::string & path,
                          const HotspotProfile & profile,
                          std::string * out_error) noexcept {
    try {
        if (path.empty()) {
            set_err(out_error, "empty hotspot profile path");
            return false;
        }
        if (profile.layers.size() != profile.n_layers) {
            set_err(out_error, "hotspot profile n_layers mismatch");
            return false;
        }
        std::uint32_t max_e = 0;
        std::uint32_t total_entries = 0;
        for (const auto & lv : profile.layers) {
            if (lv.size() > UINT16_MAX) {
                set_err(out_error, "layer entry count overflow");
                return false;
            }
            total_entries += static_cast<std::uint32_t>(lv.size());
            for (const auto & ent : lv) {
                if (static_cast<std::uint32_t>(ent.expert_id) + 1U > max_e) {
                    max_e = static_cast<std::uint32_t>(ent.expert_id) + 1U;
                }
            }
        }

        const std::size_t payload_bytes =
            profile.layers.size() * 2U + static_cast<std::size_t>(total_entries) * 4U;
        if (kHotspotHeaderBytes + payload_bytes + kHotspotHashBytes > kMaxHotspotFileBytes) {
            set_err(out_error, "hotspot profile exceeds 4 MiB hard bound");
            return false;
        }

        std::vector<std::uint8_t> buf;
        buf.reserve(kHotspotHeaderBytes + payload_bytes + kHotspotHashBytes);
        // Header (64 bytes):
        //   [0..7]   magic ("PPRHOT01")
        //   [8..11]  version (1)
        //   [12..15] n_layers
        //   [16..19] max_experts_hint
        //   [20..23] total_entries
        //   [24..55] model_fingerprint (32 bytes)
        //   [56..59] payload_bytes
        //   [60..63] reserved (0)
        buf.insert(buf.end(), kHotspotMagic, kHotspotMagic + 8);
        append_u32_le(buf, kHotspotVersion);
        append_u32_le(buf, profile.n_layers);
        append_u32_le(buf, max_e);
        append_u32_le(buf, total_entries);
        buf.insert(buf.end(), profile.model_fingerprint.begin(), profile.model_fingerprint.end());
        append_u32_le(buf, static_cast<std::uint32_t>(payload_bytes));
        append_u32_le(buf, 0U);

        for (const auto & lv : profile.layers) {
            append_u16_le(buf, static_cast<std::uint16_t>(lv.size()));
            for (const auto & ent : lv) {
                append_u16_le(buf, ent.expert_id);
                append_u16_le(buf, ent.weight);
            }
        }

        unsigned char digest[32];
        Sha256 sha;
        sha.update(buf.data(), buf.size());
        sha.finish(digest);
        buf.insert(buf.end(), digest, digest + 32);

        const std::filesystem::path dst_path(path);
        if (dst_path.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(dst_path.parent_path(), ec);
        }
#ifdef _WIN32
        const long pid = static_cast<long>(_getpid());
#else
        const long pid = static_cast<long>(::getpid());
#endif
        // P2-5: Exclusively create a unique per-save temporary file in the same directory
        // (PID + monotonic atomic counter + O_CREAT|O_EXCL) so concurrent same-process
        // contexts saving the same profile never truncate or interleave each other's writes.
        static std::atomic<std::uint64_t> g_tmp_seq{0};
        const std::uint64_t now_tick = static_cast<std::uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        std::string tmp_path;
        int fd = -1;
        for (int attempt = 0; attempt < 64; ++attempt) {
            const std::uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
            tmp_path = path + ".tmp." + std::to_string(pid) + "." + std::to_string(seq) +
                       "." + std::to_string(now_tick ^ static_cast<std::uint64_t>(attempt));
#ifdef _WIN32
            fd = _open(tmp_path.c_str(), _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY, _S_IREAD | _S_IWRITE);
#else
            fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, static_cast<mode_t>(0600));
#endif
            if (fd >= 0) {
                break;
            }
            if (errno != EEXIST) {
                set_err(out_error, "cannot create temporary hotspot profile: " + tmp_path);
                return false;
            }
        }
        if (fd < 0) {
            set_err(out_error, "cannot allocate unique temporary hotspot profile for writing: " + path);
            return false;
        }
        bool write_ok = true;
        std::size_t written = 0;
        while (written < buf.size()) {
            const std::size_t rem = buf.size() - written;
#ifdef _WIN32
            const unsigned int chunk = static_cast<unsigned int>(std::min<std::size_t>(rem, 1U << 30));
            const int n = _write(fd, buf.data() + written, chunk);
#else
            const ssize_t n = ::write(fd, buf.data() + written, rem);
#endif
            if (n <= 0) {
                if (n < 0 && errno == EINTR) {
                    continue;
                }
                write_ok = false;
                break;
            }
            written += static_cast<std::size_t>(n);
        }
#ifdef _WIN32
        const bool close_ok = (_close(fd) == 0);
#else
        const bool close_ok = (::close(fd) == 0);
#endif
        if (!write_ok || !close_ok) {
            std::error_code rm_ec;
            std::filesystem::remove(tmp_path, rm_ec);
            set_err(out_error, "failed writing hotspot profile: " + tmp_path);
            return false;
        }
        std::error_code ec;
        std::filesystem::rename(tmp_path, dst_path, ec);
        if (ec) {
            std::error_code rm_ec;
            std::filesystem::remove(tmp_path, rm_ec);
            set_err(out_error, "atomic rename failed for hotspot profile: " + path);
            return false;
        }
        return true;
    } catch (const std::exception & ex) {
        set_err(out_error, ex.what());
        return false;
    } catch (...) {
        set_err(out_error, "unknown error saving hotspot profile");
        return false;
    }
}

bool load_hotspot_profile(const std::string & path,
                          const std::array<std::uint8_t, 32> & expected_fingerprint,
                          const std::vector<std::size_t> & expected_layer_experts,
                          HotspotProfile & out_profile,
                          std::string * out_error) noexcept {
    try {
        out_profile = HotspotProfile{};
        if (path.empty()) {
            set_err(out_error, "empty hotspot profile path");
            return false;
        }
        std::error_code ec;
        if (!std::filesystem::exists(path, ec) || ec) {
            set_err(out_error, "hotspot profile does not exist");
            return false;
        }
        const auto fsize = std::filesystem::file_size(path, ec);
        if (ec || fsize < kHotspotHeaderBytes + kHotspotHashBytes || fsize > kMaxHotspotFileBytes) {
            set_err(out_error, "hotspot profile file size out of bounds");
            return false;
        }
        std::vector<std::uint8_t> buf(static_cast<std::size_t>(fsize));
        {
            std::ifstream ifs(path, std::ios::binary);
            if (!ifs.is_open()) {
                set_err(out_error, "cannot open hotspot profile for reading");
                return false;
            }
            ifs.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
            if (!ifs.good() || static_cast<std::size_t>(ifs.gcount()) != buf.size()) {
                set_err(out_error, "short read on hotspot profile");
                return false;
            }
        }

        if (std::memcmp(buf.data(), kHotspotMagic, 8) != 0) {
            set_err(out_error, "invalid hotspot profile magic");
            return false;
        }
        const std::uint32_t version = read_u32_le(buf.data() + 8);
        if (version != kHotspotVersion) {
            set_err(out_error, "unsupported hotspot profile version");
            return false;
        }

        // Verify SHA-256 over (header + payload) before parsing payload.
        const std::size_t signed_len = buf.size() - kHotspotHashBytes;
        unsigned char digest[32];
        Sha256 sha;
        sha.update(buf.data(), signed_len);
        sha.finish(digest);
        if (std::memcmp(digest, buf.data() + signed_len, 32) != 0) {
            set_err(out_error, "hotspot profile SHA-256 checksum mismatch (corrupted/truncated)");
            return false;
        }

        const std::uint32_t n_layers = read_u32_le(buf.data() + 12);
        const std::uint32_t total_entries = read_u32_le(buf.data() + 20);
        std::array<std::uint8_t, 32> fp{};
        std::memcpy(fp.data(), buf.data() + 24, 32);
        const std::uint32_t payload_bytes = read_u32_le(buf.data() + 56);
        const std::uint32_t reserved = read_u32_le(buf.data() + 60);
        if (reserved != 0U) {
            set_err(out_error, "non-zero reserved header field in hotspot profile");
            return false;
        }
        if (kHotspotHeaderBytes + static_cast<std::size_t>(payload_bytes) != signed_len) {
            set_err(out_error, "hotspot profile payload_bytes mismatch");
            return false;
        }
        if (fp != expected_fingerprint) {
            set_err(out_error, "hotspot profile model_fingerprint mismatch");
            return false;
        }
        if (n_layers != expected_layer_experts.size()) {
            set_err(out_error, "hotspot profile n_layers mismatch");
            return false;
        }

        HotspotProfile parsed;
        parsed.model_fingerprint = fp;
        parsed.n_layers = n_layers;
        parsed.layers.resize(n_layers);

        std::size_t cursor = kHotspotHeaderBytes;
        std::uint32_t seen_entries = 0;
        std::vector<std::uint8_t> seen_id;
        for (std::size_t il = 0; il < n_layers; ++il) {
            if (cursor + 2U > signed_len) {
                set_err(out_error, "truncated layer header in hotspot profile");
                return false;
            }
            const std::uint16_t cnt = read_u16_le(buf.data() + cursor);
            cursor += 2U;
            const std::size_t layer_max = expected_layer_experts[il];
            if (cnt > layer_max) {
                set_err(out_error, "layer entry count exceeds model expert count");
                return false;
            }
            if (cursor + static_cast<std::size_t>(cnt) * 4U > signed_len) {
                set_err(out_error, "truncated layer entries in hotspot profile");
                return false;
            }
            seen_id.assign(layer_max, 0U);
            auto & dst = parsed.layers[il];
            dst.reserve(cnt);
            for (std::uint16_t i = 0; i < cnt; ++i) {
                const std::uint16_t eid = read_u16_le(buf.data() + cursor);
                const std::uint16_t wt = read_u16_le(buf.data() + cursor + 2U);
                cursor += 4U;
                if (eid >= layer_max || seen_id[eid] != 0U) {
                    set_err(out_error, "invalid or duplicate expert_id in hotspot profile");
                    return false;
                }
                seen_id[eid] = 1U;
                dst.push_back(HotspotProfileEntry{eid, wt});
                ++seen_entries;
            }
        }
        if (cursor != signed_len || seen_entries != total_entries) {
            set_err(out_error, "hotspot profile trailing bytes or total_entries mismatch");
            return false;
        }

        out_profile = std::move(parsed);
        return true;
    } catch (const std::exception & ex) {
        set_err(out_error, ex.what());
        return false;
    } catch (...) {
        set_err(out_error, "unknown error loading hotspot profile");
        return false;
    }
}

} // namespace ppr
