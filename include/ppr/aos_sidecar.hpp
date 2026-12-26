#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace ppr {

class ExpertSource;

inline constexpr std::array<char, 8> kAosMagic = {'P', 'P', 'R', 'A', 'O', 'S', '0', '1'};
// Format v2: adds per-role 64-bit XXH64 payload digests, per-shard source file identity
// (with nanosecond mtime/ctime + racy-timestamp guard), and packed-weights SHA-256.
inline constexpr std::uint16_t kAosVersion = 2U;
inline constexpr std::uint32_t kAosDefaultAlign = 4096U;
inline constexpr std::size_t kAosHeaderBytes = 128U;
inline constexpr std::size_t kAosShardIdentBytes = 56U;
inline constexpr std::size_t kAosDirEntryBytes = 64U;
inline constexpr std::size_t kAosTrailerBytes = 32U;

inline constexpr std::uint16_t kAosHeaderFlagPartialLayers = 1U << 0;

// Fixed 128-byte on-disk header (little-endian).
struct AosHeader {
    std::array<char, 8> magic = kAosMagic;
    std::uint16_t version = kAosVersion;
    std::uint16_t flags = 0;
    std::uint32_t align_bytes = kAosDefaultAlign;
    std::uint32_t n_layers = 0;
    std::uint32_t n_experts = 0;
    std::uint32_t dir_offset = static_cast<std::uint32_t>(kAosHeaderBytes);
    std::uint32_t dir_entries = 0;
    std::array<std::uint8_t, 32> model_fingerprint{};
    std::array<std::uint8_t, 32> packed_payload_sha256{};
    std::uint32_t n_shards = 0;
    std::uint32_t reserved = 0;
    std::int64_t pack_start_ns = 0;
    std::uint64_t packed_payload_bytes = 0;
    std::uint64_t reserved2 = 0;
};

// Fixed 56-byte on-disk source shard identity record (little-endian).
struct AosShardIdent {
    std::uint64_t device = 0;
    std::uint64_t inode = 0;
    std::uint64_t size = 0;
    std::int64_t mtime_sec = 0;
    std::int64_t mtime_nsec = 0;
    std::int64_t ctime_sec = 0;
    std::int64_t ctime_nsec = 0;

    bool operator==(const AosShardIdent & o) const noexcept {
        return device == o.device && inode == o.inode && size == o.size &&
               mtime_sec == o.mtime_sec && mtime_nsec == o.mtime_nsec &&
               ctime_sec == o.ctime_sec && ctime_nsec == o.ctime_nsec;
    }
    bool operator!=(const AosShardIdent & o) const noexcept { return !(*this == o); }
};

// Fixed 64-byte on-disk directory entry (little-endian), indexed by layer * n_experts + expert.
// total_aligned_bytes == 0 means this (layer, expert) is not packed in the sidecar (fall back to GGUF).
struct AosDirEntry {
    std::uint64_t file_offset = 0;
    std::uint32_t role_off[3] = {0, 0, 0};
    std::uint32_t role_size[3] = {0, 0, 0};
    std::uint32_t total_aligned_bytes = 0;
    std::uint32_t flags = 0;
    std::uint64_t role_hash[3] = {0, 0, 0};

    bool packed() const noexcept { return total_aligned_bytes != 0; }
};

struct AosPackOptions {
    // Inclusive [start, end] physical layer ranges to pack. Empty means all MoE layers.
    std::vector<std::pair<std::size_t, std::size_t>> layer_ranges;
    // Alignment in bytes (must be power of 2 and >= 4096).
    std::uint32_t align_bytes = kAosDefaultAlign;
    // Bounded RAM budget for streaming read + interleave buffers (<= 128 MiB default).
    std::size_t max_ram_bytes = 128ULL << 20;
    // Optional progress callback: (layers_done, layers_total, bytes_written).
    std::function<void(std::size_t, std::size_t, std::uint64_t)> progress_cb;
};

struct AosPackStats {
    std::size_t total_moe_layers = 0;
    std::size_t packed_layers = 0;
    std::size_t skipped_scaled_layers = 0;
    std::size_t packed_experts = 0;
    std::uint64_t payload_bytes = 0;
    std::uint64_t aligned_data_bytes = 0;
    std::uint64_t final_file_bytes = 0;
    std::array<std::uint8_t, 32> model_fingerprint{};
    std::array<std::uint8_t, 32> packed_payload_sha256{};
};

// Pure read-only size and packability estimate for a PPRAOS01 v2 sidecar (no disk I/O).
struct AosSidecarEstimate {
    std::size_t total_moe_layers = 0;
    std::size_t packable_layers = 0;
    std::size_t skipped_scaled_layers = 0;
    std::size_t packable_experts = 0;
    std::uint64_t payload_bytes = 0;
    std::uint64_t aligned_data_bytes = 0;
    std::uint64_t estimated_file_bytes = 0;
};

// Outcome of startup auto-pack orchestration (fail-soft on space/permission/I/O errors).
struct AosAutoPackResult {
    bool ok = false;
    bool packed_now = false;
    bool reused_existing = false;
    std::string status;
    std::string target_path;
    std::string detail;
    std::size_t stale_tmp_cleaned = 0;
    std::uint64_t final_file_bytes = 0;
    std::uint64_t elapsed_ms = 0;
};

// Fast portable 64-bit XXH64 content digest for per-role AoS runtime verification.
std::uint64_t aos_hash_role_bytes(const void * data, std::size_t bytes) noexcept;

// Captures live nanosecond-precision source shard identity from an open file descriptor.
bool capture_aos_shard_ident_fd(int fd, AosShardIdent & out) noexcept;

// Deterministic SHA-256 fingerprint derived from GGUF layer count, expert count, shard sizes,
// tensor layouts, and shard payload samples (fast-path rejection).
std::array<std::uint8_t, 32> compute_aos_model_fingerprint(const ExpertSource & source);

// Computes exact sidecar size and packable expert counts in memory without writing to disk.
AosSidecarEstimate estimate_aos_sidecar_bytes(const ExpertSource & source,
                                              const AosPackOptions & options = {}) noexcept;

// Resolves the platform-appropriate AoS sidecar cache directory without creating it.
std::string resolve_default_aos_cache_dir(const std::string & explicit_dir = "") noexcept;

// Sanitizes a model path basename into a deterministic, filesystem-safe stem.
std::string sanitize_aos_model_stem(const std::string & model_path);

// Encodes the first 8 bytes of a 32-byte model fingerprint as 16 lowercase hex digits.
std::string format_aos_fingerprint_hex16(const std::array<std::uint8_t, 32> & fp);

// Builds a deterministic sidecar cache path `<cache_dir>/<stem>.<fp16>[.<scope_tag>].ppr-aos`.
std::string build_aos_cache_target_path(const std::string & cache_dir,
                                        const std::string & model_path,
                                        const std::string & fp_hex16,
                                        const std::string & scope_tag = "");

// Read-only statvfs() free-space probe walking up to the nearest existing ancestor directory.
bool probe_aos_cache_dir_space(const std::string & dir_path,
                               std::uint64_t & out_avail_bytes,
                               std::string & out_error) noexcept;

// Creates `dir_path` recursively when absent (used only during load-time packing, never dry-run).
bool ensure_aos_cache_dir(const std::string & dir_path, std::string & out_error) noexcept;

// Unlinks orphaned `<target_basename>.tmp.<pid>[.<seq>]` files whose creator PID is dead.
std::size_t cleanup_dead_pid_aos_tmps(const std::string & target_path) noexcept;

// Explicit little-endian serialization helpers (no struct padding / host-endian assumptions).
void encode_aos_header(const AosHeader & hdr, std::uint8_t out[kAosHeaderBytes]) noexcept;
bool decode_aos_header(const std::uint8_t in[kAosHeaderBytes], AosHeader & out) noexcept;
void encode_aos_shard_ident(const AosShardIdent & sid, std::uint8_t out[kAosShardIdentBytes]) noexcept;
void decode_aos_shard_ident(const std::uint8_t in[kAosShardIdentBytes], AosShardIdent & out) noexcept;
void encode_aos_dir_entry(const AosDirEntry & ent, std::uint8_t out[kAosDirEntryBytes]) noexcept;
void decode_aos_dir_entry(const std::uint8_t in[kAosDirEntryBytes], AosDirEntry & out) noexcept;

// Packs selected MoE layers of `source` into an atomic, 4 KiB-aligned PPRAOS01 v2 sidecar file.
// Writes to `<out_path>.tmp.<pid>`, calls fsync(), and atomically renames to `out_path`.
// Original GGUF files are opened read-only and never modified.
AosPackStats pack_aos_sidecar(const ExpertSource & source,
                              const std::string & out_path,
                              const AosPackOptions & options = {});

// Coordinates exclusive lock acquisition, dead-PID orphan cleanup, secondary cache reuse check,
// space precheck, and fail-soft packing into `target_path`.
AosAutoPackResult ensure_aos_sidecar_auto_packed(
    const ExpertSource & source,
    const std::string & target_path,
    const AosPackOptions & options,
    std::uint64_t min_free_bytes,
    const std::function<bool(const std::string &)> & verify_existing_cb) noexcept;

} // namespace ppr
