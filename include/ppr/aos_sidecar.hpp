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
inline constexpr std::uint16_t kAosVersion = 1U;
inline constexpr std::uint32_t kAosDefaultAlign = 4096U;
inline constexpr std::size_t kAosHeaderBytes = 64U;
inline constexpr std::size_t kAosDirEntryBytes = 40U;
inline constexpr std::size_t kAosTrailerBytes = 32U;

inline constexpr std::uint16_t kAosHeaderFlagPartialLayers = 1U << 0;

// Fixed 64-byte on-disk header (little-endian).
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
};

// Fixed 40-byte on-disk directory entry (little-endian), indexed by layer * n_experts + expert.
// total_aligned_bytes == 0 means this (layer, expert) is not packed in the sidecar (fall back to GGUF).
struct AosDirEntry {
    std::uint64_t file_offset = 0;
    std::uint32_t role_off[3] = {0, 0, 0};
    std::uint32_t role_size[3] = {0, 0, 0};
    std::uint32_t total_aligned_bytes = 0;
    std::uint32_t flags = 0;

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
};

// Deterministic SHA-256 fingerprint derived from GGUF layer count, expert count, shard sizes,
// and every (layer, role) tensor type/shape/size/offset/shard across all shards.
std::array<std::uint8_t, 32> compute_aos_model_fingerprint(const ExpertSource & source);

// Explicit little-endian serialization helpers (no struct padding / host-endian assumptions).
void encode_aos_header(const AosHeader & hdr, std::uint8_t out[kAosHeaderBytes]) noexcept;
bool decode_aos_header(const std::uint8_t in[kAosHeaderBytes], AosHeader & out) noexcept;
void encode_aos_dir_entry(const AosDirEntry & ent, std::uint8_t out[kAosDirEntryBytes]) noexcept;
void decode_aos_dir_entry(const std::uint8_t in[kAosDirEntryBytes], AosDirEntry & out) noexcept;

// Packs selected MoE layers of `source` into an atomic, 4 KiB-aligned PPRAOS01 sidecar file.
// Writes to `<out_path>.tmp.<pid>`, calls fsync(), and atomically renames to `out_path`.
// Original GGUF files are opened read-only and never modified.
AosPackStats pack_aos_sidecar(const ExpertSource & source,
                              const std::string & out_path,
                              const AosPackOptions & options = {});

} // namespace ppr
