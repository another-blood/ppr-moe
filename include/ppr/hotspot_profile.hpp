#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ppr {

struct ModelFingerprintInfo {
    std::string arch;
    std::string model_name;
    std::uint32_t n_layer = 0;
    std::uint32_t n_expert = 0;
    std::uint32_t n_expert_used = 0;
    std::uint32_t n_embd = 0;
    std::uint64_t vocab_size = 0;
    std::uint32_t embd_type = 0;
    std::array<std::uint8_t, 32> sha256{};
};

// Computes deterministic 32-byte SHA-256 fingerprint from GGUF model metadata + first 4 KiB
// of token_embd.weight (supports single-file & multi-shard GGUF; path-independent).
ModelFingerprintInfo compute_model_fingerprint_from_gguf(const std::string & model_path);

bool is_nonzero_fingerprint(const std::array<std::uint8_t, 32> & fp) noexcept;
std::string fingerprint_to_hex(const std::array<std::uint8_t, 32> & fp);

// Lightweight persisted per-layer hotspot expert ID profile ("PPRHOT01").
// Contains ONLY model fingerprint + ranked expert IDs & compact frequency weights
// (zero weights, zero prompt/token plaintext, typically 2-12 KiB).
// Strictly fail-closed on load: any magic/version/checksum/fingerprint/bounds
// mismatch returns false and leaves caller to fall back cleanly to cold start.
struct HotspotProfileEntry {
    std::uint16_t expert_id = 0;
    std::uint16_t weight = 0;
};

struct HotspotProfile {
    std::array<std::uint8_t, 32> model_fingerprint{};
    std::uint32_t n_layers = 0;
    std::vector<std::vector<HotspotProfileEntry>> layers;

    std::size_t total_entries() const noexcept {
        std::size_t sum = 0;
        for (const auto & lv : layers) {
            sum += lv.size();
        }
        return sum;
    }
};

// Build a compact sorted (descending weight) profile from live per-layer decayed frequencies.
HotspotProfile build_hotspot_profile_from_freq(
    const std::array<std::uint8_t, 32> & model_fingerprint,
    const std::vector<std::vector<std::uint16_t>> & expert_freq,
    std::size_t max_per_layer = 64);

// Gently decay a previously loaded profile (right-shift by decay_shift) and merge with
// the current session profile, keeping top max_per_layer experts per layer.
HotspotProfile merge_hotspot_profiles(
    const HotspotProfile & previous,
    const HotspotProfile & current,
    unsigned int decay_shift = 1,
    std::size_t max_per_layer = 64);

// Atomic write (tmp + rename) with 64-byte header + compact payload + trailing 32-byte SHA-256.
bool save_hotspot_profile(const std::string & path,
                          const HotspotProfile & profile,
                          std::string * out_error = nullptr) noexcept;

// Strictly fail-closed loader: verifies magic, version, SHA-256 integrity, model_fingerprint,
// n_layers, per-layer expert ID bounds, uniqueness, and exact byte length.
bool load_hotspot_profile(const std::string & path,
                          const std::array<std::uint8_t, 32> & expected_fingerprint,
                          const std::vector<std::size_t> & expected_layer_experts,
                          HotspotProfile & out_profile,
                          std::string * out_error = nullptr) noexcept;

} // namespace ppr
