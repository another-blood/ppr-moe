#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>

namespace ppr {

enum class SpecAdaptiveDraftMode : std::uint8_t {
    off         = 0,
    auto_select = 1,
    on          = 2,
};

inline const char * spec_adaptive_draft_mode_name(SpecAdaptiveDraftMode m) noexcept {
    switch (m) {
        case SpecAdaptiveDraftMode::off:         return "off";
        case SpecAdaptiveDraftMode::auto_select: return "auto";
        case SpecAdaptiveDraftMode::on:          return "on";
    }
    return "off";
}

enum class SpecAdaptiveDraftPolicy : std::uint8_t {
    legacy_bytes  = 0, // v0.6.2 baseline: 48/128/256 MiB absolute H2D bytes + unconditional nvme/layer >= 1.5
    rel_acc       = 1, // Relative miss/K + rejection-weighted NVMe pressure (no absolute H2D byte cliff)
    exposed_ratio = 2, // Callback stall ratio proxy (copy_ns/wall_ns) + rejection-weighted NVMe + relative miss/K
};

inline const char * spec_adaptive_draft_policy_name(SpecAdaptiveDraftPolicy p) noexcept {
    switch (p) {
        case SpecAdaptiveDraftPolicy::legacy_bytes:  return "legacy_bytes";
        case SpecAdaptiveDraftPolicy::rel_acc:       return "rel_acc";
        case SpecAdaptiveDraftPolicy::exposed_ratio: return "exposed_ratio";
    }
    return "rel_acc";
}

// v0.6.6 Track 2: Independent per-bucket acceptance / sleep isolation for chained drafters
// (e.g. ngram-mod,draft-mtp or ngram-mod,draft-simple) so zero-cost ngram misses never
// poison or sleep the model drafter, and a small model_draft cap (D=2) never shrinks ngram D=8.
enum class SpecDrafterBucket : std::uint8_t {
    default_single  = 0,
    ngram_zero_cost = 1,
    model_draft     = 2,
};

// v0.6.4 Track 1A: Explicit 3-state speculative draft action per slot.
enum class SpecDraftAction : std::int32_t {
    inherit_upstream = -1, // Do not override upstream n_draft_max
    skip_draft       =  0, // Explicitly skip drafting for this slot this step (D=0 sleep)
    cap_d            =  1, // Cap this slot's draft length to max_d >= 1
};

struct SpecDraftDecision {
    SpecDraftAction action = SpecDraftAction::inherit_upstream;
    std::uint32_t   max_d  = 0; // valid when action == cap_d
};

enum class SpecSleepMode : std::uint8_t {
    off         = 0,
    auto_select = 1, // Enable per-slot D=0 sleep when paged_layers > 0 && residency < 0.70
    on          = 2, // Force-enable per-slot D=0 sleep even at higher residency (for ablation)
};

inline const char * spec_sleep_mode_name(SpecSleepMode m) noexcept {
    switch (m) {
        case SpecSleepMode::off:         return "off";
        case SpecSleepMode::auto_select: return "auto";
        case SpecSleepMode::on:          return "on";
    }
    return "auto";
}

struct SpecAdaptiveDraftConfig {
    SpecAdaptiveDraftMode   mode = SpecAdaptiveDraftMode::auto_select;
    SpecAdaptiveDraftPolicy policy = SpecAdaptiveDraftPolicy::rel_acc;
    SpecSleepMode           sleep_mode = SpecSleepMode::auto_select;
    std::uint32_t user_max_d = 0;           // Hard upper cap (<= 15); 0 = speculative disabled
    std::uint32_t min_d = 2;                // Floor draft length when active & awake
    std::uint32_t max_d_cap = 0;            // Optional extra upper cap (0 = open / use user_max_d)
    std::uint32_t sleep_initial_tokens = 16;// Initial committed tokens to sleep before wake probe
    std::uint32_t sleep_max_tokens = 64;    // Backoff ceiling for consecutive failed wake probes
    std::size_t   paged_layers = 0;         // 0 = all-resident (never restrict D in auto mode)
    std::size_t   top_k = 8;                // Active experts per token per MoE layer
    double        initial_vram_residency = 1.0; // Effective Resident + L1 + L2 ratio
};

struct SpecAdaptiveDraftStats {
    SpecAdaptiveDraftMode   mode = SpecAdaptiveDraftMode::off;
    SpecAdaptiveDraftPolicy policy = SpecAdaptiveDraftPolicy::rel_acc;
    SpecSleepMode           sleep_mode = SpecSleepMode::off;
    bool          active = false;
    bool          sleep_enabled = false;
    std::uint32_t user_max_d = 0;
    std::uint32_t initial_d = 0;
    std::uint32_t current_d = 0;
    std::uint32_t min_d_seen = 0;
    std::uint32_t max_d_seen = 0;
    std::uint64_t verify_steps = 0;
    std::uint64_t accept_steps = 0;
    std::uint64_t total_drafted = 0;
    std::uint64_t total_accepted = 0;
    std::uint64_t shrinks = 0;
    std::uint64_t grows = 0;
    std::uint64_t sleep_entries = 0;
    std::uint64_t sleep_skipped_steps = 0;
    std::uint64_t sleep_probes = 0;
    std::uint64_t sleep_empty_probes = 0;
    std::uint64_t sleep_wakes = 0;
    double        ema_accepted = 0.0;
    double        ema_accept_rate = 0.0;
    double        ema_miss_per_layer = 0.0;
    double        ema_h2d_mib = 0.0;
    double        ema_nvme_reads = 0.0;
    double        ema_exposed_copy_ratio = 0.0;
};

// MoE paging-aware adaptive speculative draft length controller (pure core-0diff).
// Splits shared device-level MoE paging telemetry (union misses, H2D, NVMe, callback stall)
// from per-slot acceptance & D=0 sleep/wake state so a low-acceptance prose request never
// penalizes concurrent code requests, and resets cleanly on slot release/cancel/reuse.
class SpecAdaptiveDraftController {
public:
    SpecAdaptiveDraftController() = default;

    void configure(const SpecAdaptiveDraftConfig & cfg) noexcept;
    void update_residency(double effective_vram_residency) noexcept;

    // Shared device-level telemetry from explicit speculative verification batch (n_tokens == D + 1).
    void observe_verify_batch(std::size_t verify_tokens,
                              std::uint64_t union_misses,
                              std::uint64_t h2d_bytes,
                              std::uint64_t nvme_reads,
                              double exposed_copy_ratio = 0.0) noexcept;

    // Per-slot acceptance update after sampler verifies drafted tokens.
    void observe_slot_accept(std::int32_t slot_id,
                             std::uint32_t n_drafted,
                             std::uint32_t n_accepted) noexcept {
        observe_slot_accept_bucket(slot_id, SpecDrafterBucket::default_single, n_drafted, n_accepted);
    }
    void observe_slot_accept_bucket(std::int32_t slot_id,
                                    SpecDrafterBucket bucket,
                                    std::uint32_t n_drafted,
                                    std::uint32_t n_accepted) noexcept;

    // Resolve a wake probe when drafting was actually attempted for this slot and returned 0 candidates
    // (never called when skipped due to full batch room), applying bounded exponential sleep backoff.
    void observe_slot_probe_empty(std::int32_t slot_id) noexcept {
        observe_slot_probe_empty_bucket(slot_id, SpecDrafterBucket::default_single);
    }
    void observe_slot_probe_empty_bucket(std::int32_t slot_id,
                                         SpecDrafterBucket bucket) noexcept;

    // Advance per-slot sleep counter strictly on real committed tokens (across all buckets of slot_id).
    void observe_slot_committed_tokens(std::int32_t slot_id,
                                       std::uint32_t n_committed) noexcept;

    // Immediately clear all per-slot acceptance / sleep state on slot release, cancel, or reuse.
    void reset_slot(std::int32_t slot_id) noexcept;

    // Explicit 3-state draft decision for this slot:
    //   inherit_upstream (-1), skip_draft (0), or cap_d (max_d >= 1).
    SpecDraftDecision decide_slot(std::int32_t slot_id, std::uint32_t user_cap) noexcept {
        return decide_slot_bucket(slot_id, SpecDrafterBucket::default_single, user_cap);
    }
    SpecDraftDecision decide_slot_bucket(std::int32_t slot_id,
                                         SpecDrafterBucket bucket,
                                         std::uint32_t user_cap) noexcept;

    // Legacy single-slot wrappers (forward to slot_id = 0).
    void observe_accept(std::uint32_t n_drafted, std::uint32_t n_accepted) noexcept {
        observe_slot_accept(0, n_drafted, n_accepted);
    }
    std::uint32_t recommended_d(std::uint32_t user_cap) const noexcept;

    bool active() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return active_;
    }
    bool sleep_enabled() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return sleep_enabled_;
    }
    SpecAdaptiveDraftStats stats() const noexcept;
    std::string summary_json() const;

private:
    struct SlotState {
        std::uint32_t current_d = 0;
        std::uint32_t hold_steps = 0;
        std::uint64_t accept_steps = 0;
        std::uint64_t total_drafted = 0;
        std::uint64_t total_accepted = 0;
        double        ema_accepted = 0.0;
        double        ema_accept_rate = 0.0;
        std::uint32_t low_acc_streak = 0;
        bool          sleeping = false;
        bool          probe_pending = false;
        std::uint32_t sleep_tokens_remaining = 0;
        std::uint32_t sleep_interval = 16;
    };

    static std::uint64_t make_slot_bucket_key(std::int32_t slot_id, SpecDrafterBucket bucket) noexcept {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(slot_id)) << 8) |
               static_cast<std::uint64_t>(static_cast<std::uint8_t>(bucket));
    }

    std::uint32_t compute_start_d() const noexcept;
    std::uint32_t compute_paging_ceiling(double slot_accept_rate, bool has_slot_accept) const noexcept;
    void recompute_slot_d(SlotState & st) noexcept;
    SlotState & ensure_slot(std::int32_t slot_id, SpecDrafterBucket bucket = SpecDrafterBucket::default_single) noexcept;
    bool compute_sleep_enabled() const noexcept;

    SpecAdaptiveDraftConfig cfg_{};
    bool          active_ = false;
    bool          sleep_enabled_ = false;
    std::uint32_t initial_d_ = 0;
    std::uint32_t current_d_ = 0; // last updated slot's D (for summary/legacy recommended_d)
    std::uint32_t min_d_seen_ = 0;
    std::uint32_t max_d_seen_ = 0;

    std::uint64_t verify_steps_ = 0;
    std::uint64_t accept_steps_ = 0;
    std::uint64_t total_drafted_ = 0;
    std::uint64_t total_accepted_ = 0;
    std::uint64_t shrinks_ = 0;
    std::uint64_t grows_ = 0;
    std::uint64_t sleep_entries_ = 0;
    std::uint64_t sleep_skipped_steps_ = 0;
    std::uint64_t sleep_probes_ = 0;
    std::uint64_t sleep_empty_probes_ = 0;
    std::uint64_t sleep_wakes_ = 0;

    double ema_accepted_ = 0.0;
    double ema_accept_rate_ = 0.0;
    double ema_miss_per_layer_ = 0.0;
    double ema_h2d_mib_ = 0.0;
    double ema_nvme_reads_ = 0.0;
    double ema_exposed_copy_ratio_ = 0.0;
    double effective_residency_ = 1.0;

    std::unordered_map<std::uint64_t, SlotState> slots_;
    mutable std::mutex mu_;
};

SpecAdaptiveDraftMode parse_spec_adaptive_draft_env() noexcept;
SpecAdaptiveDraftPolicy parse_spec_adaptive_policy_env() noexcept;
SpecSleepMode parse_spec_sleep_mode_env() noexcept;
std::uint32_t parse_spec_adaptive_cap_d_env() noexcept;

} // namespace ppr
