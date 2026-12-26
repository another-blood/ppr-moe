#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ppr {

struct ResolvedRuntimeConfig;

enum class SlotMicrobatchMode {
    auto_select = 0,
    on          = 1,
    off         = 2,
};

const char * slot_microbatch_mode_name(SlotMicrobatchMode mode) noexcept;
SlotMicrobatchMode parse_slot_microbatch_mode(const char * s,
                                              SlotMicrobatchMode fallback = SlotMicrobatchMode::auto_select) noexcept;

struct SlotMicrobatchConfig {
    SlotMicrobatchMode mode = SlotMicrobatchMode::off;
    // Maximum number of concurrent generating (decode) slots admitted into a single decode microbatch
    // (default 16 = HeteroExperts::kMaxDecodeBatchTokens). Keeping up to 16 slots co-batched
    // amortizes dense weights and shared experts across concurrent streams; when active generating
    // slots exceed this cap (or user sets a lower latency/VRAM cap via PPR_SLOT_SCHED_MAX_DECODE_BATCH),
    // slots are grouped by prefix cluster + temporal quantum with bounded starvation fairness:
    //   - Urgent decode slots (wait >= max_slot_wait) strictly preempt prefill and burst bias.
    //   - When N > max_decode_batch generating slots are simultaneously ready, each urgent slot
    //     is bounded by max_slot_wait + ceil(N / max_decode_batch) decode iterations.
    std::uint32_t max_decode_batch = 16;
    // Number of consecutive decode iterations to favor the current prefix cluster before rotating.
    std::uint32_t cluster_quantum = 2;
    // Maximum consecutive iterations any ready slot may be deferred before becoming urgent.
    std::uint32_t max_slot_wait = 3;
    // Maximum consecutive pure-decode iterations while prefill slots are waiting before running
    // a pure-prefill iteration (prevents prefill starvation while maintaining phase purity).
    std::uint32_t max_prefill_wait = 4;
};

struct SlotCandidate {
    int slot_id = -1;
    bool is_generating = false; // true = decode, false = prefill/started
    std::uint64_t prefix_hash = 0;
    std::uint32_t prompt_len = 0;
};

struct SlotMicrobatchPlan {
    bool active = false;
    bool run_decode = true;
    bool run_prefill = true;
    std::vector<int> decode_slot_ids;
    std::vector<int> prefill_slot_ids;
};

struct SlotMicrobatchStats {
    std::uint64_t iterations = 0;
    std::uint64_t decode_pure_batches = 0;
    std::uint64_t prefill_pure_batches = 0;
    std::uint64_t phase_splits = 0;
    std::uint64_t cluster_grouped_batches = 0;
    std::uint64_t urgent_fairness_grants = 0;
    std::uint32_t max_observed_wait = 0;
    std::uint32_t current_max_wait = 0;
};

// Computes a deterministic 64-bit prefix cluster fingerprint from the leading prompt tokens
// (up to max_prefix_tokens, default 64). Requests sharing a system prompt / shared document
// prefix map to the exact same cluster hash.
std::uint64_t compute_slot_prefix_hash(const std::int32_t * tokens,
                                       std::size_t n_tokens,
                                       std::size_t max_prefix_tokens = 64) noexcept;

// Expert-aware microbatch scheduler for multi-concurrent (-np > 1) MoE paging in llama-server.
// Pure scheduling policy: decides which ready slots enter the current batch without sharing
// KV state, sampler state, or task buffers across slots. Cancelling/releasing a slot removes it
// automatically on the next plan() call with zero effect on sibling slots.
class SlotMicrobatchScheduler {
public:
    SlotMicrobatchScheduler() = default;
    explicit SlotMicrobatchScheduler(const SlotMicrobatchConfig & cfg);

    // Build configuration from environment variables:
    //   PPR_SLOT_SCHED_EXPERT_AWARE=off|auto|on (default off)
    //   PPR_SLOT_SCHED_MAX_DECODE_BATCH=<1..16> (default 16)
    //   PPR_SLOT_SCHED_CLUSTER_QUANTUM=<1..8>   (default 2)
    //   PPR_SLOT_SCHED_MAX_WAIT=<1..16>         (default 3)
    //   PPR_SLOT_SCHED_MAX_PREFILL_WAIT=<1..16> (default 4)
    static SlotMicrobatchConfig config_from_env();
    // Build configuration honoring per-instance ResolvedRuntimeConfig overrides first, falling back to env only when Unset.
    static SlotMicrobatchConfig config_from_runtime_config(const ResolvedRuntimeConfig & rt);

    void configure(const SlotMicrobatchConfig & cfg);
    void reset() noexcept;

    bool is_enabled(bool is_paged_moe, std::size_t n_slots) const noexcept;

    // Select the ordered decode and/or prefill slot IDs for the current server iteration.
    // When !is_enabled(is_paged_moe, n_slots), returns active=false with all candidates passed
    // through in original order (exact upstream behavior).
    SlotMicrobatchPlan plan(const std::vector<SlotCandidate> & candidates,
                            bool is_paged_moe,
                            std::size_t n_slots);

    // Reconcile wait counters against the subset of planned slots actually admitted into the
    // server batch (e.g. when n_batch fills before all planned prefill slots fit). Any planned
    // slot NOT in `admitted_slot_ids` restores its pre-plan wait + 1 instead of staying reset.
    void reconcile_admitted_slots(const std::vector<int> & admitted_slot_ids);

    const SlotMicrobatchConfig & config() const noexcept { return cfg_; }
    const SlotMicrobatchStats & stats() const noexcept { return stats_; }
    std::uint32_t current_max_wait_age() const noexcept { return stats_.current_max_wait; }
    std::string summary_line() const;

private:
    void refresh_current_max_wait() noexcept;

    SlotMicrobatchConfig cfg_{};
    SlotMicrobatchStats stats_{};
    std::unordered_map<int, std::uint32_t> slot_wait_iters_;
    std::unordered_map<int, std::uint32_t> last_planned_prev_wait_;
    std::uint32_t prefill_wait_iters_ = 0;
    std::uint32_t consec_prefill_streak_ = 0;
    std::uint64_t active_cluster_hash_ = 0;
    bool has_active_cluster_ = false;
    std::uint32_t active_cluster_streak_ = 0;
};

} // namespace ppr
