#pragma once

#include "ppr/execution_facts.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace ppr {

struct ResolvedRuntimeConfig;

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

// Per-instance resolvers honoring ResolvedRuntimeConfig overrides first, falling back to env only when Unset.
SpecAdaptiveDraftPolicy resolve_spec_adaptive_policy(const ResolvedRuntimeConfig & rt) noexcept;
SpecSleepMode           resolve_spec_sleep_mode(const ResolvedRuntimeConfig & rt) noexcept;
std::uint32_t           resolve_spec_adaptive_cap_d(const ResolvedRuntimeConfig & rt) noexcept;

// v0.6.14: Lightweight EAGLE-3 --spec-auto compatibility validator & metadata-driven
// external draft VRAM estimator (shared by llama-server and unit tests; 0 ggml/ diff).
struct Eagle3DraftMeta {
    bool is_eagle3 = false;
    bool metadata_invalid = false;
    std::string metadata_error;
    std::uint32_t block_count = 0;
    std::uint32_t n_embd = 0;
    std::uint32_t n_vocab = 0;
    std::uint32_t target_hidden_size = 0;
    bool has_target_hidden_size = false;
    std::vector<std::int32_t> target_layers;
    bool has_d2t = false;
    std::uint32_t d2t_vocab_size = 0;
    bool d2t_valid_type_shape = true;
    bool has_own_tok_embd = false;
    std::uint32_t own_tok_embd_dim0 = 0;
    std::uint32_t own_tok_embd_rows = 0;
    bool has_own_output = false;
    std::uint32_t own_output_dim0 = 0;
    std::uint32_t own_output_rows = 0;
    bool fc_checked = false;
    bool has_fc = false;
    std::uint32_t fc_dim0 = 0;
    std::uint32_t fc_dim1 = 0;
    // Attention / KV / RoPE geometry (populated for EAGLE-3 and general external draft models).
    std::uint32_t n_head = 0;
    std::uint32_t n_head_kv = 0;
    std::uint32_t head_dim_k = 0;
    std::uint32_t head_dim_v = 0;
    std::uint32_t n_rot = 0; // 0 = default to head_dim_k
};

struct Eagle3TargetMeta {
    std::string arch;
    std::uint32_t n_layer = 0; // Logical layer count (llama_model_n_layer: excludes NextN, expands loop visits)
    std::uint32_t n_embd = 0;
    std::uint32_t n_embd_out = 0; // 0 = same as n_embd
    std::uint32_t n_vocab = 0;
    std::uint32_t n_deepstack_layers = 0;
    std::uint32_t n_layer_decision = 0;
    bool has_pooling = false;
    bool arch_supports_layer_inp = false;
    bool arch_supports_final_nextn = false;
    bool target_has_tok_embd = true;
    bool target_has_output = true;
    bool target_output_vocab_matches = true;
};

struct Eagle3CompatDecision {
    bool compatible = false;
    std::string reason;
    std::uint32_t distinct_target_layers = 0;
};

Eagle3CompatDecision validate_eagle3_draft_compat(const Eagle3DraftMeta & draft,
                                                  const Eagle3TargetMeta & target);

struct ExternalDraftVramEstimateInput {
    std::uint64_t file_bytes = 0;
    std::int32_t  n_gpu_layers = -1; // 0 = CPU-only; >=1 places output on GPU + (n_gpu_layers-1) repeating blocks; <0 = all
    std::uint32_t draft_n_layer = 0; // 0 = unknown (conservative fallback 28)
    std::uint64_t draft_n_ctx = 4096;
    std::uint32_t draft_n_head_kv = 0;
    std::uint32_t draft_head_dim_k = 0;
    std::uint32_t draft_head_dim_v = 0;
    double        k_bytes_per_elem = 2.0;
    double        v_bytes_per_elem = 2.0;
    bool          is_eagle3 = false;
    bool          has_own_output = false;
    bool          has_d2t = false;
    std::uint32_t d2t_vocab_size = 0;
    std::uint32_t eagle3_distinct_target_layers = 0;
    std::uint32_t draft_n_vocab = 0;  // EAGLE-3 uncropped lm_head logits reserve during sched_reserve
    std::uint32_t draft_n_ubatch = 0; // 0 = inherit target_n_ubatch
    std::uint32_t target_n_embd = 0;
    std::uint32_t target_n_ubatch = 512;
};

struct ExternalDraftVramEstimate {
    std::uint32_t total_layers = 0;
    std::uint32_t offloaded_layers = 0; // Offloaded repeating blocks (matches llama-model.cpp:2268)
    bool          output_on_gpu = false;
    std::uint64_t weight_bytes = 0;
    std::uint64_t kv_bytes = 0;
    std::uint64_t compute_slack_bytes = 0;
    std::uint64_t target_extract_bytes = 0;
    std::uint64_t target_shared_output_bytes = 0; // Target-GPU shared lm_head logits when draft is CPU/other-GPU
    std::uint64_t draft_device_bytes = 0;         // weight + kv + compute_slack on draft GPU
    std::uint64_t target_other_device_bytes = 0;  // target_extract_bytes + target_shared_output_bytes on target GPU 0
    std::uint64_t total_same_device_bytes = 0;    // total VRAM on GPU 0 when draft & target share GPU 0 (or draft is CPU)
};

ExternalDraftVramEstimate estimate_external_draft_vram(
    const ExternalDraftVramEstimateInput & input) noexcept;

// v0.6.16: Concurrency-adaptive speculative gating for sparse MoE multi-slot serving (0 ggml/ diff).
// At active_gen_slots >= 3 on sparse MoE (n_expert >= 32), verifying S*(1+D) tokens fans out unique
// activated experts across 3x+ the weight budget and regresses aggregate throughput (-30% on gfx1151
// Qwen4-35B 4-slot). Gating dynamically enables full speculative speed at S=1 (tail straggler) while
// preserving peak aggregate throughput at S >= 3.
enum class SpecConcurrencyGateMode : std::uint8_t {
    off         = 0,
    auto_select = 1,
    on          = 2,
};

inline const char * spec_concurrency_gate_mode_name(SpecConcurrencyGateMode m) noexcept {
    switch (m) {
        case SpecConcurrencyGateMode::off:         return "off";
        case SpecConcurrencyGateMode::auto_select: return "auto";
        case SpecConcurrencyGateMode::on:          return "on";
    }
    return "auto";
}

SpecConcurrencyGateMode parse_spec_concurrency_gate_mode(
    const char * s,
    SpecConcurrencyGateMode fallback = SpecConcurrencyGateMode::auto_select) noexcept;

struct SpecConcurrencyGateInput {
    SpecConcurrencyGateMode mode = SpecConcurrencyGateMode::auto_select;
    std::uint32_t active_gen_slots = 1;
    std::uint32_t n_expert = 0;
    std::uint32_t n_expert_used = 0;
    bool          has_model_draft = false;
    bool          has_ngram = false;
    std::int32_t  user_n_max = 0;
    std::int32_t  user_n_max_ngram = -1; // -1 = inherit, 0 = disabled, >0 = explicit cap
    std::int32_t  user_n_max_model = -1; // -1 = inherit, 0 = disabled, >0 = explicit cap
};

struct SpecConcurrencyGateDecision {
    bool         gated = false;
    bool         skipped = false; // true when drafting is fully bypassed for this slot/step
    std::int32_t n_max = 0;
    std::int32_t n_max_ngram = -1;
    std::int32_t n_max_model = -1;
};

SpecConcurrencyGateDecision evaluate_spec_concurrency_gate(
    const SpecConcurrencyGateInput & in) noexcept;

// v0.6.16: Mixed-batch decode-priority prefill cap (0 ggml/ diff).
// When active decode slots are already in `batch` and n_batch > n_ubatch, capping mixed-batch
// prefill to one ubatch (auto) prevents a single long prompt from stalling active decoders for
// multiple ubatches (e.g. 2048/512 = 4x latency spike), while pure prefill keeps full n_batch.
std::int32_t compute_mixed_batch_prefill_limit(
    const char * mode_str,
    std::int32_t n_batch,
    std::int32_t n_ubatch,
    std::int32_t current_batch_size,
    bool         has_active_decode) noexcept;

// Tighten-only mixed-batch prefill cap: for explicit numeric caps, never exceeds the auto
// ubatch-bounded total limit (min(auto_total_limit, current_batch_size + explicit_cap)).
// Preserves legacy compute_mixed_batch_prefill_limit() semantics for existing callers.
std::int32_t compute_mixed_batch_prefill_limit_tighten_only(
    const char * mode_str,
    std::int32_t n_batch,
    std::int32_t n_ubatch,
    std::int32_t current_batch_size,
    bool         has_active_decode) noexcept;

// Separated concurrent slot counts for sparse-MoE speculative gating vs catch-up deferral.
// Distinguishes generating slots that batch together (active_same_batch_gen_slots) from all
// generating slots across independent batch partitions (catchup_all_gen_slots).
struct SpecConcurrencySlotCounts {
    std::uint32_t active_same_batch_gen_slots = 0u;
    std::uint32_t catchup_all_gen_slots       = 0u;
    std::uint32_t cancelled_or_idle_slots     = 0u;
};

struct SpecCatchupDeferDecision {
    bool          defer_catchup               = false;
    std::uint32_t active_same_batch_gen_slots = 0u;
    std::uint32_t catchup_all_gen_slots       = 0u;
};

SpecCatchupDeferDecision evaluate_spec_catchup_defer(
    SpecConcurrencyGateMode         mode,
    const SpecConcurrencySlotCounts & counts,
    std::uint32_t                   n_expert,
    bool                            slot_is_generating) noexcept;

// Multi-slot recurrent/conv speculative rollback boundary coordination (shared across ngram,
// built-in MTP, and external draft paths).
enum class RecurrentRollbackAction : std::uint8_t {
    Allow         = 0,
    ShrinkDepth   = 1,
    RequireReplay = 2,
    DisableSpec   = 3,
};

inline const char * recurrent_rollback_action_name(RecurrentRollbackAction a) noexcept {
    switch (a) {
        case RecurrentRollbackAction::Allow:         return "allow";
        case RecurrentRollbackAction::ShrinkDepth:   return "shrink_depth";
        case RecurrentRollbackAction::RequireReplay: return "require_replay";
        case RecurrentRollbackAction::DisableSpec:   return "disable_spec";
    }
    return "disable_spec";
}

struct RecurrentRollbackDecision {
    RecurrentRollbackAction action            = RecurrentRollbackAction::Allow;
    std::uint32_t           allowed_max_draft = 0u;
    bool                    uses_replay       = false;
    bool                    uses_checkpoint   = false;
    std::string             reason;
};

RecurrentRollbackDecision evaluate_recurrent_spec_rollback_boundary(
    const ModelTraits::RecurrentRollbackCaps & caps,
    std::uint32_t                              requested_max_draft,
    bool                                       requires_cross_ubatch_rollback = false,
    bool                                       has_multiple_slots             = false);

struct RecurrentSlotRollbackResult {
    bool          ok               = true;
    bool          used_replay      = false;
    bool          used_checkpoint  = false;
    std::int32_t  committed_pos    = -1;
    std::uint64_t state_hash       = 0u;
    std::string   error;
};

// Thread-safe per-slot recurrent rollback state tracker verifying partial accept, full reject,
// cross-microbatch boundaries, cancellation cleanup, slot reuse isolation, and neighbor slot isolation.
class RecurrentSlotRollbackTracker {
public:
    RecurrentSlotRollbackTracker() = default;

    void configure(const ModelTraits::RecurrentRollbackCaps & caps) noexcept;
    void begin_slot(std::int32_t slot_id, std::uint64_t initial_state_hash, std::int32_t base_pos = 0);
    bool save_checkpoint(std::int32_t slot_id);
    RecurrentSlotRollbackResult record_verify_ubatch(
        std::int32_t                       slot_id,
        std::uint32_t                      n_drafted,
        const std::vector<std::uint64_t> & step_state_hashes,
        bool                               crosses_ubatch = false);
    RecurrentSlotRollbackResult resolve_verify(
        std::int32_t  slot_id,
        std::uint32_t n_accepted);
    bool cancel_slot(std::int32_t slot_id) noexcept;

    bool slot_state_hash(std::int32_t slot_id, std::uint64_t * out_hash) const noexcept;
    bool slot_committed_pos(std::int32_t slot_id, std::int32_t * out_pos) const noexcept;
    bool slot_has_pending_tail(std::int32_t slot_id) const noexcept;
    std::size_t active_slot_count() const noexcept;

private:
    struct SlotRollbackState {
        std::int32_t               committed_pos = 0;
        std::uint64_t              committed_state_hash = 0u;
        bool                       has_checkpoint = false;
        std::int32_t               checkpoint_pos = 0;
        std::uint64_t              checkpoint_state_hash = 0u;
        bool                       pending_verify = false;
        bool                       pending_crosses_ubatch = false;
        std::uint32_t              pending_n_drafted = 0u;
        std::int32_t               pre_draft_pos = 0;
        std::uint64_t              pre_draft_state_hash = 0u;
        std::vector<std::uint64_t> tail_state_hashes;
    };

    ModelTraits::RecurrentRollbackCaps           caps_{};
    std::unordered_map<std::int32_t, SlotRollbackState> slots_;
    mutable std::mutex                           mu_;
};

} // namespace ppr
