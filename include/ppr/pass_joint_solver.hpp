#pragma once

#include "ppr/device_slot_pool.hpp"
#include "ppr/execution_facts.hpp"
#include "ppr/kv_budget_broker.hpp"
#include "ppr/pass_planner.hpp"
#include "ppr/runtime_config.hpp"
#include "ppr/slot_microbatch_sched.hpp"
#include "ppr/spec_adaptive_draft.hpp"
#include "ppr/toml_config.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

// Protect enumerators named None if a translation unit previously included X11/X.h (#define None 0L).
#ifdef None
#pragma push_macro("None")
#undef None
#define PPR_PASS_JOINT_SOLVER_RESTORE_NONE_MACRO 1
#endif

namespace ppr {

// ============================================================================
// Cold-CPU expert quantization support table & ggml-cpu parity verifier
// ============================================================================

bool cold_cpu_expert_types_supported(std::uint64_t expert_quant_mask) noexcept;
bool is_cold_cpu_expert_type_supported(ggml_type type) noexcept;

struct ColdCpuQuantParityReport {
    bool                     all_matched   = true;
    std::size_t              types_checked = 0;
    std::vector<std::string> mismatches;
};

// Verifies the static Cold-CPU quant table against a live runtime ggml-cpu predicate
// (e.g. ppr::cpu_supports_expert_type backed by ggml_get_type_traits_cpu()) across all
// ggml_type ordinals [0, GGML_TYPE_COUNT).
ColdCpuQuantParityReport verify_cold_cpu_quant_table(
    bool (*runtime_cpu_predicate)(ggml_type) noexcept);

// ============================================================================
// Atomic cap.joint_solver wrapper
// ============================================================================

struct SpecFallbackStep {
    std::string     step_code; // "C1".."C6"
    std::string     spec_kind;
    DraftSourceKind source_kind       = DraftSourceKind::None;
    std::uint64_t   draft_vram_bytes  = 0;
    std::int32_t    target_device_idx = -1;
    bool            eligible          = false;
    std::string     reason;
};

struct ActiveDraftSpec {
    DraftSourceKind source_kind              = DraftSourceKind::None;
    std::string     spec_kind;
    std::string     model_path;
    std::uint64_t   draft_vram_bytes         = 0;
    std::uint64_t   draft_compute_slack_bytes = 0;
    std::int32_t    target_device_idx        = -1;
    bool            shares_target_lm_head    = false;
    std::uint64_t   shared_lm_head_bytes     = 0;
};

struct PerDeviceResidencyFacts {
    std::int32_t device_idx       = 0;
    bool         is_uma           = false;
    bool         has_paged_layers = false;
    std::size_t  vram_slots       = 0;
    std::size_t  owned_experts    = 0;
};

struct JointCapacityInput {
    ExecutionFacts  facts;
    RequestedConfig request;

    // Optional pre-populated legacy planner inputs for exact single-sample reuse.
    // When omitted, synthesized deterministically from facts + request.
    std::optional<KvAutoPlanInput>       kv_auto_input;
    std::vector<VramDeviceSamplePoint1>  pre_kv_devices;
    std::vector<VramDeviceSamplePoint2>  post_kv_devices;
    std::optional<HostBudgetPlanInput>   host_budget_input;
    std::optional<ResolvedRuntimeConfig> resolved_rt_hint;

    // Explicit per-attempt draft candidate specification (distinguishes zero-cost ngram/None from unset).
    std::optional<ActiveDraftSpec> active_draft;

    // Optional per-device residency counts for Cold-CPU per-device evaluation parity.
    std::vector<PerDeviceResidencyFacts> per_device_residency;

    // Optional pre-resolved single-source physical pool budgets (mem_pool_id, D, committed, remaining, sample_epoch).
    std::vector<PoolBudgetResult> precomputed_pool_budgets;

    bool          has_speculative_override = false;
    bool          speculative_override     = false;
    std::uint64_t draft_vram_reserve_bytes = 0;
    std::int32_t  draft_device_idx         = -1;
    bool          is_row_split             = false;
    bool          allow_hetero_per_gpu_cold = true;
    std::uint64_t streaming_host_backing_bytes = 0;
    // Required primary-pool staging carve-out for Streaming QSA (plus optional Async H2D when healthy)
    // so flexible paged expert VRAM slots never cannibalize active staging headroom.
    std::uint64_t primary_pool_staging_carveout_bytes = 0;

    // Serving / scheduling evaluation parameters (reusing the same frozen sample).
    bool          is_paged_moe       = false;
    bool          is_all_resident    = false;
    std::size_t   n_slots            = 1;
    std::uint32_t active_gen_slots   = 1;
    bool          has_active_decode  = false;
    std::int32_t  current_batch_size = 0;
    std::int32_t  n_batch            = 0;
    std::int32_t  n_ubatch           = 0;
};

struct JointCapacityPlan {
    bool        feasible = true;
    std::string error;
    std::string reason;

    PolicyEnvClass          derived_env_class = PolicyEnvClass::CpuFallback;
    EnvClassificationResult env_classification{};
    WeightResidencyTier     weight_tier = WeightResidencyTier::CsAll;
    KvResidencyTier         kv_tier     = KvResidencyTier::CsAll;

    // Wrapped legacy capacity sub-plan outputs (exact single-source math).
    KvAutoPlanResult               kv_auto_plan{};
    MultiGpuPreKvPlan              pre_kv_multi_gpu_plan{};
    std::vector<VramSettledBudget> post_kv_settled;
    HostBudgetPlan                 host_budget_plan{};

    // Unified per-device and per-layer capacity outputs.
    std::vector<PerDevicePlanSlice> per_device_slices;
    std::vector<std::uint8_t>       per_layer_kv_tier;
    std::vector<KvB3ColdDtype>      per_layer_cold_dtype;

    // Warm cache resolved parameters.
    std::uint32_t warm_pages         = 0;
    bool          warm_lag1          = false;
    KvB3WarmDtype warm_dtype         = KvB3WarmDtype::f16;
    std::uint64_t est_warm_gpu_bytes = 0;

    // Host budget waterfall summary.
    std::uint64_t host_budget_reserved_bytes    = 0;
    std::uint64_t kv_cold_pool_bytes            = 0;
    std::uint64_t expert_hs_budget_bytes        = 0;
    std::uint64_t ple_host_reserved_bytes       = 0;
    std::uint64_t ple_host_table_reserved_bytes = 0;
    bool          ple_preempted_hs              = false;
    bool          ple_lazy_mmap_bounded         = false;

    // Elastic KV tail-borrowing eligibility.
    bool        elastic_kv_eligible = false;
    std::string elastic_kv_reason;

    // Microbatch & serving scheduling controls.
    std::uint32_t               effective_max_ubatch        = 0;
    std::int32_t                mixed_batch_prefill_limit   = 0;
    bool                        slot_sched_enabled          = false;
    std::uint32_t               slot_sched_max_decode_batch = 16;
    SpecConcurrencyGateDecision spec_concurrency_gate{};

    // Deterministic C1..C6 speculative fallback chain.
    std::vector<SpecFallbackStep> spec_fallback_chain;
    std::string                   selected_spec_kind;
    DraftSourceKind               selected_draft_source = DraftSourceKind::None;

    // Cold-CPU decision aligned with llama_hetero capacity rules.
    bool        cold_cpu_active = false;
    std::string cold_cpu_reason;

    // Single-source MoE resident/paged floor & regime audit summary.
    bool          moe_resident_plan_evaluated   = false;
    std::string   planned_memory_regime;
    std::uint32_t planned_paged_floor_pct       = 0;
    bool          planned_paged_floor_explicit  = false;
    std::uint32_t planned_resident_layers       = 0;
    std::uint32_t planned_paged_layers          = 0;
    double        planned_paged_residency_ratio = 1.0;
};

// Maps KvAutoTier to compact numeric tier code used in PerDevicePlanSlice & per_layer_kv_tier.
std::uint8_t kv_auto_tier_to_plan_code(KvAutoTier tier) noexcept;

// Semantic KV tier predicates (distinguish exact B1 hybrid code 5 from lossy cold KV codes 2..4).
constexpr bool is_exact_kv_tier_code(std::uint8_t code) noexcept {
    return code == 0u || code == 5u;
}
constexpr bool is_sparse_kv_tier_code(std::uint8_t code) noexcept {
    return code == 1u;
}
constexpr bool is_lossy_cold_kv_tier_code(std::uint8_t code) noexcept {
    return code == 2u || code == 3u || code == 4u;
}
constexpr bool is_host_cold_kv_tier_code(std::uint8_t code) noexcept {
    return code == 3u || code == 4u;
}
constexpr bool is_fail_closed_kv_tier_code(std::uint8_t code) noexcept {
    return code >= 6u;
}

// Shared Cold-CPU per-device activation evaluator reused by planner, shadow comparator, and runtime.
struct ColdCpuDecision {
    bool              any_active = false;
    std::vector<bool> per_device_active;
    std::string       reason;
};
ColdCpuDecision evaluate_cold_cpu_per_device(
    HeteroColdCpuMode mode,
    EnvClass env_class,
    bool has_usable_hs,
    bool model_traits_ok,
    bool quant_types_ok,
    std::size_t n_slots,
    double fallback_global_coverage,
    bool is_uma_or_cpu,
    bool is_paged_moe,
    const std::vector<PerDeviceResidencyFacts> & per_device);

// Matches llama.cpp LLAMA_LAZY_MODE_AUTO threshold (4 GiB in llama-model-loader.cpp):
// Tensors <= 4 GiB are loaded into physical RAM in full; tensors > 4 GiB are lazily
// demand-paged via mmap (CPU_Mapped) and only fault active token rows into RAM.
inline constexpr std::uint64_t kLazyPleDemandPageThresholdBytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;

struct PleEffectiveHostTableBudget {
    std::uint64_t effective_bytes     = 0;
    bool          working_set_bounded = false;
};

PleEffectiveHostTableBudget compute_effective_ple_host_table_bytes(
    std::uint64_t ple_static_table_bytes,
    bool          has_lazy_ple_table,
    std::uint32_t n_vocab,
    std::uint32_t n_ctx_total,
    std::uint64_t host_usable_bytes) noexcept;

// Architecture table for built-in NextN MTP graph support (shared by pre-load probes and engine).
bool arch_supports_mtp_graph_for_tag(std::string_view arch_name, std::uint32_t n_layer_nextn) noexcept;

// Independent upper-bound VRAM estimate for built-in NextN MTP drafting (weights + draft KV +
// draft indexer cache + compute/shared-head workspace slack; never 0 when NextN MTP is present).
struct BuiltinMtpVramEstimate {
    std::uint64_t weight_bytes        = 0;
    std::uint64_t kv_bytes            = 0;
    std::uint64_t indexer_bytes       = 0;
    std::uint64_t resident_bytes      = 0; // weight_bytes + kv_bytes + indexer_bytes (excludes compute_slack_bytes)
    std::uint64_t compute_slack_bytes = 0;
    std::uint64_t total_bytes         = 0; // resident_bytes + compute_slack_bytes
};

BuiltinMtpVramEstimate estimate_builtin_mtp_vram(
    const ExecutionFacts & facts,
    const DraftCandidateInfo * mtp_cand = nullptr) noexcept;

// Strict read-only multi-shard GGUF metadata probe (no_alloc = true, zero weight allocation).
struct PreLoadModelProbeResult {
    bool                     ok = false;
    std::string              error;
    EngineModelFactsInput    engine_facts{};
    std::vector<std::string> shard_paths;
    std::uint32_t            split_count = 1;
    std::uint32_t            n_ctx_train = 0;
    std::uint32_t            n_vocab     = 0;
    bool                     has_nextn_tensors = false;
    RecurrentStateParams     base_recurrent_params{};
};

PreLoadModelProbeResult probe_gguf_model_preload_strict(const std::string & model_path);

// Shared read-only Pre-Load ExecutionFacts constructor used by server, CLI, dry-run, ppr-inspect,
// and ppr-typec-probe (invoked BEFORE any device pool or tensor allocation).
struct SharedPreLoadProbeInput {
    std::string              model_path;
    EntrypointKind           entrypoint = EntrypointKind::LlamaServer;
    std::vector<DeviceFacts> devices;
    std::int32_t             primary_device_idx = -1;
    bool                     multi_gpu_layer_split = true;
    bool                     ppr_experts_enabled = false;
    std::int32_t             n_gpu_layers = -1; // 0 => CPU-only active execution
    std::uint32_t            n_parallel = 1;
    std::uint32_t            n_ctx_requested = 0; // 0 => derive from GGUF context_length
    std::uint32_t            n_batch = 512;
    std::uint32_t            n_ubatch = 512;
    bool                     kv_unified_requested = false;
    bool                     kv_offload_gpu = true;
    bool                     swa_full = false;
    bool                     cont_batching = false;
    bool                     cache_prompt = true;
    std::int32_t             cache_ram_mib = 8192;
    bool                     has_multimodal = false;
    std::uint32_t            n_rs_seq = 0;
    bool                     rs_replay = false;
    bool                     prefer_prefill = false;
    std::uint32_t            requested_spec_draft_max = 0;
    ggml_type                type_k = GGML_TYPE_F16;
    ggml_type                type_v = GGML_TYPE_F16;
    std::optional<ggml_type> draft_type_k;
    std::optional<ggml_type> draft_type_v;
    std::optional<bool>      guard_active_override;
    std::string              kv_disk_dir;
    std::vector<DraftCandidateInfo> draft_candidates;
};

bool build_shared_preload_execution_facts(const SharedPreLoadProbeInput & input,
                                          ExecutionFacts & out_facts,
                                          std::vector<std::string> & out_shard_paths,
                                          std::string & out_error);

// Synthesizes KvAutoPlanInput and HostBudgetPlanInput deterministically from ExecutionFacts + Request.
KvAutoPlanInput build_joint_kv_auto_input(const JointCapacityInput & input,
                                          EnvClass env_class,
                                          const ResolvedRuntimeConfig * rt_hint = nullptr);

struct MoeResidentPagedSummary {
    bool          evaluated                     = false;
    std::string   planned_memory_regime;
    std::uint32_t planned_paged_floor_pct       = 0;
    bool          planned_paged_floor_explicit  = false;
    std::uint32_t planned_resident_layers       = 0;
    std::uint32_t planned_paged_layers          = 0;
    double        planned_paged_residency_ratio = 1.0;
};

// Evaluates per-device MoE memory regime, effective paged floor, and resident/paged layer split
// via the single-source compute_effective_paged_floor_bps / select_hetero_resident_layers planner.
// Device processing order is canonicalized by (stable_device_id, device_idx) for permutation invariance.
MoeResidentPagedSummary plan_moe_resident_paged_for_slices(
    const ExecutionFacts & facts,
    const RequestedConfig & request,
    std::vector<PerDevicePlanSlice> & slices,
    const std::vector<std::uint64_t> & slice_exp_budgets,
    std::uint64_t host_hs_usable_bytes,
    std::uint32_t effective_ubatch,
    const ResolvedRuntimeConfig * rt_hint = nullptr);
HostBudgetPlanInput build_joint_host_budget_input(const JointCapacityInput & input,
                                                  const EnvClassificationResult & env_res,
                                                  const KvAutoPlanResult & kv_res,
                                                  const ResolvedRuntimeConfig * rt_hint = nullptr);

// Executes the atomic cap.joint_solver capacity pass unifying VramPlacementPlanner,
// plan_host_budgets, llama_hetero capacity rules, microbatch scheduling, and C1..C6 spec fallback.
JointCapacityPlan solve_joint_capacity_plan(const JointCapacityInput & input);

// Projects joint-solved per-device, per-layer, warm-cache, host-budget, elastic-KV, and
// speculative-chain decisions onto a CandidatePlan.
void apply_joint_capacity_to_candidate(const JointCapacityPlan & joint,
                                       CandidatePlan & candidate);

// ============================================================================
// Cliff-aware KV-yield, speculative residency pruning, and async/cold preference
// ============================================================================

struct KvYieldEvaluationInput {
    ExecutionFacts                facts;
    RequestedConfig               request;
    std::vector<PoolBudgetResult> precomputed_pool_budgets;
    std::uint64_t                 baseline_gpu_kv_bytes            = 0;
    std::uint64_t                 reduced_gpu_kv_bytes             = 0;
    std::uint64_t                 baseline_host_backing_bytes      = 0;
    std::uint64_t                 reduced_host_backing_bytes       = 0;
    std::uint64_t                 reduced_staging_bytes            = 0;
    std::uint64_t                 draft_vram_bytes                 = 0;
    std::uint64_t                 draft_compute_slack_bytes        = 0;
    std::int32_t                  draft_device_idx                 = -1;
    std::uint32_t                 effective_ubatch                 = 0;
    bool                          is_streaming_qsa                 = false;
    bool                          reduces_total_physical_footprint = false;
};

struct KvYieldEvaluationResult {
    bool          allow_auto                   = false;
    bool          rejected_host_hs_regression  = false;
    bool          triggered_capacity_required  = false;
    bool          triggered_disk_escape        = false;
    bool          triggered_residency_cliff    = false;
    bool          triggered_ubatch_lift        = false;
    std::uint64_t delta_vram_kv_bytes          = 0;
    std::uint64_t baseline_expert_budget_bytes = 0;
    std::uint64_t reduced_expert_budget_bytes  = 0;
    MemoryRegime  baseline_regime              = MemoryRegime::Q1FullRes;
    MemoryRegime  reduced_regime               = MemoryRegime::Q1FullRes;
    std::uint32_t baseline_paged_floor_pct     = 0;
    std::uint32_t reduced_paged_floor_pct      = 0;
    double        baseline_paged_residency     = 1.0;
    double        reduced_paged_residency      = 1.0;
    std::uint32_t baseline_safe_ubatch         = 0; // 0 = unrestricted
    std::uint32_t reduced_safe_ubatch          = 0; // 0 = unrestricted
    std::string   reason;
};

// Evaluates whether yielding GPU KV capacity (e.g., streaming QSA, reduced KV precision, or
// tiered KV) crosses a real expert residency, disk-bound escape, capacity, or microbatch cliff
// without pushing host HS experts into disk-bound thrashing.
KvYieldEvaluationResult evaluate_kv_yield_to_experts(const KvYieldEvaluationInput & input);

struct StreamingCsCandidateOption {
    std::uint32_t cs_tokens    = 0;
    double        cs_ratio     = 0.0;
    std::string   granularity  = "low";
    std::string   yield_reason;
};

struct StreamingCsSelectionInput {
    ExecutionFacts                facts;
    RequestedConfig               request;
    std::vector<PoolBudgetResult> precomputed_pool_budgets;
    std::uint32_t                 eff_kv_size               = 0;
    std::string                   requested_granularity     = "low";
    std::uint32_t                 effective_ubatch          = 0;
    std::uint64_t                 draft_vram_bytes          = 0;
    std::uint64_t                 draft_compute_slack_bytes = 0;
    std::int32_t                  draft_device_idx          = -1;
    bool                          has_explicit_cs_lock      = false;
    std::uint32_t                 locked_cs_tokens          = 0;
    double                        locked_cs_ratio           = 0.0;
    bool                          allow_step_down           = true;
};

struct StreamingCsSelectionResult {
    bool                                    activate_streaming          = false;
    bool                                    fits_in_cs_bypass           = false;
    bool                                    rejected_host_hs_regression = false;
    std::uint32_t                           selected_cs_tokens          = 0;
    double                                  selected_cs_ratio           = 0.0;
    std::string                             selected_granularity        = "low";
    std::vector<StreamingCsCandidateOption> candidate_layouts;
    KvYieldEvaluationResult                 winning_yield{};
    std::string                             reason;
};

// Selects the largest legal streaming CS ratio (from discrete {0.50, 0.35, 0.25} when unlocked)
// that satisfies a positive KV-to-expert cliff while honoring multi-slot eviction lower bounds.
StreamingCsSelectionResult select_optimal_streaming_cs_ratio(const StreamingCsSelectionInput & input);

struct SpecDraftCliffInput {
    ExecutionFacts                facts;
    RequestedConfig               request;
    std::vector<PoolBudgetResult> precomputed_pool_budgets;
    std::uint64_t                 active_gpu_kv_bytes       = 0;
    std::uint64_t                 active_host_backing_bytes = 0;
    std::uint64_t                 active_staging_bytes      = 0;
    std::uint64_t                 draft_vram_bytes          = 0;
    std::uint64_t                 draft_compute_slack_bytes = 0;
    std::int32_t                  draft_device_idx          = -1;
    std::uint32_t                 effective_ubatch          = 0;
};

struct SpecDraftCliffResult {
    bool          demote                      = false;
    bool          capacity_infeasible         = false;
    bool          triggered_paged_floor       = false;
    bool          triggered_disk_bound        = false;
    bool          triggered_uma_low_res       = false;
    bool          triggered_ubatch_collapse   = false;
    MemoryRegime  baseline_regime             = MemoryRegime::Q1FullRes;
    MemoryRegime  after_regime                = MemoryRegime::Q1FullRes;
    std::uint32_t baseline_paged_floor_pct    = 0;
    double        baseline_paged_residency    = 1.0;
    double        after_paged_residency       = 1.0;
    std::uint32_t baseline_safe_ubatch        = 0;
    std::uint32_t after_safe_ubatch           = 0;
    std::uint64_t net_incremental_draft_bytes = 0;
    std::uint64_t target_pool_cap_d_bytes     = 0;
    std::string   reason_code; // empty or "spec_draft_demoted_expert_residency_cliff"
    std::string   detail;
};

// Evaluates whether adding a heavy speculative draft model pushes the trunk MoE expert pool
// across a residency, disk-bound, low-memory UMA, or microbatch cliff relative to zero-VRAM drafting.
SpecDraftCliffResult evaluate_spec_draft_residency_cliff(const SpecDraftCliffInput & input);

struct MoeAsyncColdPreferenceInput {
    MemoryRegime                 regime                  = MemoryRegime::Q1FullRes;
    AsyncTransferCapabilitySplit async_capability_split{};
    bool                         is_paged_moe            = false;
    bool                         host_hs_usable          = false;
    bool                         strict_exact            = false;
    bool                         is_manual_mode          = false;
    bool                         cold_traits_ok          = true;
    bool                         cold_types_ok           = true;
    double                       vram_coverage_ratio     = 1.0;
    std::uint32_t                n_parallel              = 1;
    std::uint64_t                avg_expert_bytes        = 0;
    std::string                  req_cold_cpu_mode       = "off";
    bool                         cold_cpu_explicit       = false;
    bool                         cold_cpu_disabled       = false;
    std::string                  req_async_overlap_mode  = "auto";
    bool                         async_overlap_explicit  = false;
    std::string                  req_async_h2d_mode      = "auto";
    bool                         async_h2d_explicit      = false;
    bool                         async_pipeline_disabled = false;
    std::string                  req_dual_branch_mode    = "auto";
    bool                         dual_branch_explicit    = false;
};

struct MoeAsyncColdPreferenceResult {
    std::string preferred_cold_cpu_mode      = "off";
    std::string preferred_async_h2d_mode     = "off";
    std::string preferred_dual_branch_mode   = "off";
    bool        cold_cpu_auto_eligible       = false;
    bool        async_h2d_auto_eligible      = false;
    bool        dual_branch_auto_eligible    = false;
    bool        is_small_expert_upload_bound = false;
    std::string reason;
};

// Evaluates regime- and capability-aware unlocked preferences for Cold-CPU, async H2D,
// and dual-branch miss execution while preserving explicit user locks and safety guards.
MoeAsyncColdPreferenceResult evaluate_moe_async_and_cold_preference(
    const MoeAsyncColdPreferenceInput & input) noexcept;

// ============================================================================
// Same-sample shadow planning comparator (legacy vs pass pipeline)
// ============================================================================

enum class ShadowDiffCategory : std::uint8_t {
    None = 0,
    PinnedSyncConflictPolicy,
    TypeAExplicitColdCpuPolicy,
    TomlStrictExactSpecConflict,
    ConfigDirTomlScanExtension,
    MatchTopologyWeakIgpuExtension,
    MatchEnvCpuAliasExtension,
    ConfigDirConditionalMatchSkip,
    InstanceScopedEnvMigration,
    BaselineExtCapsAlignment,
    PresetNoneCancellation,
    ConfigDirSymlinkFailClosed,
    Unwhitelisted,
};

const char * shadow_diff_category_name(ShadowDiffCategory category) noexcept;

struct ShadowDiffEntry {
    std::string        field;
    std::string        legacy_value;
    std::string        pass_value;
    ShadowDiffCategory category = ShadowDiffCategory::Unwhitelisted;
    std::string        note;
};

// Single frozen memory/topology/model sample reused verbatim by BOTH legacy and Pass paths.
struct ShadowComparisonSample {
    std::string          sample_id;
    RuntimeConfigLayers  legacy_layers;
    AutoPresetContext    legacy_auto_ctx{};
    EnvClassificationInput legacy_env_input{};
    std::map<std::string, std::string> env_vars;
    std::optional<ResolvedRuntimeConfig> pre_resolved_legacy; // Optional pre-resolved legacy config (TSan-safe)

    ExecutionFacts                 facts;
    std::optional<RequestedConfig> explicit_request;
    bool                           is_toml_syntax = false;

    std::optional<KvAutoPlanInput>      kv_auto_input;
    std::vector<VramDeviceSamplePoint1> pre_kv_devices;
    std::vector<VramDeviceSamplePoint2> post_kv_devices;
    std::optional<HostBudgetPlanInput>  host_budget_input;

    bool          is_paged_moe       = false;
    bool          is_all_resident    = false;
    std::size_t   n_slots            = 1;
    std::uint32_t active_gen_slots   = 1;
    bool          has_active_decode  = false;
    std::int32_t  current_batch_size = 0;
    std::int32_t  n_batch            = 512;
    std::int32_t  n_ubatch           = 512;
    bool          is_row_split       = false;
    bool          allow_hetero_per_gpu_cold = true;
    std::vector<PerDeviceResidencyFacts> per_device_residency;
};

struct ShadowComparisonReport {
    std::string sample_id;
    bool        pass_candidate_ok   = false;
    bool        joint_plan_feasible = false;
    std::size_t total_diffs         = 0;
    std::size_t whitelisted_diffs   = 0;
    std::size_t unwhitelisted_diffs = 0;

    std::vector<ShadowDiffEntry> diffs;

    // Legacy outputs from the frozen sample (independently computed, never copied from Pass).
    ResolvedRuntimeConfig          legacy_resolved{};
    EnvClassificationResult        legacy_env{};
    KvAutoPlanResult               legacy_kv_auto{};
    MultiGpuPreKvPlan              legacy_pre_kv{};
    std::vector<VramSettledBudget> legacy_post_kv;
    HostBudgetPlan                 legacy_host_budget{};
    SpecConcurrencyGateDecision    legacy_spec_gate{};
    std::int32_t                   legacy_mixed_prefill_limit = 0;
    bool                           legacy_slot_sched_enabled  = false;
    std::uint32_t                  legacy_effective_max_ubatch = 0;
    bool                           legacy_cold_cpu_active     = false;
    bool                           legacy_elastic_kv_eligible = false;
    std::vector<std::uint8_t>      legacy_per_layer_kv_tier;
    std::vector<KvB3ColdDtype>     legacy_per_layer_cold_dtype;
    std::vector<std::string>       legacy_spec_order;
    std::string                    legacy_infeasible_stage;
    std::string                    legacy_infeasible_reason;

    // New Pass pipeline outputs from the EXACT same frozen sample.
    CandidatePlan                   pass_candidate{};
    JointCapacityPlan               pass_joint_plan{};
    std::vector<ConflictDiagnostic> pass_diags;
};

// Re-evaluates all shadow parity assertions between already-computed legacy and pass fields
// inside a ShadowComparisonReport (used directly by run_same_sample_shadow_comparison and by
// negative mutation self-tests).
void evaluate_shadow_comparison_diffs(const ShadowComparisonSample & sample,
                                      ShadowComparisonReport & rep);

ShadowComparisonReport run_same_sample_shadow_comparison(
    const ShadowComparisonSample & sample);

} // namespace ppr

#ifdef PPR_PASS_JOINT_SOLVER_RESTORE_NONE_MACRO
#undef PPR_PASS_JOINT_SOLVER_RESTORE_NONE_MACRO
#pragma pop_macro("None")
#endif
