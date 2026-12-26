#pragma once

#include "ppr/desktop_budget.hpp"
#include "ppr/execution_facts.hpp"
#include "ppr/execution_ledger.hpp"
#include "ppr/instance_dispatch.hpp"
#include "ppr/pass_registry.hpp"
#include "ppr/rule_engine.hpp"
#include "ppr/toml_config.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

// Protect enumerators named None if a translation unit previously included X11/X.h (#define None 0L).
#ifdef None
#pragma push_macro("None")
#undef None
#define PPR_PASS_PLANNER_RESTORE_NONE_MACRO 1
#endif

namespace ppr {

enum class ValueSource : std::uint8_t {
    Default,
    AutoOptLayer,
    MetaPresetLayer,
    Env,
    RuleLoad,
    ConfigDir,
    ConfigFile,
    Cli,
    HotSwitchOperator,
};

enum class EntryMode : std::uint8_t {
    Auto   = 0,
    Manual = 1,
};

enum class PlanBaseIntent : std::uint8_t {
    NoBaseDefault      = 0,
    ExplicitAuto       = 1,
    LegacyNone         = 2,
    ExplicitMetaPreset = 3,
    ManualEntry        = 4,
    CustomEntryPass    = 5,
};

enum class FailureScope : std::uint8_t {
    None                   = 0,
    DraftIdentity          = 1,
    SingleCsLayout         = 2,
    KvPath                 = 3,
    SpecificCombo          = 4,
    DeviceOp               = 5,
    SharedPoolCapacity     = 6,
    UnrecoverableLoadError = 7,
};

struct FieldProvenance {
    std::string      qualified_key; // e.g. "pass.kv.tiered_m3.cold_dtype"
    ValueIntentState intent_state = ValueIntentState::Unset;
    ValueSource      source       = ValueSource::Default;
    std::string      source_file;
    std::uint32_t    line         = 0;
    std::string      resolved_literal;
    std::string      reason;
};

struct PassDirectiveProvenance {
    PassId        pass_id     = PassId::MetaAuto;
    bool          is_enable   = true;
    ValueSource   source      = ValueSource::Default;
    std::string   source_file;
    std::uint32_t line        = 0;
};

struct MatchFileSpec {
    std::string                      source_file;
    std::map<std::string, TomlValue> predicates;
};

// Complete per-load user request owned independently by each model load instance.
struct RequestedConfig {
    std::optional<bool>  auto_opt_explicit; // Independent hardware auto-defaults switch (unset/on/off)
    std::string          meta_preset_base;  // "" | "none" | "auto" | "exact" | "balanced" | "throughput"
    bool                 strict_tuning  = false;
    bool                 strict_exact   = false;
    bool                 hot_switch_api = false;
    std::vector<PassId>  explicit_enable_passes;
    std::vector<PassId>  explicit_disable_passes;
    // Upstream pass-through intent
    std::string          explicit_spec_type;
    std::vector<std::string> explicit_spec_types;
    bool                 has_explicit_draft_model = false;
    std::string          explicit_draft_model_path;
    std::string          explicit_cache_type_k;
    std::string          explicit_cache_type_v;
    std::vector<double>  explicit_tensor_split;
    std::optional<std::int32_t> explicit_ngl;
    std::optional<std::int32_t> explicit_main_gpu;
    std::optional<std::string>  explicit_flash_attn;
    // Per-field tri-state intent, provenance source, and explicit locks
    std::unordered_map<std::string, FieldProvenance> field_intents;

    // Additional provenance & compatibility metadata (default-initialized)
    EntryMode            entry_mode = EntryMode::Auto;
    bool                 entry_mode_explicit = false;
    ValueSource          entry_mode_source = ValueSource::Default;
    std::string          entry_mode_source_file;
    std::string          entry_pass; // "" (derived from entry_mode) | "entry.auto" | "entry.manual" | custom
    bool                 entry_pass_explicit = false;
    ValueSource          entry_pass_source = ValueSource::Default;
    std::string          entry_pass_source_file;
    PlanBaseIntent       plan_base_intent = PlanBaseIntent::NoBaseDefault;
    bool                 manual_suppressed_lower_soft_defaults = false;
    bool                 legacy_entrypoint_compat = false;
    ValueSource          auto_opt_source = ValueSource::Default;
    std::string          auto_opt_source_file;
    ValueSource          meta_preset_source = ValueSource::Default;
    std::string          meta_preset_source_file;
    bool                 strict_tuning_explicit  = false;
    bool                 strict_exact_explicit   = false;
    bool                 hot_switch_api_explicit = false;
    ValueSource          strict_tuning_source    = ValueSource::Default;
    ValueSource          strict_exact_source     = ValueSource::Default;
    ValueSource          hot_switch_api_source   = ValueSource::Default;
    std::string          base_reset_by;
    std::map<PassId, PassDirectiveProvenance> pass_directive_provenance;
    std::unordered_map<std::string, TomlValue> match_predicates;
    std::vector<MatchFileSpec> explicit_match_specs;
    std::vector<std::pair<std::string, std::string>> post_budget_env_assertions;
    std::vector<std::string> config_dir_skipped_files;
    // Declarative [[rule]] entries merged across config layers (load & runtime stages).
    std::vector<CompiledRule> rules;

    // Dual-permission policy locks, per-device desktop VRAM intents, and legacy provenance
    DesktopPolicyLockTable desktop_policy_locks;
    std::map<std::string, std::map<std::string, FieldProvenance>> desktop_vram_device_intents;
    std::map<std::string, std::uint64_t> desktop_vram_global_seqs;
    std::map<std::string, std::map<std::string, std::uint64_t>> desktop_vram_device_seqs;
    bool desktop_guard_off_via_legacy_entrypoint = false;
    bool desktop_guard_off_via_minus_pass = false;
    std::vector<std::string> policy_diagnostics;
};

struct ConflictDiagnostic {
    enum class Severity : std::uint8_t { HardConflict, AdvisoryWarn };
    Severity    severity = Severity::HardConflict;
    std::string code;        // Top-level stable code (e.g. "hard_conflict" / "reload_required")
    std::string rule_id;     // Specific rule ID (e.g. "conflict_kv_tiered_with_spec")
    std::string lhs;
    std::string rhs;
    std::string reason;
    std::string remediation;
};

struct PerDevicePlanSlice {
    std::int32_t  device_idx        = 0;
    std::uint32_t mem_pool_id       = 0;
    std::string   stable_device_id;
    std::uint64_t weight_cs_bytes   = 0;
    std::uint64_t kv_gpu_bytes      = 0;
    std::uint64_t fixed_non_full_state_bytes = 0;
    std::uint64_t draft_vram_bytes  = 0;
    std::uint8_t  kv_tier_code      = 0; // Supports mixed per-GPU tiers (e.g. GPU0=L2 q4_0 + GPU1=L3 q3_ppr)
    std::string   kv_cold_dtype;
    bool          kv_sparse_enabled = false;
    bool          kv_unified        = false;
    bool          flash_attn_active = false;
    std::string   planned_memory_regime;
    std::uint32_t planned_paged_floor_pct       = 0;
    std::uint32_t planned_resident_layers       = 0;
    std::uint32_t planned_paged_layers          = 0;
    double        planned_paged_residency_ratio = 1.0;
};

struct PassAuditRecord {
    PassId      pass = PassId::MetaAuto;
    bool        active = false;
    std::string reason;
};

enum class HotSwitchTriMode : std::uint8_t {
    Off  = 0,
    Auto = 1,
    On   = 2,
};

enum class MixedPrefillCapMode : std::uint8_t {
    Off      = 0,
    Auto     = 1,
    Explicit = 2,
};

// Hot-path O(1) POD snapshot delivered by value to eliminate dangling double-buffer references.
struct HotPathPlanSnapshot {
    std::uint64_t       policy_version                = 0;
    // Initial runtime-mutable G0 whitelist fields
    bool                spec_concurrency_gate_enabled = false;
    std::uint32_t       mixed_prefill_cap_tokens      = 0; // 0 = disabled
    // Exact tri-state modes for runtime application and plan reporting
    HotSwitchTriMode    spec_concurrency_gate_mode    = HotSwitchTriMode::Auto;
    MixedPrefillCapMode mixed_prefill_cap_mode        = MixedPrefillCapMode::Auto;
    // Reserved fields for subsequent rollout gated on instance readiness
    bool                spec_adaptive_d_enabled       = false;
    std::uint32_t       spec_adaptive_cap_d           = 0;
    bool                slot_sched_expert_aware       = false;
    std::uint8_t        vram_policy_mode              = 0;
    bool                mixed_prefill_cap_tighten_only = false;
};

struct CandidatePlan {
    std::uint64_t                   session_id                  = 0;
    std::uint32_t                   attempt_id                  = 0;
    std::string                     candidate_id;
    std::string                     execution_dedup_key; // Attempt-free canonical execution-difference key
    std::string                     planned_kv_path; // "dense_l0" | "b1_hybrid" | "tiered_m3" | "streaming_qsa"
    bool                            planned_kv_streaming_enabled = false;
    std::uint32_t                   planned_streaming_cs_tokens  = 0;
    double                          planned_streaming_cs_ratio   = 0.0;
    bool                            planned_streaming_cs_tokens_explicit = false;
    bool                            planned_streaming_cs_ratio_explicit  = false;
    bool                            planned_streaming_fits_in_cs_bypass  = false;
    std::uint64_t                   planned_streaming_host_backing_bytes = 0;
    std::string                     planned_streaming_granularity;
    KvOffloadMode                   planned_kv_offload_mode      = KvOffloadMode::auto_select;
    bool                            planned_kv_b2_sparse         = false;
    KvB3ColdDtype                   planned_kv_b3_cold_dtype     = KvB3ColdDtype::off;
    std::uint32_t                   planned_n_seq_eff            = 1;
    bool                            planned_flash_attn_active    = false;
    std::vector<std::uint64_t>      reservation_ids;
    std::uint64_t                   baseline_sample_epoch        = 0;
    PrecisionTier                   precision_tier              = PrecisionTier::Balanced;
    PolicyEnvClass                  derived_env_class           = PolicyEnvClass::CpuFallback;
    WeightResidencyTier             weight_tier                 = WeightResidencyTier::CsAll;
    KvResidencyTier                 kv_tier                     = KvResidencyTier::CsAll;
    std::uint32_t                   paged_layers                = 0;
    std::vector<PassId>             active_passes;
    std::string                     chosen_spec_kind;
    DraftSourceKind                 chosen_draft_source         = DraftSourceKind::None;
    std::string                     chosen_draft_model_path;
    std::int32_t                    chosen_draft_device_idx     = -1;
    std::string                     chosen_draft_identity_key;
    bool                            model_weights_already_in_baseline = false;
    bool                            spec_yield_allowed          = false;
    bool                            spec_draft_switch_allowed   = false;
    bool                            joint_solver_invoked        = false;
    std::vector<std::string>        visited_fallback_ids;
    std::vector<PerDevicePlanSlice> per_device_slices;
    std::vector<std::uint8_t>       per_layer_kv_tier;
    std::vector<KvB3ColdDtype>      per_layer_cold_dtype;
    std::uint64_t                   graph_workspace_upper_bytes = 0;
    std::uint64_t                   planned_staging_reserved_bytes = 0;
    std::uint64_t                   host_budget_reserved_bytes  = 0;
    std::uint64_t                   kv_cold_pool_bytes          = 0;
    std::uint64_t                   expert_hs_budget_bytes      = 0;
    std::uint32_t                   warm_pages                  = 0;
    bool                            warm_lag1                   = false;
    KvB3WarmDtype                   warm_dtype                  = KvB3WarmDtype::f16;
    std::uint64_t                   est_warm_gpu_bytes          = 0;
    bool                            elastic_kv_eligible         = false;
    std::vector<std::string>        spec_fallback_chain_ids;
    std::uint32_t                   effective_max_ubatch        = 0; // 0 = unclamped
    bool                            requires_group_identity_verification = false;
    bool                            pending_post_load           = true;
    std::string                     io_engine_requested;
    std::string                     io_engine_effective;
    std::string                     direct_io_requested;
    std::string                     direct_io_effective;

    // Multi-dimensional execution-difference attributes & resource reservation breakdown
    std::string                     planned_spec_strategy; // "none"|"chained_mtp"|"draft-mtp"|"ngram-mod"|"external"
    std::string                     planned_paging_mode;   // "resident"|"paged_moe"
    std::string                     planned_cold_cpu_mode; // "off"|"auto"|"on"
    std::string                     planned_async_h2d_mode;// "off"|"auto"|"on"
    std::string                     planned_async_dual_branch_mode; // "off"|"auto"|"on"
    std::string                     planned_hs_quota_bucket;
    std::string                     planned_hs_warmer_mode;// "auto"|"on"|"off"
    std::string                     planned_device_placement_hash;
    std::string                     planned_kv_weight_precision;
    std::uint64_t                   estimated_builtin_mtp_vram_bytes = 0;
    std::uint64_t                   ple_host_reserved_bytes          = 0;
    std::uint64_t                   ple_host_table_reserved_bytes    = 0;
    bool                            ple_preempted_hs                 = false;
    bool                            ple_lazy_mmap_bounded            = false;
    std::uint32_t                   planned_recurrent_max_draft      = 0; // 0 = unclamped
    bool                            planned_recurrent_requires_replay = false;

    // Unified structured selection audit fields
    std::string                     selection_origin;  // "auto_preferred"|"auto_fallback"|"manual_override"|"manual_partial_lock"|"manual_custom_entry"
    std::string                     entry_pass_id;     // "entry.auto"|"entry.manual"|...
    std::string                     entry_selection_origin = "default_auto";
    bool                            entry_is_custom = false;
    std::string                     planned_vram_policy;
    std::string                     planned_vram_policy_origin;
    bool                            planned_vram_policy_locked = false;
    bool                            planned_vram_policy_l1l2_antipingpong = false;
    bool                            planned_prefill_protect_decode_hot = false;
    std::string                     planned_prefill_protect_origin = "default_off";
    // Read-only MoE resident/paged split audit fields
    std::string                     planned_memory_regime;
    std::uint32_t                   planned_paged_floor_pct       = 0;
    bool                            planned_paged_floor_explicit  = false;
    std::uint32_t                   planned_resident_layers       = 0;
    double                          planned_paged_residency_ratio = 1.0;
    std::string                     planned_kv_yield_reason;
    std::string                     planned_spec_cliff_reason;
    AsyncTransferCapabilitySplit    async_capability_split{};
    std::vector<CapabilityResolutionRecord> capability_resolutions;
    std::vector<std::string>        locked_scope;
    bool                            fallback_occurred = false;
    std::vector<std::string>        changed_items;
    std::string                     selection_reason;

    // Deterministic sorted audit, consumed tuning keys, hot snapshot, & field provenance
    std::vector<PassAuditRecord>     pass_audit;
    std::vector<FieldProvenance>     field_provenance;
    std::vector<std::string>         consumed_planning_keys;
    HotPathPlanSnapshot              effective_hot_snapshot;
    std::vector<LoadRuleAuditRecord> load_rule_audit;
    // Single-source per-pool desktop/UMA budget outcomes (H_raw / H_eff / R / C / Q / D)
    std::vector<PoolBudgetResult>    pool_budgets;
    // Structured post-load binding contracts and prediction records
    std::vector<ExactLayoutCommitment>         exact_layout_commitments;
    std::vector<AuthorizedRangeCommitment>     authorized_range_commitments;
    std::vector<AuthorizedSetCommitment>       authorized_set_commitments;
    std::vector<ReservedDynamicPathCommitment> reserved_dynamic_paths;
    std::vector<PredictionVsObservationRecord> prediction_records;
    std::uint64_t                              expected_prior_model_generation = 0;
    DeclaredInstanceDispatch                   declared_instance_dispatch{};
    std::string                                planned_hip_rdna3_mmvq_mode = "not_applicable";
    std::string                                planned_vk_inkling2_fusion  = "not_applicable";
    std::string                                planned_vk_mmid_small_batch = "not_applicable";
    struct AosAutoPackPlan {
        std::string   mode            = "auto";
        std::string   scope           = "all_moe";
        bool          eligible        = false;
        std::string   action          = "skip_disabled";
        std::string   target_path;
        std::uint64_t estimated_bytes = 0;
        std::uint64_t available_bytes = 0;
        bool          space_checked   = false;
        std::uint64_t min_free_bytes  = 2ULL << 30;
        std::string   reason;
    };
    AosAutoPackPlan                            aos_autopack_plan{};
};

enum class PlanFailureKind : std::uint8_t {
    None,
    CapacityInsufficient,  // Release reservations and try next unvisited fallback candidate
    CandidateIncompatible, // Release reservations and try next unvisited fallback candidate
    UnrecoverableLoadError // Never mask with automatic fallback
};

// Reported back by the runtime engine after graph reserve and loaded-draft verification.
struct PostLoadLedger {
    std::uint64_t             session_id                   = 0;
    std::uint32_t             attempt_id                   = 0;
    std::string               candidate_id;
    PlanFailureKind           failure_kind                 = PlanFailureKind::None;
    FailureScope              failure_scope                = FailureScope::None;
    std::string               failure_target_handle;
    std::int32_t              failure_device_idx           = -1; // Optional device scope for DeviceOp failures
    std::string               failure_stable_device_id;          // Optional stable device ID for DeviceOp failures
    std::string               failure_detail;
    std::map<std::uint32_t, std::uint64_t> refreshed_pool_free_bytes;
    std::optional<std::uint64_t>           refreshed_host_avail_bytes;
    std::uint64_t             refreshed_sample_epoch       = 0u;
    // Distinct pre-commit OS watermark resample taken BEFORE Phase 5 commit on the normal success path
    // (kept separate from post-failure retry resampling in refreshed_* above).
    std::map<std::uint32_t, std::uint64_t> pre_commit_pool_free_bytes;
    std::map<std::uint32_t, std::uint64_t> pre_commit_os_api_avail_cap_bytes;
    std::optional<std::uint64_t>           pre_commit_host_avail_bytes;
    std::optional<std::uint64_t>           pre_commit_host_cgroup_avail_bytes;
    std::optional<std::uint64_t>           pre_commit_host_cgroup_limit_bytes;
    std::optional<std::uint64_t>           pre_commit_android_lmkd_pressure_reserve_bytes;
    std::uint64_t             pre_commit_sample_epoch      = 0u;
    std::vector<DeviceOpCaps> verified_op_caps;
    std::vector<AllocViewTag> actual_alloc_views;
    std::uint64_t             actual_graph_workspace_bytes = 0;
    std::map<std::uint32_t, std::uint64_t> actual_graph_workspace_by_pool;
    std::uint64_t             actual_host_quota_bytes      = 0;
    std::optional<std::uint32_t> actual_host_quota_pool_id;
    bool                      draft_loaded_and_verified    = false;
    bool                      has_actual_usage_report      = false;
    TriStateCap               verified_io_uring_cap        = TriStateCap::Unknown;
    TriStateCap               verified_model_o_direct_cap  = TriStateCap::Unknown;
    TriStateCap               verified_kv_o_direct_cap     = TriStateCap::Unknown;
    TriStateCap               verified_group_identity      = TriStateCap::Unknown;
    // Actual post-load runtime state verified in Phase 5 against strict_exact and draft identity.
    bool                      has_actual_runtime_state     = false;
    std::string               actual_kv_type_k;
    std::string               actual_kv_type_v;
    bool                      actual_cold_cpu_active       = false;
    bool                      actual_elastic_kv_active     = false;
    bool                      actual_b2_or_cold_kv_active  = false;
    bool                      has_actual_draft_identity    = false;
    DraftSourceKind           actual_draft_source          = DraftSourceKind::None;
    std::string               actual_spec_kind;
    std::string               actual_draft_model_path;
    // Actual post-load server capability snapshot fed into Phase 5 prior to single ExecutionPlan publish.
    bool                      has_actual_server_runtime    = false;
    bool                      actual_spec_active           = false;
    std::uint32_t             actual_n_parallel            = 0u;
    bool                      actual_has_multimodal        = false;
    std::uint32_t             actual_n_batch               = 0u;
    std::uint32_t             actual_n_ubatch              = 0u;
    // Mandatory Phase 5 actual-binding evidence populated from live context before publish.
    bool                      has_actual_binding_evidence  = false;
    std::string               actual_kv_path; // "dense_l0" | "b1_hybrid" | "tiered_m3" | "streaming_qsa"
    std::uint32_t             actual_streaming_cs_tokens   = 0u;
    std::string               actual_streaming_granularity;
    std::uint32_t             actual_n_seq_eff             = 0u;
    bool                      actual_flash_attn_active     = false;
    bool                      actual_trunk_model_verified  = false;
    std::string               actual_trunk_model_identity;
    bool                      actual_draft_bound           = false;
    bool                      runtime_draft_paused_by_gate = false;
    bool                      draft_views_append_attempted = false;
    bool                      draft_views_appended_ok      = false;
    bool                      alloc_roots_complete         = false;
    bool                      context_reused               = false;
    std::uint32_t             reused_from_attempt_id       = 0u;
    bool                      context_reuse_compat_verified = false;
    std::uint64_t             commit_sample_epoch          = 0u;
    // Structured build identity, model generation, reuse proof, root/view, MoE, and capability receipts
    BinaryBuildIdentity       build_identity{};
    bool                      has_build_identity           = false;
    ModelIdentityReceipt      model_receipt{};
    ReceiptReuseKind          reuse_kind                   = ReceiptReuseKind::FreshLoad;
    bool                      source_context_was_published = false;
    bool                      model_reuse_compat_verified  = false;
    ModelReuseProof           model_reuse_proof{};
    std::uint64_t             prior_model_generation       = 0u;
    std::vector<std::uint64_t> prior_model_root_alloc_ids;
    std::vector<AllocRootRecord> actual_alloc_roots;
    std::vector<AllocSubViewRecord> actual_alloc_sub_views;
    std::vector<DeviceMoEReceipt> device_moe_receipts;
    std::vector<CapabilityProviderReceipt> capability_receipts;
    std::map<std::string, std::int64_t> actual_range_values;
    std::map<std::string, std::string>  actual_set_values;
    std::vector<ReservedDynamicPathReceipt> actual_dynamic_paths;
    std::vector<PredictionVsObservationRecord> observation_records;
    bool                      actual_usage_forged_from_prediction = false;
    std::uint32_t             actual_n_ctx_total           = 0u;
    std::uint32_t             actual_n_ctx_seq             = 0u;
    std::uint32_t             actual_n_stream              = 0u;
    bool                      actual_fits_in_cs            = false;
    std::uint32_t             actual_aligned_cs_tokens     = 0u;
    SharedPoolAdmissionReceipt shared_pool_admission{};
    BoundInstanceDispatchReceipt instance_dispatch_receipt{};
};

struct ExecutionPlan {
    std::uint64_t                   session_id          = 0;
    std::uint64_t                   model_load_epoch    = 0;
    std::uint64_t                   policy_version      = 1;
    std::string                     published_candidate_id;
    std::string                     execution_dedup_key;
    std::string                     planned_kv_path;
    PrecisionTier                   precision_tier      = PrecisionTier::Balanced;
    bool                            strict_exact      = false;
    PolicyEnvClass                  derived_env_class = PolicyEnvClass::CpuFallback;
    std::uint32_t                   paged_layers      = 0;
    std::uint32_t                   published_attempt_id = 0;
    std::string                     chosen_spec_kind;
    DraftSourceKind                 chosen_draft_source = DraftSourceKind::None;
    std::string                     chosen_draft_model_path;
    std::int32_t                    chosen_draft_device_idx = -1;
    std::string                     chosen_draft_identity_key;
    bool                            spec_yield_allowed  = false;
    bool                            spec_draft_switch_allowed = false;
    bool                            joint_solver_invoked = false;
    std::uint64_t                   graph_workspace_upper_bytes = 0;
    std::uint64_t                   planned_staging_reserved_bytes = 0;
    std::uint64_t                   host_budget_reserved_bytes  = 0;
    std::uint64_t                   kv_cold_pool_bytes          = 0;
    std::uint64_t                   expert_hs_budget_bytes      = 0;
    std::uint32_t                   warm_pages                  = 0;
    bool                            warm_lag1                   = false;
    KvB3WarmDtype                   warm_dtype                  = KvB3WarmDtype::f16;
    std::uint64_t                   est_warm_gpu_bytes          = 0;
    bool                            elastic_kv_eligible         = false;
    std::vector<std::string>        spec_fallback_chain_ids;
    std::uint64_t                   actual_graph_workspace_bytes = 0;
    std::uint64_t                   actual_host_quota_bytes      = 0;
    bool                            has_actual_usage_report      = false;
    std::uint32_t                   effective_max_ubatch        = 0;
    std::vector<PerDevicePlanSlice> per_device_slices;
    std::vector<std::uint8_t>       per_layer_kv_tier;
    std::vector<KvB3ColdDtype>      per_layer_cold_dtype;
    std::vector<AllocViewTag>       actual_alloc_views;
    std::vector<PassAuditRecord>     pass_audit;
    std::vector<FieldProvenance>     field_provenance;
    std::vector<std::string>         retry_history;
    HotPathPlanSnapshot              startup_hot_snapshot;
    std::vector<LoadRuleAuditRecord> load_rule_audit;
    std::vector<CompiledRule>        runtime_rules;
    std::size_t                      rules_loaded_count = 0u;
    std::string                      active_pass_set_fingerprint;
    std::string                      rule_set_fingerprint;
    // Actual post-load binding evidence recorded at Phase 5 publish.
    bool                             has_actual_binding_evidence  = false;
    std::string                      actual_kv_path;
    std::uint32_t                    actual_streaming_cs_tokens   = 0u;
    std::string                      actual_streaming_granularity;
    std::uint32_t                    actual_n_seq_eff             = 0u;
    bool                             actual_flash_attn_active     = false;
    bool                             actual_trunk_model_verified  = false;
    std::string                      actual_trunk_model_identity;
    bool                             actual_draft_bound           = false;
    bool                             runtime_draft_paused_by_gate = false;
    bool                             draft_views_append_attempted = false;
    bool                             draft_views_appended_ok      = false;
    bool                             alloc_roots_complete         = false;
    bool                             context_reused               = false;
    std::uint32_t                    reused_from_attempt_id       = 0u;
    std::vector<std::uint64_t>       reservation_ids;
    std::shared_ptr<void>            reservation_lease;
    // Multi-dimensional execution-difference & structured selection audit fields
    std::string                      planned_spec_strategy;
    std::string                      planned_paging_mode;
    std::string                      planned_cold_cpu_mode;
    std::string                      planned_async_h2d_mode;
    std::string                      planned_async_dual_branch_mode;
    std::string                      planned_hs_quota_bucket;
    std::string                      planned_hs_warmer_mode;
    std::string                      planned_device_placement_hash;
    std::string                      planned_kv_weight_precision;
    std::uint64_t                    estimated_builtin_mtp_vram_bytes  = 0;
    std::uint64_t                    ple_host_reserved_bytes           = 0;
    std::uint64_t                    ple_host_table_reserved_bytes     = 0;
    bool                             ple_preempted_hs                  = false;
    bool                             ple_lazy_mmap_bounded             = false;
    std::uint32_t                    planned_recurrent_max_draft       = 0;
    bool                             planned_recurrent_requires_replay = false;
    std::string                      selection_origin;
    std::string                      entry_pass_id;
    std::string                      entry_selection_origin = "default_auto";
    bool                             entry_is_custom = false;
    std::string                      planned_vram_policy = "lru";
    std::string                      planned_vram_policy_origin = "inactive_no_paged_pool";
    bool                             planned_vram_policy_locked = false;
    bool                             planned_vram_policy_l1l2_antipingpong = false;
    bool                             planned_prefill_protect_decode_hot = false;
    std::string                      planned_prefill_protect_origin = "default_off";
    // Read-only MoE resident/paged split audit fields
    std::string                      planned_memory_regime;
    std::uint32_t                    planned_paged_floor_pct       = 0;
    std::uint32_t                    planned_resident_layers       = 0;
    double                           planned_paged_residency_ratio = 1.0;
    std::string                      planned_kv_yield_reason;
    std::string                      planned_spec_cliff_reason;
    AsyncTransferCapabilitySplit     async_capability_split{};
    std::vector<CapabilityResolutionRecord> capability_resolutions;
    std::vector<std::string>         locked_scope;
    bool                             fallback_occurred = false;
    std::vector<std::string>         changed_items;
    std::string                      selection_reason;
    // Single-source per-pool desktop/UMA budget outcomes (H_raw / H_eff / R / C / Q / D)
    std::vector<PoolBudgetResult>    pool_budgets;
    // Published build identity, model generation, reuse, MoE, capability, and read-only ledger audit
    BinaryBuildIdentity              build_identity{};
    ModelIdentityReceipt             model_receipt{};
    ReceiptReuseKind                 reuse_kind                   = ReceiptReuseKind::FreshLoad;
    bool                             model_reuse_compat_verified  = false;
    std::vector<DeviceMoEReceipt>    device_moe_receipts;
    std::vector<CapabilityProviderReceipt> capability_receipts;
    std::uint32_t                    actual_n_ctx_total           = 0u;
    std::uint32_t                    actual_n_ctx_seq             = 0u;
    std::uint32_t                    actual_n_stream              = 0u;
    bool                             actual_fits_in_cs            = false;
    std::uint32_t                    actual_aligned_cs_tokens     = 0u;
    SharedPoolAdmissionReceipt       shared_pool_admission{};
    DeclaredInstanceDispatch         declared_instance_dispatch{};
    BoundInstanceDispatchReceipt     bound_instance_dispatch{};
    std::string                      planned_hip_rdna3_mmvq_mode = "not_applicable";
    std::string                      planned_vk_inkling2_fusion  = "not_applicable";
    std::string                      planned_vk_mmid_small_batch = "not_applicable";
    CandidatePlan::AosAutoPackPlan   aos_autopack_plan{};
    ShadowLedgerAuditReport          ledger_audit{};
};

// Bidirectional planning session owned by a single entrypoint (server / cli / direct C API).
class PlanSession {
public:
    static constexpr std::uint32_t kDefaultMaxAttempts = 16u;

    PlanSession(RequestedConfig request,
                ExecutionFacts pre_load_facts,
                std::uint64_t model_load_epoch = 1u,
                PoolReservationLedger * reservation_ledger = nullptr);
    ~PlanSession();

    PlanSession(const PlanSession &) = delete;
    PlanSession & operator=(const PlanSession &) = delete;
    PlanSession(PlanSession && other) noexcept;
    PlanSession & operator=(PlanSession && other) noexcept;

    void set_max_attempts(std::uint32_t max_attempts) noexcept {
        max_attempts_ = (max_attempts == 0u) ? 1u : max_attempts;
    }
    std::uint32_t max_attempts() const noexcept { return max_attempts_; }

    // Enable dry-run planning mode: evaluates constraints and predictions without reserving
    // pool budget or permitting publication / epoch advancement.
    void set_dry_run_mode(bool dry_run) noexcept { dry_run_mode_ = dry_run; }
    bool is_dry_run_mode() const noexcept { return dry_run_mode_; }

    // Optional pre-sampled capacity inputs so Phase 2 cap.joint_solver reuses the exact
    // same memory/KV/host sample without duplicate probing.
    void set_joint_capacity_inputs(const KvAutoPlanInput & kv_auto_in,
                                   std::vector<VramDeviceSamplePoint1> pre_kv_devices = {},
                                   std::vector<VramDeviceSamplePoint2> post_kv_devices = {},
                                   std::optional<HostBudgetPlanInput> host_budget_in = std::nullopt);

    // Phase 0b: Statically validate and evaluate load-stage [[rule]] entries once before Phase 2.
    // Safe to call before next_candidate() so entrypoints can project RuleLoad overrides into runtime layers.
    bool prepare_load_rules(std::vector<ConflictDiagnostic> & out_diags);

    // Update effective planning facts once after prepare_load_rules() and before next_candidate()
    // initializes the fallback queue (immutable across retries; pre-rule facts stay frozen for rule eval).
    bool refresh_facts_after_load_rules(const ExecutionFacts & updated_facts);

    // Phase 0-4: Produce the next unvisited CandidatePlan (explicit hard conflicts fail closed
    // immediately with zero memory allocation).
    bool next_candidate(CandidatePlan & out_candidate,
                        std::vector<ConflictDiagnostic> & out_diags);

    // Phase 5 read-only check: validates receipt identity & post-load binding/accounting WITHOUT
    // mutating session state, releasing reservations, or invoking external epoch allocation.
    // Lets entrypoints enforce strict cleanup (1. stop workers -> 2. free contexts -> 3. finalize_attempt)
    // before releasing uncommitted planner reservations on Phase 5 failure.
    bool verify_post_load_readonly(const PostLoadLedger & ledger,
                                   std::vector<ConflictDiagnostic> & out_diags) const;

    // Phase 5: Consume PostLoadLedger; publishes immutable ExecutionPlan on success,
    // or records retryable failure so caller releases reservations before calling next_candidate().
    bool finalize_attempt(const PostLoadLedger & ledger,
                          ExecutionPlan & out_published_plan,
                          std::vector<ConflictDiagnostic> & out_diags);

    // Phase 5 overload that invokes epoch_supplier ONLY ONCE after Phase 5 validation passes,
    // ensuring external model_load_epoch is never bumped on failed attempts or stale receipts.
    // Optional pre_release_on_invalid_epoch runs BEFORE releasing reservations when epoch_supplier
    // returns an invalid or exhausted epoch, preserving strict resource cleanup ordering.
    bool finalize_attempt_with_epoch_supplier(
        const PostLoadLedger & ledger,
        const std::function<std::uint64_t()> & epoch_supplier,
        ExecutionPlan & out_published_plan,
        std::vector<ConflictDiagnostic> & out_diags,
        const std::function<void()> & pre_release_on_invalid_epoch = nullptr);

    const RequestedConfig & effective_request() const noexcept { return effective_request_; }
    // Runtime watermark-drop / hotplug / device-loss / overlapping-context-peak enforcement:
    // pauses new pool reservations immediately when budget/topology is violated without mutating published plans.
    WatermarkRecheckDecision handle_runtime_watermark_event(
        const WatermarkRecheckInput & in,
        PoolReservationLedger * ledger_override = nullptr);
    bool has_applied_load_rules() const noexcept;
    bool is_published() const noexcept { return published_; }
    bool is_aborted() const noexcept { return aborted_; }
    bool has_active_candidate() const noexcept { return has_active_candidate_; }
    std::uint64_t session_id() const noexcept { return session_id_; }
    std::uint64_t model_load_epoch() const noexcept { return model_load_epoch_; }
    std::uint64_t published_model_load_epoch() const noexcept { return published_model_load_epoch_; }
    const std::vector<std::string> & retry_history() const noexcept { return retry_history_; }

private:
    enum class SessionState : std::uint8_t {
        Ready = 0,
        AwaitingLedger = 1,
        RetryReady = 2,
        Published = 3,
        Aborted = 4,
    };

    struct PlanCandidateChoice {
        std::string     fallback_id;             // Legacy-compatible spec fallback token (for spec_fallback_chain_ids)
        std::string     draft_identity_key;      // Canonical full structured DraftIdentity key
        std::string     canonical_candidate_id;  // Full multi-dimensional execution-difference canonical ID
        // KV & Streaming dimensions
        std::string     kv_path;                 // "dense_l0" | "b1_hybrid" | "tiered_m3" | "streaming_qsa"
        bool            use_streaming_qsa = false;
        std::uint32_t   cs_tokens         = 0u;
        double          cs_ratio          = 0.0;
        std::string     cs_granularity    = "low";
        bool            fits_in_cs_bypass = false;
        // Speculative draft dimensions
        std::string     spec_strategy;           // "none" | "chained_mtp" | "draft-mtp" | "ngram-mod" | "external"
        std::string     spec_kind;               // "none" | "chained(ngram+draft-mtp)" | "draft-mtp" | "ngram-mod" | "external-draft" | "eagle3"
        std::string     model_path;
        DraftSourceKind source_kind = DraftSourceKind::None;
        std::uint64_t   draft_vram_bytes = 0;
        std::uint64_t   draft_compute_slack_bytes = 0;
        std::int32_t    target_device_idx = -1;
        bool            shares_target_lm_head = false;
        // MoE / Host / Device execution dimensions
        std::string     paging_mode        = "resident";
        std::string     cold_cpu_mode      = "off";
        std::string     async_h2d_mode     = "auto";
        std::string     async_dual_branch_mode = "off";
        std::string     kv_yield_reason;
        std::string     spec_cliff_reason;
        bool            spec_demoted_by_cliff = false;
        std::string     hs_quota_bucket    = "hs_auto";
        std::string     hs_warmer_mode     = "auto";
        std::string     device_placement_hash;
        std::string     kv_weight_precision;
        std::vector<std::string> required_device_ops;
        std::vector<std::string> required_device_op_keys; // Device-scoped keys ("dev=<id>|op=<name>")
        // Deterministic workload-aware ranking tuple
        std::uint32_t   combo_tier_rank        = 0u;
        std::uint32_t   workload_score_bucket  = 0u;
        std::uint32_t   peak_pool_ratio_bps    = 0u; // basis points [0..10000+]
        bool            is_preferred_candidate = false;
        bool            eliminated             = false;
        std::string     elimination_reason;
    };

    void initialize_load_rules_once();
    void initialize_fallback_queue();

    RequestedConfig request_;
    RequestedConfig effective_request_;
    ExecutionFacts  pre_rule_facts_;
    ExecutionFacts  facts_;
    std::uint64_t   session_id_ = 0u;
    std::uint64_t   model_load_epoch_ = 1u;
    std::uint64_t   published_model_load_epoch_ = 0u;
    SessionState    state_ = SessionState::Ready;
    bool            load_rules_evaluated_ = false;
    bool            initialized_ = false;
    bool            published_   = false;
    bool            aborted_     = false;
    bool            has_active_candidate_ = false;
    std::uint32_t   max_attempts_ = kDefaultMaxAttempts;
    std::uint32_t   next_attempt_id_ = 0;
    std::size_t     next_fallback_idx_ = 0;
    std::size_t     active_choice_idx_ = 0;
    std::vector<PlanCandidateChoice> fallback_queue_;
    bool            has_preferred_choice_ = false;
    bool            spec_locked_single_identity_ = false;
    bool            spec_forbids_none_ = false;
    bool            spec_pass_disabled_ = false;
    std::string     preferred_kv_path_;
    std::string     preferred_spec_strategy_;
    std::string     preferred_draft_identity_key_;
    std::uint32_t   preferred_cs_tokens_ = 0u;
    std::string     preferred_cs_granularity_;
    std::string     preferred_cold_cpu_mode_;
    std::string     preferred_async_h2d_mode_;
    std::string     preferred_async_dual_branch_mode_;
    std::string     preferred_candidate_id_;
    std::string     spec_cliff_demoted_detail_;
    std::vector<std::string>         precheck_pruned_reasons_;
    std::vector<ConflictDiagnostic>  rule_init_diags_;
    std::vector<ConflictDiagnostic>  queue_init_diags_;
    std::vector<LoadRuleAuditRecord> load_rule_audit_;
    std::vector<std::string> visited_fallback_ids_;
    std::vector<std::string> visited_execution_dedup_keys_;
    std::vector<std::string> retry_history_;
    CandidatePlan   current_candidate_;
    std::optional<KvAutoPlanInput>      joint_kv_auto_input_;
    std::vector<VramDeviceSamplePoint1> joint_pre_kv_devices_;
    std::vector<VramDeviceSamplePoint2> joint_post_kv_devices_;
    std::optional<HostBudgetPlanInput>  joint_host_budget_input_;
    PoolReservationLedger *             reservation_ledger_ = nullptr;
    std::vector<std::uint64_t>          active_reservation_ids_;
    std::uint64_t                       baseline_sample_epoch_ = 0u;
    bool                                dry_run_mode_ = false;
    std::set<std::string>               consumed_receipt_keys_;
    std::string                         resolved_entry_pass_id_ = "entry.auto";
    std::string                         resolved_entry_origin_ = "default_auto";
    bool                                resolved_entry_is_custom_ = false;
    bool                                resolved_entry_strict_manual_ = false;
};

class ConflictValidator {
public:
    // Evaluates explicit request intents, hardware/model facts, and candidate plan together.
    static bool validate_candidate(const RequestedConfig & request,
                                   const ExecutionFacts & facts,
                                   const CandidatePlan & candidate,
                                   std::vector<ConflictDiagnostic> & out_diags);

    static bool validate_post_load(const RequestedConfig & request,
                                   const ExecutionFacts & facts,
                                   const CandidatePlan & candidate,
                                   const PostLoadLedger & ledger,
                                   std::vector<ConflictDiagnostic> & out_diags);
};

enum class TriggerSource : std::uint8_t { TelemetryAuto, OperatorOverride };

struct HotSwitchRequest {
    std::uint64_t model_load_epoch        = 0;
    std::uint64_t expected_policy_version = 0;
    TomlDocument  patch;
};

enum class HotSwitchStatus : std::uint8_t {
    Committed,
    AcceptedAsyncPending,
    RejectedReloadRequired,
    RejectedMixedSafepoint,
    RejectedStaleVersion,
    RejectedWriteInProgress,
    RejectedConflict,
    RejectedLockedByOperator,
    RejectedCooldown,
    RejectedSyntaxError,
    AbortedInstanceUnavailable,
};

struct RollbackReport {
    std::uint64_t            new_policy_version = 0;
    std::vector<std::string> restored_fields;
    std::vector<std::string> skipped_unsafe_fields;
    std::vector<PassId>      released_locks;
};

struct HotSwitchCooldownPolicy {
    std::uint64_t cooldown_steps           = 4u; // minimum safe-epoch steps between TelemetryAuto switches per pass
    std::uint64_t hold_ms                  = 0u; // minimum wall-clock hold time (ms) between TelemetryAuto switches per pass
    std::uint64_t reverse_hysteresis_steps = 0u; // extra safe-epoch step hysteresis when reversing TelemetryAuto direction
};

struct SafeEpochReadiness {
    bool graph_idle = true; // target and draft compute graphs have finished / synchronized
    bool io_idle    = true; // no conflicting async expert/KV I/O is in flight
};

struct HotSwitchRequestRecord {
    std::string                     request_id;
    HotSwitchStatus                 status                  = HotSwitchStatus::AcceptedAsyncPending;
    std::uint64_t                   model_load_epoch        = 0;
    std::uint64_t                   expected_policy_version = 0;
    std::uint64_t                   new_policy_version      = 0;
    std::string                     safepoint               = "G0";
    std::string                     operation; // "patch" | "release_lock" | "rollback"
    std::vector<ConflictDiagnostic> diagnostics;
    std::optional<RollbackReport>   rollback_report;
    std::vector<PassId>             released_passes;
    bool                            has_committed_view      = false;
    HotPathPlanSnapshot             committed_snapshot;
    std::vector<PassId>             committed_operator_locks;
};

struct HotSwitchRuntimeCounters {
    std::uint64_t graph_reallocs             = 0;
    std::uint64_t graph_reallocs_same        = 0;
    std::uint64_t graph_reallocs_diff        = 0;
    std::uint64_t backend_ids_changed        = 0;
    std::uint64_t target_graph_realloc_same  = 0;
    std::uint64_t target_graph_realloc_diff  = 0;
    std::uint64_t target_backend_ids_changed = 0;
    std::uint64_t target_graph_reserve_calls = 0;
    std::uint64_t target_graph_alloc_calls   = 0;
    std::uint64_t draft_graph_realloc_same   = 0;
    std::uint64_t draft_graph_realloc_diff   = 0;
    std::uint64_t draft_backend_ids_changed  = 0;
    std::uint64_t draft_graph_realloc_total  = 0;
    std::uint32_t max_slot_wait_age          = 0;
    std::uint64_t hot_switch_commits         = 0;
    std::uint64_t inflight_replay_protected  = 0;
    std::uint64_t safe_epoch_steps           = 0;
    std::uint32_t active_same_batch_gen_slots = 0;
    std::uint32_t catchup_all_gen_slots       = 0;
};

// Bounded thread-safe terminal request history owned by server lifecycle across sleep/wake/reload.
class HotSwitchTerminalHistory {
public:
    static constexpr std::size_t kMaxTerminalHistory = 128u;

    void record(const HotSwitchRequestRecord & rec);
    void import_records(const std::vector<HotSwitchRequestRecord> & recs);
    std::vector<HotSwitchRequestRecord> export_all() const;
    std::optional<HotSwitchRequestRecord> find(std::string_view request_id) const;
    std::size_t size() const;

private:
    mutable std::mutex mu_;
    std::array<HotSwitchRequestRecord, kMaxTerminalHistory> ring_{};
    std::size_t head_  = 0u;
    std::size_t count_ = 0u;
};

struct HotSwitchPlanView {
    std::uint64_t                model_load_epoch        = 0;
    std::uint64_t                policy_version          = 0;
    PrecisionTier                precision_tier          = PrecisionTier::Balanced;
    bool                         strict_exact            = false;
    PolicyEnvClass               derived_env_class       = PolicyEnvClass::CpuFallback;
    std::uint32_t                paged_layers            = 0;
    std::uint32_t                effective_max_ubatch    = 0;
    std::string                  chosen_spec_kind;
    bool                         has_pending_write       = false;
    bool                         instance_available      = true;
    HotPathPlanSnapshot          effective_snapshot;
    std::vector<PassId>          operator_locks;
    std::vector<std::string>     writable_whitelist_fields;
    std::vector<PassAuditRecord> pass_audit;
    std::string                  active_pass_set_fingerprint;
    std::string                  rule_set_fingerprint;
    std::uint64_t                hot_switch_commits      = 0;
    std::uint64_t                safe_epoch_steps        = 0;
    DeclaredInstanceDispatch     declared_instance_dispatch{};
    BoundInstanceDispatchReceipt bound_instance_dispatch{};
    std::string                  planned_hip_rdna3_mmvq_mode = "not_applicable";
    std::string                  planned_vk_inkling2_fusion  = "not_applicable";
    std::string                  planned_vk_mmid_small_batch = "not_applicable";
    std::uint8_t                 compiled_hip_rdna3_mmvq_abi = 0u;
    std::uint8_t                 compiled_vk_inkling2_fusion_abi = 0u;
    std::uint8_t                 compiled_vk_mmid_small_batch_abi = 0u;
    CandidatePlan::AosAutoPackPlan aos_autopack_plan{};
    bool                         ledger_strict_ok        = false;
};

// Safe-epoch conditional write controller (at most 1 pending write per instance).
class HotSwitchController {
public:
    static constexpr std::size_t kMaxRequestHistory = 64u;
    static constexpr std::chrono::milliseconds kDefaultAsyncPendingTimeout{30000};

    explicit HotSwitchController(const ExecutionPlan & startup_plan);

    // Lock-free fast-path predicate for token steps with no pending write.
    bool has_pending_write() const noexcept {
        return has_pending_atomic_.load(std::memory_order_acquire);
    }

    // Lock-free step progression when no write is pending.
    void record_safe_epoch_step() noexcept {
        safe_epoch_steps_atomic_.fetch_add(1u, std::memory_order_relaxed);
    }

    // Enqueue conditional patch (returns AcceptedAsyncPending on valid enqueue, or immediate rejection).
    HotSwitchStatus submit_patch(const HotSwitchRequest & req,
                                 const ExecutionFacts & facts,
                                 TriggerSource trigger,
                                 std::uint64_t & out_new_version,
                                 std::vector<ConflictDiagnostic> & out_diags);

    // Explicit async enqueue returning a tracked request_id (never claims Committed prior to safe epoch).
    HotSwitchStatus submit_patch_async(const HotSwitchRequest & req,
                                       const ExecutionFacts & facts,
                                       TriggerSource trigger,
                                       std::uint64_t & out_new_version,
                                       std::string & out_request_id,
                                       std::vector<ConflictDiagnostic> & out_diags);

    // Sync enqueue + safe-epoch commit wait with deterministic timeout/abort handling.
    HotSwitchStatus submit_patch_sync(const HotSwitchRequest & req,
                                      const ExecutionFacts & facts,
                                      TriggerSource trigger,
                                      std::uint64_t & out_new_version,
                                      std::string & out_request_id,
                                      std::vector<ConflictDiagnostic> & out_diags,
                                      std::chrono::milliseconds timeout = std::chrono::milliseconds(5000),
                                      HotSwitchRequestRecord * out_record = nullptr);

    HotPathPlanSnapshot commit_and_snapshot_at_safe_epoch();
    HotPathPlanSnapshot commit_and_snapshot_at_safe_epoch(const ExecutionFacts & current_facts);
    HotPathPlanSnapshot commit_and_snapshot_at_safe_epoch(const ExecutionFacts & current_facts,
                                                          SafeEpochReadiness readiness);

    // Lightweight check whether a whitelisted runtime-rule patch would modify the active snapshot.
    // Returns true if a whitelisted field differs from current_snapshot_ OR if the patch targets a
    // non-whitelisted / invalid field that requires controller rejection auditing.
    bool would_patch_change_snapshot(const TomlDocument & patch,
                                     const ExecutionFacts & facts) const;

    // Lightweight preflight check under controller lock BEFORE synchronizing compute graphs:
    // returns Committed with out_ready_to_commit=true ONLY when the patch would actually change
    // the active snapshot and passes whitelist, active-pass, hardware-clamp, operator-lock, and
    // cooldown checks. Otherwise returns the immediate status (no-op Committed with ready=false,
    // RejectedLockedByOperator, RejectedCooldown, RejectedReloadRequired, etc.) with zero GPU sync.
    HotSwitchStatus preflight_telemetry_patch_at_safe_epoch(
        const TomlDocument & patch,
        const ExecutionFacts & facts,
        const HotSwitchCooldownPolicy & rule_cooldown,
        std::chrono::steady_clock::time_point now,
        bool & out_ready_to_commit,
        HotPathPlanSnapshot & out_snapshot,
        std::vector<ConflictDiagnostic> & out_diags) const;

    // Atomic safe-epoch TelemetryAuto patch application used by RuntimeRuleEvaluator.
    // Enforces single-safepoint whitelist, active pass checks, OperatorOverride locks, and
    // per-rule/per-pass anti-flapping cooldown without double-incrementing safe_epoch_steps.
    HotSwitchStatus try_apply_telemetry_patch_at_safe_epoch(
        const TomlDocument & patch,
        const ExecutionFacts & facts,
        SafeEpochReadiness readiness,
        const HotSwitchCooldownPolicy & rule_cooldown,
        std::chrono::steady_clock::time_point now,
        bool & out_changed,
        HotPathPlanSnapshot & out_snapshot,
        std::vector<ConflictDiagnostic> & out_diags);

    // Zero-allocation POD runtime rule evaluation paths (used by RuntimeRuleEvaluator hot loop).
    bool would_compiled_patch_change_snapshot(const CompiledRuntimePatch & patch,
                                              const ExecutionFacts & facts) const noexcept;

    HotSwitchStatus preflight_compiled_telemetry_patch_at_safe_epoch(
        const CompiledRuntimePatch & patch,
        const ExecutionFacts & facts,
        const HotSwitchCooldownPolicy & rule_cooldown,
        std::chrono::steady_clock::time_point now,
        bool & out_ready_to_commit,
        HotPathPlanSnapshot & out_snapshot,
        TelemetryRejectReason & out_reason) const noexcept;

    HotSwitchStatus try_apply_compiled_telemetry_patch_at_safe_epoch(
        const CompiledRuntimePatch & patch,
        const ExecutionFacts & facts,
        SafeEpochReadiness readiness,
        const HotSwitchCooldownPolicy & rule_cooldown,
        std::chrono::steady_clock::time_point now,
        bool & out_changed,
        HotPathPlanSnapshot & out_snapshot,
        TelemetryRejectReason & out_reason) noexcept;

    HotSwitchStatus release_operator_locks(std::uint64_t model_load_epoch,
                                           std::uint64_t expected_policy_version,
                                           const std::vector<PassId> & target_passes,
                                           std::uint64_t & out_new_version);

    HotSwitchStatus release_operator_locks_async(std::uint64_t model_load_epoch,
                                                 std::uint64_t expected_policy_version,
                                                 const std::vector<PassId> & target_passes,
                                                 std::uint64_t & out_new_version,
                                                 std::string & out_request_id,
                                                 std::vector<ConflictDiagnostic> & out_diags);

    HotSwitchStatus release_operator_locks_sync(std::uint64_t model_load_epoch,
                                                std::uint64_t expected_policy_version,
                                                const std::vector<PassId> & target_passes,
                                                std::uint64_t & out_new_version,
                                                std::string & out_request_id,
                                                std::vector<ConflictDiagnostic> & out_diags,
                                                std::chrono::milliseconds timeout = std::chrono::milliseconds(5000),
                                                HotSwitchRequestRecord * out_record = nullptr);

    HotSwitchStatus rollback_to_startup(std::uint64_t model_load_epoch,
                                        std::uint64_t expected_policy_version,
                                        const ExecutionFacts & facts,
                                        RollbackReport & out_report);

    HotSwitchStatus rollback_to_startup_async(std::uint64_t model_load_epoch,
                                              std::uint64_t expected_policy_version,
                                              const ExecutionFacts & facts,
                                              RollbackReport & out_report,
                                              std::string & out_request_id,
                                              std::vector<ConflictDiagnostic> & out_diags);

    HotSwitchStatus rollback_to_startup_sync(std::uint64_t model_load_epoch,
                                             std::uint64_t expected_policy_version,
                                             const ExecutionFacts & facts,
                                             RollbackReport & out_report,
                                             std::string & out_request_id,
                                             std::vector<ConflictDiagnostic> & out_diags,
                                             std::chrono::milliseconds timeout = std::chrono::milliseconds(5000),
                                             HotSwitchRequestRecord * out_record = nullptr);

    // Request status query (bounded ring history of accepted requests; enforces pending deadline expiry).
    std::optional<HotSwitchRequestRecord> get_request_status(std::string_view request_id) const;

    // Deterministically cancel an in-flight async pending request before its safe epoch (zero version drift).
    HotSwitchStatus cancel_pending_request(std::string_view request_id,
                                           std::vector<ConflictDiagnostic> & out_diags);

    const std::string & active_pass_set_fingerprint() const noexcept { return active_pass_set_fingerprint_; }
    const std::string & rule_set_fingerprint() const noexcept { return rule_set_fingerprint_; }

    // Export all terminal request records currently retained in this controller.
    std::vector<HotSwitchRequestRecord> export_terminal_records() const;

    // Optional shared terminal history sink persisting completed/aborted records across sleep/reload.
    void set_terminal_history(std::shared_ptr<HotSwitchTerminalHistory> history);

    // Single-lock consistent plan view for control-plane inspection.
    HotSwitchPlanView build_plan_view(const ExecutionFacts & current_facts) const;
    std::string serialize_plan_view_json(const ExecutionFacts & current_facts,
                                         const HotSwitchRuntimeCounters * counters = nullptr,
                                         const RuntimeRuleAuditSummary * rule_audit = nullptr) const;

    // Anti-flapping cooldown policy for TelemetryAuto updates (never blocks OperatorOverride).
    void set_telemetry_cooldown(const HotSwitchCooldownPolicy & policy);
    HotSwitchCooldownPolicy telemetry_cooldown() const;

    // Deadline applied to async pending writes if no safe epoch arrives.
    void set_async_pending_timeout(std::chrono::milliseconds timeout);
    std::chrono::milliseconds async_pending_timeout() const;

    // Optional wake callback invoked outside internal lock immediately after enqueueing a pending write.
    void set_wake_safe_epoch_callback(std::function<void()> cb);
    void set_wake_safe_epoch_checked_callback(std::function<bool()> cb);

    HotPathPlanSnapshot current_snapshot() const;
    void mark_instance_unavailable();
    HotSwitchStatus last_commit_status() const noexcept;
    std::uint64_t model_load_epoch() const noexcept;
    std::uint64_t safe_epoch_steps() const noexcept;
    std::uint64_t commit_count() const noexcept;

private:
    static_assert(static_cast<std::size_t>(PassId::Count) <= 64u, "PassId must fit in 64-bit mask");

    enum class PendingOpKind : std::uint8_t {
        None = 0,
        Patch = 1,
        ReleaseLocks = 2,
        Rollback = 3,
    };

    struct TelemetryCooldownMark {
        bool                                  valid               = false;
        std::uint64_t                         step                = 0u;
        std::chrono::steady_clock::time_point time{};
        std::int8_t                           last_direction      = 0; // -1 decreasing/off, +1 increasing/on, 0 neutral
        std::uint64_t                         hold_until_step     = 0u;
        bool                                  has_hold_until_time = false;
        std::chrono::steady_clock::time_point hold_until_time{};
    };

    static constexpr std::uint64_t pass_bit(PassId pid) noexcept {
        const auto idx = static_cast<std::size_t>(pid);
        return (idx < 64u) ? (std::uint64_t{1u} << idx) : 0u;
    }

    bool is_startup_pass_active_locked(PassId pid) const noexcept;
    std::string allocate_request_id_locked() const;
    void record_enqueued_request_locked(std::shared_ptr<HotSwitchRequestRecord> rec) noexcept;
    std::shared_ptr<HotSwitchRequestRecord> find_request_record_locked(std::string_view request_id) const noexcept;
    void clear_pending_locked() const noexcept;
    void publish_terminal_record_unlocked(const std::shared_ptr<HotSwitchTerminalHistory> & sink,
                                          const HotSwitchRequestRecord & rec) const;
    bool enforce_pending_deadline_locked(std::chrono::steady_clock::time_point now,
                                         std::shared_ptr<HotSwitchTerminalHistory> & out_sink,
                                         std::optional<HotSwitchRequestRecord> & out_expired_rec) const;
    HotSwitchStatus invoke_async_wake_or_abort(const std::shared_ptr<HotSwitchRequestRecord> & rec,
                                               std::function<bool()> wake_cb,
                                               std::uint64_t & out_new_version,
                                               std::vector<ConflictDiagnostic> & out_diags);
    HotSwitchStatus submit_patch_enqueue(const HotSwitchRequest & req,
                                         const ExecutionFacts & facts,
                                         TriggerSource trigger,
                                         std::chrono::milliseconds pending_timeout,
                                         std::uint64_t & out_new_version,
                                         std::string & out_request_id,
                                         std::vector<ConflictDiagnostic> & out_diags,
                                         std::shared_ptr<HotSwitchRequestRecord> & out_rec,
                                         std::function<bool()> & out_wake_cb,
                                         std::chrono::steady_clock::time_point & out_deadline);
    HotSwitchStatus release_operator_locks_enqueue(std::uint64_t model_load_epoch,
                                                   std::uint64_t expected_policy_version,
                                                   const std::vector<PassId> & target_passes,
                                                   std::chrono::milliseconds pending_timeout,
                                                   std::uint64_t & out_new_version,
                                                   std::string & out_request_id,
                                                   std::vector<ConflictDiagnostic> & out_diags,
                                                   std::shared_ptr<HotSwitchRequestRecord> & out_rec,
                                                   std::function<bool()> & out_wake_cb,
                                                   std::chrono::steady_clock::time_point & out_deadline);
    HotSwitchStatus rollback_to_startup_enqueue(std::uint64_t model_load_epoch,
                                                std::uint64_t expected_policy_version,
                                                const ExecutionFacts & facts,
                                                std::chrono::milliseconds pending_timeout,
                                                RollbackReport & out_report,
                                                std::string & out_request_id,
                                                std::vector<ConflictDiagnostic> & out_diags,
                                                std::shared_ptr<HotSwitchRequestRecord> & out_rec,
                                                std::function<bool()> & out_wake_cb,
                                                std::chrono::steady_clock::time_point & out_deadline);
    void evaluate_rollback_locked(const ExecutionFacts & facts,
                                  HotPathPlanSnapshot & out_snap,
                                  RollbackReport & out_report,
                                  std::uint64_t & out_locks_to_release_mask) const;
    HotSwitchStatus wait_for_request_terminal(const std::shared_ptr<HotSwitchRequestRecord> & rec,
                                              std::function<bool()> wake_cb,
                                              std::chrono::steady_clock::time_point deadline,
                                              std::chrono::milliseconds timeout_for_diag,
                                              std::uint64_t & out_new_version,
                                              std::vector<ConflictDiagnostic> & out_diags,
                                              RollbackReport * out_rollback_report,
                                              HotSwitchRequestRecord * out_record);
    HotPathPlanSnapshot commit_at_safe_epoch_locked(const ExecutionFacts * current_facts,
                                                    SafeEpochReadiness readiness,
                                                    std::shared_ptr<HotSwitchTerminalHistory> & out_sink,
                                                    std::optional<HotSwitchRequestRecord> & out_terminal_rec);
    bool is_telemetry_cooldown_blocked_locked(
        std::size_t pass_idx,
        std::int8_t dir,
        std::uint64_t cur_steps,
        std::chrono::steady_clock::time_point now,
        const HotSwitchCooldownPolicy & active_policy,
        std::uint64_t & out_elapsed_steps,
        std::uint64_t & out_req_steps,
        std::uint64_t & out_elapsed_ms,
        std::uint64_t & out_req_ms,
        bool & out_is_reversal) const noexcept;

    HotSwitchStatus evaluate_compiled_telemetry_patch_locked(
        const CompiledRuntimePatch & patch,
        const ExecutionFacts & facts,
        const HotSwitchCooldownPolicy & rule_cooldown,
        std::chrono::steady_clock::time_point now,
        bool & out_would_change,
        HotPathPlanSnapshot & out_next_snap,
        std::uint64_t & out_touched_mask,
        std::array<std::int8_t, static_cast<std::size_t>(PassId::Count)> & out_dirs,
        TelemetryRejectReason & out_reason) const noexcept;

    HotSwitchStatus evaluate_telemetry_patch_locked(
        const TomlDocument & patch,
        const ExecutionFacts & facts,
        const HotSwitchCooldownPolicy & rule_cooldown,
        std::chrono::steady_clock::time_point now,
        bool & out_would_change,
        HotPathPlanSnapshot & out_next_snap,
        std::uint64_t & out_touched_mask,
        std::array<std::int8_t, static_cast<std::size_t>(PassId::Count)> & out_dirs,
        std::vector<ConflictDiagnostic> & out_diags) const;

    mutable std::mutex                                                  mu_;
    mutable std::condition_variable                                     cv_;
    ExecutionPlan                                                       startup_plan_;
    std::string                                                         active_pass_set_fingerprint_;
    std::string                                                         rule_set_fingerprint_;
    HotPathPlanSnapshot                                                 current_snapshot_;
    HotPathPlanSnapshot                                                 pending_snapshot_;
    mutable PendingOpKind                                               pending_op_kind_ = PendingOpKind::None;
    mutable bool                                                        has_pending_write_ = false;
    mutable std::atomic<bool>                                           has_pending_atomic_{false};
    bool                                                                instance_available_ = true;
    mutable bool                                                        pending_requires_multi_slot_ = false;
    mutable bool                                                        pending_requires_spec_ctrl_ = false;
    mutable TriggerSource                                               pending_trigger_ = TriggerSource::OperatorOverride;
    mutable HotSwitchStatus                                             last_commit_status_ = HotSwitchStatus::Committed;
    std::uint64_t                                                       operator_locks_mask_ = 0u;
    mutable std::uint64_t                                               pending_locks_to_add_mask_ = 0u;
    mutable std::uint64_t                                               pending_locks_to_remove_mask_ = 0u;
    mutable std::uint64_t                                               pending_touched_passes_mask_ = 0u;
    mutable std::array<std::int8_t, static_cast<std::size_t>(PassId::Count)> pending_directions_{};
    mutable bool                                                        pending_rollback_has_enqueue_facts_ = false;
    mutable ExecutionFacts                                              pending_rollback_enqueue_facts_;
    mutable std::string                                                 pending_request_id_;
    mutable std::shared_ptr<HotSwitchRequestRecord>                     pending_request_rec_;
    mutable std::chrono::steady_clock::time_point                       pending_deadline_{};
    std::chrono::milliseconds                                           async_pending_timeout_ = kDefaultAsyncPendingTimeout;
    std::uint64_t                                                       next_request_seq_ = 0u;
    mutable std::atomic<std::uint64_t>                                  safe_epoch_steps_atomic_{0u};
    std::uint64_t                                                       commit_count_ = 0u;
    HotSwitchCooldownPolicy                                             cooldown_policy_{};
    std::array<TelemetryCooldownMark, static_cast<std::size_t>(PassId::Count)> telemetry_cooldown_marks_{};
    std::array<std::shared_ptr<HotSwitchRequestRecord>, kMaxRequestHistory>    request_history_ring_{};
    std::size_t                                                         request_history_head_  = 0u;
    std::size_t                                                         request_history_count_ = 0u;
    std::function<bool()>                                               wake_safe_epoch_cb_;
    std::shared_ptr<HotSwitchTerminalHistory>                           terminal_history_;
};

// Runtime integration helpers shared between serving loop and tests.
std::int32_t compute_mixed_batch_prefill_limit_from_snapshot(
    const HotPathPlanSnapshot & snap,
    std::int32_t n_batch,
    std::int32_t n_ubatch,
    std::uint32_t effective_max_ubatch,
    std::int32_t current_batch_size,
    bool has_active_decode) noexcept;

std::int32_t compute_mixed_batch_prefill_limit_from_snapshot_tighten_only(
    const HotPathPlanSnapshot & snap,
    std::int32_t n_batch,
    std::int32_t n_ubatch,
    std::uint32_t effective_max_ubatch,
    std::int32_t current_batch_size,
    bool has_active_decode) noexcept;

struct SlotSpecGateStepResult {
    int          n_draft_max      = 0;
    std::int32_t n_max_ngram      = -1;
    std::int32_t n_max_model      = -1;
    bool         gated            = false;
    bool         skipped          = false;
    bool         replay_protected = false;
};

SlotSpecGateStepResult evaluate_slot_spec_gate_for_step(
    const HotPathPlanSnapshot & snap,
    bool has_inflight_draft,
    std::uint32_t active_gen_slots,
    std::uint32_t n_expert,
    std::uint32_t n_expert_used,
    bool has_ngram,
    bool has_model_draft,
    int user_n_max,
    std::int32_t user_n_max_ngram = -1,
    std::int32_t user_n_max_model = -1) noexcept;

// Name, diagnostic formatting, JSON serialization, and lookup helpers.
const char * value_source_name(ValueSource source) noexcept;
const char * entry_mode_name(EntryMode mode) noexcept;
const char * plan_base_intent_name(PlanBaseIntent intent) noexcept;
const char * failure_scope_name(FailureScope scope) noexcept;
const char * value_intent_state_name(ValueIntentState state) noexcept;
const char * precision_tier_name(PrecisionTier tier) noexcept;
const char * plan_failure_kind_name(PlanFailureKind kind) noexcept;
const char * hot_switch_status_name(HotSwitchStatus status) noexcept;
const char * hot_switch_tri_mode_name(HotSwitchTriMode mode) noexcept;
const char * mixed_prefill_cap_mode_name(MixedPrefillCapMode mode) noexcept;
std::string format_mixed_prefill_cap_effective(const HotPathPlanSnapshot & snap);
std::string serialize_plan_view_json(const HotSwitchPlanView & view,
                                     const HotSwitchRuntimeCounters * counters = nullptr,
                                     const RuntimeRuleAuditSummary * rule_audit = nullptr);
std::string serialize_request_record_json(const HotSwitchRequestRecord & rec);
std::string format_conflict_diagnostic(const ConflictDiagnostic & diag);
const FieldProvenance * find_field_provenance(const std::vector<FieldProvenance> & provs,
                                              std::string_view qualified_key) noexcept;
bool is_pass_active(const CandidatePlan & candidate, PassId id) noexcept;
std::string canonicalize_spec_type_token(std::string_view raw);
std::string make_canonical_draft_identity_key(DraftSourceKind source_kind,
                                              std::string_view spec_strategy,
                                              std::string_view spec_kind,
                                              std::string_view model_path,
                                              std::int32_t target_device_idx);
std::string make_attempt_free_execution_key(const CandidatePlan & candidate);
std::string make_scoped_device_op_key(std::string_view op_name,
                                      std::int32_t device_idx,
                                      std::string_view stable_device_id = {});

// Stamp triple receipt identity (session_id, attempt_id, candidate_id) for an active CandidatePlan.
PostLoadLedger make_post_load_ledger_for_candidate(const CandidatePlan & candidate);

// Pure read-only execution ledger verification consuming the same facts, candidate, and post-load receipt.
ShadowLedgerAuditReport verify_post_load_ledger_shadow(
    const RequestedConfig & request,
    const ExecutionFacts & facts,
    const CandidatePlan & candidate,
    const PostLoadLedger & ledger,
    const ModelRootOwnershipLedger * model_ledger = nullptr,
    bool strict_minimum_receipt = false);

// Serialize a ShadowLedgerAuditReport to deterministic JSON for cross-entrypoint receipt auditing.
std::string serialize_shadow_ledger_audit_json(const ShadowLedgerAuditReport & report);

// Propagate active candidate's resolved KV / streaming selection onto ResolvedRuntimeConfig
// so independent config projection never clears candidate-enabled KV streaming parameters.
void apply_candidate_plan_to_runtime_config(const CandidatePlan & candidate,
                                            ResolvedRuntimeConfig & rt_cfg);

// Single-source subquota bucket accounting across allocation views and roots.
enum class SubquotaBucket : std::uint8_t {
    None = 0,
    Weights = 1,
    KvCache = 2,
    NonFullState = 3,
    Draft = 4,
    Workspace = 5,
    HostQuota = 6,
    StreamingHostBacking = 7,
};

std::map<std::uint32_t, std::uint64_t> account_bucket_incremental_views_by_pool(
    const std::vector<AllocViewTag> & views,
    SubquotaBucket target_bucket);

// Single-source pool budget resolution (H_raw / H_eff / R / C / Q / D) across all physical pools.
std::vector<PoolBudgetResult> resolve_all_pool_budgets(
    const RequestedConfig & request,
    const ExecutionFacts & facts,
    const PoolReservationLedger * reservation_ledger,
    std::vector<ConflictDiagnostic> & out_diags);

// Applies runtime OS watermark / hotplug / device-loss / overlapping-context-peak check
// directly onto a PoolReservationLedger (immediately pausing pool reservations when triggered).
WatermarkRecheckDecision apply_runtime_watermark_event_to_ledger(
    const WatermarkRecheckInput & in,
    PoolReservationLedger & ledger);

// Cross-resource staging arbitration between moe.async_pipeline and kv.streaming_qsa.
struct AsyncStreamingArbitrationResult {
    bool allowed = true;
    bool yield_async_h2d = false;
    bool streaming_minimum_exceeded = false;
    std::uint64_t streaming_staging_bytes = 0ULL;
    std::uint64_t async_h2d_staging_bytes = 0ULL;
    std::uint64_t available_pool_headroom_bytes = 0ULL;
    std::string diagnostic_code;
    std::string reason;
};

AsyncStreamingArbitrationResult arbitrate_async_pipeline_and_streaming_qsa_staging(
    const RequestedConfig & request,
    const ExecutionFacts & facts,
    const CandidatePlan & candidate,
    const std::vector<PoolBudgetResult> & pool_budgets);

} // namespace ppr

#ifdef PPR_PASS_PLANNER_RESTORE_NONE_MACRO
#undef PPR_PASS_PLANNER_RESTORE_NONE_MACRO
#pragma pop_macro("None")
#endif
