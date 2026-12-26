#pragma once

#include "ppr/execution_facts.hpp"
#include "ppr/pass_planner.hpp"
#include "ppr/pass_registry.hpp"
#include "ppr/rule_engine.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

// Protect enumerators named None if a translation unit previously included X11/X.h (#define None 0L).
#ifdef None
#pragma push_macro("None")
#undef None
#define PPR_ACTION_CONTRACTS_RESTORE_NONE_MACRO 1
#endif

namespace ppr {

enum class FieldBindingRole : std::uint8_t {
    StaticBinding         = 0,
    RuntimeActionContract = 1,
    ReadOnlyDerived       = 2,
    CompatAlias           = 3,
};

enum class ActionScope : std::uint8_t {
    Instance  = 0,
    Device    = 1,
    Pool      = 2,
    Layer     = 3,
    PageRange = 4,
    Request   = 5,
    Slot      = 6,
    Step      = 7,
};

enum class ActionLifecyclePhase : std::uint8_t {
    BuildTime   = 0,
    ModelLoad   = 1,
    ContextInit = 2,
    RuntimeStep = 3,
};

enum class RebuildScope : std::uint8_t {
    None             = 0,
    ContextG4        = 1,
    ModelG5          = 2,
    ProcessOrBuildG6 = 3,
};

enum class RuntimeControlEventKind : std::uint8_t {
    Unknown               = 0,
    InitNormalize         = 1,
    SafeEpochStep         = 2,
    RequestBoundary       = 3,
    SlotIdle              = 4,
    AsyncTransferPressure = 5,
    MemoryPressure        = 6,
    OperatorRequest       = 7,
    RollbackRequest       = 8,
};

enum class StaleInputPolicy : std::uint8_t {
    FailClosed       = 0,
    DeferToNextEpoch = 1,
    HoldCurrentState = 2,
};

enum class CommitSafepoint : std::uint8_t {
    NoneStaticOnly        = 0,
    StepBoundaryG0        = 1,
    StepDualGraphG1       = 2,
    RequestTurnBoundaryG2 = 3,
    SlotIdlePageRangeG3   = 4,
    ContextReloadG4       = 5,
    ModelReloadG5         = 6,
    BuildBoundaryG6       = 7,
};

enum ActionSourceBit : std::uint32_t {
    kActionSourceNone           = 0u,
    kActionSourceInternalAuto   = 1u << 0u,
    kActionSourceLoadRule       = 1u << 1u,
    kActionSourceRuntimeRule    = 1u << 2u,
    kActionSourceOperatorDirect = 1u << 3u,
    kActionSourceOperatorHttp   = 1u << 4u,
};

enum class ActionSource : std::uint8_t {
    InternalAuto   = 0,
    LoadRule       = 1,
    RuntimeRule    = 2,
    OperatorDirect = 3,
    OperatorHttp   = 4,
};

// Complete 8-dimension contract describing a field-bound or internal control action.
struct ActionContract {
    // 1. Identity & scope
    std::string_view        action_id;
    PassId                  pass_id                   = PassId::MetaAuto;
    std::string_view        sub_capability;
    std::string_view        qualified_field;
    ActionScope             scope                     = ActionScope::Instance;
    std::string_view        state_owner;

    // 2. Lifecycle
    ActionLifecyclePhase    determined_at             = ActionLifecyclePhase::ContextInit;
    bool                    reusable_across_context   = false;
    RebuildScope            rebuild_scope             = RebuildScope::ContextG4;
    MutabilityGranularity   legacy_g_grade            = MutabilityGranularity::G4_ContextReload;

    // 3. Trigger & inputs
    RuntimeControlEventKind trigger_event             = RuntimeControlEventKind::InitNormalize;
    std::string_view        required_verified_facts;
    StaleInputPolicy        stale_or_missing_policy   = StaleInputPolicy::FailClosed;

    // 4. Commit & impact
    CommitSafepoint         safepoint                 = CommitSafepoint::NoneStaticOnly;
    std::string_view        joint_safepoint_token;
    bool                    touches_graph             = false;
    bool                    touches_inflight_refs     = false;
    bool                    touches_queues            = false;
    bool                    touches_replay_or_rollback = false;
    bool                    requires_joint_commit     = false;

    // 5. Resources
    bool                    requires_pre_reservation  = false;
    bool                    zero_extra_alloc_required = false;
    std::string_view        shared_root_impact;
    bool                    quota_conservation_required = false;
    std::string_view        failure_release_rule;

    // 6. Source & authority
    std::uint32_t           allowed_sources_mask      = kActionSourceNone;
    bool                    external_writable_whitelist = false;
    bool                    operator_lock_overrides_auto = true;
    bool                    safety_guard_non_bypassable = true;

    // 7. Adjustment bounds
    std::string_view        domain_summary;
    std::string_view        max_step_delta;
    bool                    requires_cooldown_and_hysteresis = false;
    bool                    deferrable                = false;
    std::string_view        max_wait_policy;
    std::string_view        degrade_unit;
    std::uint32_t           priority_rank             = 100u;

    // 8. Correctness & recovery
    std::string_view        numerical_precision_impact;
    std::string_view        state_migration_or_reset_rule;
    bool                    atomic_rollback_supported = false;
    std::string_view        default_reject_reason;
    std::string_view        audit_policy;
};

// Explicit binding for every registered pass/section parameter.
struct FieldContractBinding {
    std::string_view      qualified_field;
    std::string_view      table_name;
    std::string_view      key_name;
    std::optional<PassId> pass_id;
    FieldBindingRole      role             = FieldBindingRole::StaticBinding;
    MutabilityGranularity legacy_g_grade   = MutabilityGranularity::G4_ContextReload;
    std::string_view      action_id;
    std::string_view      compat_target_or_note;
    ActionContract        contract;
};

struct LegacyRuntimeToggleMapping {
    PassId           pass_id             = PassId::SpecRuntimeControl;
    std::string_view table_name;
    std::string_view key_name;
    std::string_view qualified_field;
    std::string_view literal;
    bool             runtime_whitelisted = false;
    std::string_view effect_summary;
};

enum class TransactionSafepointStatus : std::uint8_t {
    Ok                           = 0,
    EmptyTransaction             = 1,
    ReloadRequired               = 2,
    MixedSafepoint               = 3,
    NonAtomicRollbackUnsupported = 4,
    FieldNotWhitelisted          = 5,
    SourceNotAuthorized          = 6,
};

struct TransactionSafepointVerdict {
    TransactionSafepointStatus status    = TransactionSafepointStatus::Ok;
    CommitSafepoint            safepoint = CommitSafepoint::NoneStaticOnly;
    std::string                joint_token;
    std::string                lhs_detail;
    std::string                rhs_detail;
    std::string                reason;
};

struct ActionContractCoverageReport {
    bool                     ok                           = false;
    std::size_t              pass_fields_registered       = 0u;
    std::size_t              pass_fields_bound            = 0u;
    std::size_t              section_fields_registered    = 0u;
    std::size_t              section_fields_bound         = 0u;
    std::size_t              legacy_aliases_checked       = 0u;
    std::size_t              whitelisted_runtime_fields   = 0u;
    std::size_t              passes_covered               = 0u;
    std::vector<std::string> missing_or_invalid;
};

// Mandatory async H2D dual-branch action contract state & decision structures.
struct AsyncH2dActionRequest {
    bool          request_dual_branch       = true;
    std::uint64_t staging_offset_bytes      = 0u;
    std::uint64_t staging_size_bytes        = 0u;
    bool          graph_capture_requested   = false;
    bool          mark_buffer_free_requested = false;
    bool          allow_defer               = true;
    bool          verified_safe_path_available = true;
};

struct AsyncH2dBackendState {
    bool          branch_pre_reserved       = false;
    std::uint64_t staging_capacity_bytes    = 0u;
    bool          producer_event_complete   = true;
    bool          consumer_event_complete   = true;
    bool          prev_scatter_complete     = true;
    bool          graph_capture_active      = false;
    bool          device_write_in_flight    = false;
};

enum class AsyncH2dActionOutcome : std::uint8_t {
    CommitReservedDualBranch             = 0,
    DeferPendingDeps                     = 1,
    FallbackVerifiedSafePath             = 2,
    RejectUnreservedBranch               = 3,
    RejectStagingRangeOutOfBounds        = 4,
    RejectUnsafeGraphCapture             = 5,
    RejectBufferFreeWhileDeviceWriteActive = 6,
    RejectDependencyIncomplete           = 7,
};

struct AsyncH2dActionDecision {
    AsyncH2dActionOutcome outcome = AsyncH2dActionOutcome::RejectUnreservedBranch;
    bool                  committed_dual_branch = false;
    bool                  used_safe_fallback    = false;
    std::string           reason;
};

// Mandatory elastic KV tail range transfer/reclaim action state & result structures.
struct ElasticTailRangeState {
    std::uint64_t range_id            = 0u;
    std::uint64_t range_bytes         = 0u;
    std::uint64_t owner_id            = 0u;
    std::uint64_t generation          = 1u;
    std::uint32_t active_readers      = 0u;
    std::uint32_t active_writers      = 0u;
    std::uint32_t inflight_io_count   = 0u;
    std::uint32_t pending_async_refs  = 0u;
    bool          fence_completed     = true;
    bool          old_request_ended   = true;
};

struct ElasticTailQuotaBook {
    std::uint64_t donor_quota_bytes    = 0u;
    std::uint64_t borrower_quota_bytes = 0u;
};

struct ElasticTailTransferRequest {
    std::uint64_t range_id            = 0u;
    std::uint64_t range_bytes         = 0u;
    std::uint64_t expected_owner_id   = 0u;
    std::uint64_t expected_generation = 0u;
    std::uint64_t new_owner_id        = 0u;
    bool          transfer_donor_to_borrower = true;
    bool          cancelled           = false;
};

enum class ElasticTailTransferOutcome : std::uint8_t {
    Committed                    = 0,
    CancelledNoMutation          = 1,
    RejectStaleOwnerOrGeneration = 2,
    RejectRangeSizeMismatch      = 3,
    RejectActiveReaders          = 4,
    RejectActiveWriters          = 5,
    RejectInflightIo             = 6,
    RejectPendingAsyncRefs       = 7,
    RejectFenceIncomplete        = 8,
    RejectInsufficientQuota      = 9,
};

struct ElasticTailTransferResult {
    ElasticTailTransferOutcome outcome        = ElasticTailTransferOutcome::RejectStaleOwnerOrGeneration;
    bool                       mutated        = false;
    std::uint64_t              new_owner_id   = 0u;
    std::uint64_t              new_generation = 0u;
    std::string                reason;
};

// Name helpers
const char * field_binding_role_name(FieldBindingRole role) noexcept;
const char * action_scope_name(ActionScope scope) noexcept;
const char * action_lifecycle_phase_name(ActionLifecyclePhase phase) noexcept;
const char * rebuild_scope_name(RebuildScope scope) noexcept;
const char * runtime_control_event_name(RuntimeControlEventKind ev) noexcept;
const char * commit_safepoint_name(CommitSafepoint sp) noexcept;
const char * action_source_name(ActionSource src) noexcept;

// Complete field & action contract registry (single source shared by rule_engine and hot_switch_controller).
const std::vector<FieldContractBinding> & field_contract_bindings();
const FieldContractBinding * find_field_contract(std::string_view qualified_field) noexcept;
const FieldContractBinding * find_field_contract(std::string_view table_name,
                                                 std::string_view key_name) noexcept;
const ActionContract * find_action_contract(std::string_view action_id) noexcept;
const ActionContract * find_action_contract_for_field(std::string_view qualified_field) noexcept;

bool is_runtime_whitelisted_field(std::string_view qualified_field) noexcept;
bool is_action_source_authorized(const ActionContract & contract, ActionSource source) noexcept;

// Explicit v1 runtime enable/disable lowering table (never guesses from first parameter in schema).
std::optional<LegacyRuntimeToggleMapping> lookup_legacy_runtime_toggle_mapping(PassId pid,
                                                                               bool enable) noexcept;

// Common safepoint verification across a transaction (never merges by max legacy G grade).
TransactionSafepointVerdict check_transaction_common_safepoint(
    const std::vector<const FieldContractBinding *> & fields,
    ActionSource source);

// Active writable runtime fields for HotSwitchPlanView.
std::vector<std::string> list_active_whitelisted_fields(bool spec_runtime_ctrl_active,
                                                        bool sched_slot_batching_active,
                                                        const ExecutionFacts & facts);

// Self-audit proving 100% coverage of all registered pass fields, section fields, and legacy aliases.
bool verify_action_contract_coverage(ActionContractCoverageReport & out_report);

// Immutable SHA-256 fingerprints of published pass set and compiled rule definitions.
std::string compute_active_pass_set_fingerprint(const std::vector<PassAuditRecord> & pass_audit);
std::string compute_rule_set_fingerprint(const std::vector<CompiledRule> & rules);

// Event routing and telemetry finiteness guards.
RuntimeControlEventKind classify_runtime_control_event(std::string_view event_name) noexcept;
bool has_non_finite_telemetry(const RuntimeTelemetrySnapshot & telemetry) noexcept;

// Executable action-commit protocol evaluators for async H2D and elastic KV tail.
AsyncH2dActionDecision evaluate_async_h2d_branch_action(const AsyncH2dActionRequest & req,
                                                        const AsyncH2dBackendState & state);
ElasticTailTransferResult commit_elastic_tail_transfer_action(ElasticTailRangeState & range,
                                                              ElasticTailQuotaBook & quota,
                                                              const ElasticTailTransferRequest & req);

} // namespace ppr

#ifdef PPR_ACTION_CONTRACTS_RESTORE_NONE_MACRO
#undef PPR_ACTION_CONTRACTS_RESTORE_NONE_MACRO
#pragma pop_macro("None")
#endif
