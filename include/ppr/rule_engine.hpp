#pragma once

#include "ppr/execution_facts.hpp"
#include "ppr/pass_registry.hpp"
#include "ppr/toml_config.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

// Protect enumerators named None if a translation unit previously included X11/X.h (#define None 0L).
#ifdef None
#pragma push_macro("None")
#undef None
#define PPR_RULE_ENGINE_RESTORE_NONE_MACRO 1
#endif

namespace ppr {

class HotSwitchController;
struct HotPathPlanSnapshot;
struct HotSwitchPlanView;
struct SafeEpochReadiness;
struct ConflictDiagnostic;
struct RequestedConfig;

inline constexpr std::size_t  kMaxDeclarativeRules       = 64u;
inline constexpr std::size_t  kMaxRuleNameBytes          = 128u;
inline constexpr std::size_t  kMaxRuleExprBytes          = 1024u;
inline constexpr std::size_t  kMaxRuleAstDepth           = 16u;
inline constexpr std::size_t  kMaxRuleAstNodes           = 128u;
inline constexpr std::size_t  kMaxRuleInListElements     = 32u;
inline constexpr std::int64_t kMaxRuleCooldownSteps      = 1000000;
inline constexpr std::int64_t kMaxRuleHoldMs             = 3600000;
inline constexpr std::size_t  kMaxRuntimeRuleAuditEvents = 64u;

enum class RuleStage : std::uint8_t {
    Load    = 0,
    Runtime = 1,
};

enum class RuleExprType : std::uint8_t {
    Bool    = 0,
    Int64   = 1,
    Float64 = 2,
    String  = 3,
};

enum class RuleFieldKind : std::uint8_t {
    // Static pre-load execution facts (allowed in load and runtime rules)
    FactsBackend = 0,
    FactsTopology,
    FactsEnvClass,
    FactsIsUma,
    FactsIsAdreno,
    FactsGpuCount,
    FactsPprExpertsEnabled,
    FactsModelArch,
    FactsIsMoe,
    FactsSparsityClass,
    FactsNLayerLogical,
    FactsNExpert,
    FactsNExpertUsed,
    FactsNLayerNextn,
    FactsHasNativeSparseQsa,
    FactsNParallel,
    FactsNCtxTotal,
    FactsNBatch,
    FactsNUbatch,
    FactsHasMultimodal,
    FactsVramTotalMib,
    FactsVramFreeMib,
    FactsHostRamTotalMib,
    FactsHostRamAvailMib,
    FactsOs,
    FactsUmaPlatform,
    FactsStrictExact,
    // Runtime telemetry fields (allowed only in runtime rules)
    TelemetryActiveGeneratingSlots,
    TelemetryActivePrefillSlots,
    TelemetryActiveTotalSlots,
    TelemetryQueuedTasks,
    TelemetryKvCacheUsagePct,
    TelemetrySpecAcceptRate,
    TelemetrySpecDraftSteps,
    TelemetryMixedPrefillCappedIters,
    TelemetryMaxSlotWaitAge,
    TelemetrySafeEpochStep,
};

struct RuleFieldDescriptor {
    std::string_view name;
    RuleFieldKind    kind;
    RuleExprType     type;
    bool             runtime_only;
};

enum class RuleAstOp : std::uint8_t {
    LiteralBool = 0,
    LiteralInt64,
    LiteralFloat64,
    LiteralString,
    FieldRef,
    Not,
    And,
    Or,
    Eq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    InList,
};

struct RuleAstNode {
    RuleAstOp                 op             = RuleAstOp::LiteralBool;
    RuleExprType              result_type    = RuleExprType::Bool;
    std::int32_t              lhs            = -1;
    std::int32_t              rhs            = -1;
    bool                      bool_val       = false;
    std::int64_t              int_val        = 0;
    double                    float_val      = 0.0;
    std::string               str_val;
    RuleFieldKind             field_kind     = RuleFieldKind::FactsBackend;
    RuleExprType              list_elem_type = RuleExprType::String;
    std::vector<bool>         list_bools;
    std::vector<std::int64_t> list_ints;
    std::vector<double>       list_floats;
    std::vector<std::string>  list_strings;
};

struct CompiledRuleExpr {
    std::string              source_expr;
    RuleStage                stage      = RuleStage::Load;
    std::int32_t             root_index = -1;
    std::size_t              ast_depth  = 0u;
    std::vector<RuleAstNode> nodes;

    bool valid() const noexcept {
        return root_index >= 0 && static_cast<std::size_t>(root_index) < nodes.size();
    }
};

struct RuleParamSetting {
    PassId        pass_id = PassId::MetaAuto;
    std::string   pass_name;
    std::string   key;
    TomlValue     value;
    std::string   canonical_literal;
    std::uint32_t line = 0u;
    std::uint32_t col  = 0u;
};

struct CompiledRule {
    std::string                   name;
    RuleStage                     stage          = RuleStage::Load;
    std::string                   when_expr;
    CompiledRuleExpr              compiled_expr;
    std::int64_t                  cooldown_steps = 0;
    std::int64_t                  hold_ms        = 0;
    std::vector<PassId>           enable_passes;
    std::vector<PassId>           disable_passes;
    std::vector<RuleParamSetting> set_params;
    std::string                   source_file;
    std::uint32_t                 line           = 0u;
    std::uint32_t                 col            = 0u;
    bool                          from_config_dir = false;
};

// Lightweight zero-allocation POD snapshot of runtime telemetry collected at safe epochs.
struct RuntimeTelemetrySnapshot {
    std::int64_t active_generating_slots    = 0;
    std::int64_t active_prefill_slots       = 0;
    std::int64_t active_total_slots         = 0;
    std::int64_t queued_tasks               = 0;
    double       kv_cache_usage_pct         = 0.0;
    double       spec_accept_rate           = 0.0;
    std::int64_t spec_draft_steps           = 0;
    std::int64_t mixed_prefill_capped_iters = 0;
    std::int64_t max_slot_wait_age          = 0;
    std::int64_t safe_epoch_step            = 0;
};

// Read-only static facts context supplied during load-stage and runtime-stage rule evaluation.
struct RuleFactsContext {
    const ExecutionFacts * facts        = nullptr;
    PolicyEnvClass         env_class    = PolicyEnvClass::CpuFallback;
    bool                   strict_exact = false;
};

struct RuleActionAudit {
    std::string action;
    bool        applied = false;
    std::string reason;
};

struct LoadRuleAuditRecord {
    std::string                  rule_name;
    std::string                  source_file;
    std::uint32_t                line    = 0u;
    bool                         matched = false;
    std::vector<RuleActionAudit> applied_actions;
    std::vector<RuleActionAudit> skipped_actions;
    std::string                  reason;
};

struct RuntimeRuleAuditEvent {
    std::uint64_t step               = 0u;
    std::string   rule_name;
    std::string   outcome;
    std::uint64_t new_policy_version = 0u;
    std::string   detail;
};

struct RuntimeRuleAuditSummary {
    std::size_t                        rules_loaded_count                  = 0u;
    std::size_t                        load_rules_count                    = 0u;
    std::size_t                        runtime_rules_count                 = 0u;
    std::uint64_t                      committed_policy_version            = 1u;
    std::uint64_t                      runtime_rule_evaluations            = 0u;
    std::uint64_t                      runtime_rule_triggers               = 0u;
    std::uint64_t                      runtime_rule_suppressed_by_lock     = 0u;
    std::uint64_t                      runtime_rule_suppressed_by_cooldown = 0u;
    std::uint64_t                      runtime_rule_rejected_other         = 0u;
    std::vector<RuntimeRuleAuditEvent> recent_events;
};

enum class CompiledRuntimeFieldKind : std::uint8_t {
    SpecConcurrencyGate  = 0,
    SchedMixedPrefillCap = 1,
};

enum class CompiledRuntimePatchRejection : std::uint8_t {
    None = 0,
    EmptyPatch,
    DisallowedSection,
    RequiresReloadG4ToG6,
    MixedSafepoint,
    FieldNotWhitelisted,
    InvalidValue,
    UnknownKey,
    RuntimePassToggleForbidden,
};

enum class TelemetryRejectReason : std::uint8_t {
    None = 0,
    InstanceUnavailable,
    WriteInProgress,
    SafepointNotReady,
    PassInactive,
    FieldNotWhitelisted,
    RequiresReload,
    MixedSafepoint,
    InvalidValue,
    UnknownKey,
    HardwareClampConflict,
    LockedByOperator,
    CooldownActive,
    EqualPriorityConflict,
    UnknownEvent,
    NonFiniteTelemetry,
    RuntimePassToggleForbidden,
};

enum class RuntimeRuleOutcomeCode : std::uint8_t {
    Committed = 0,
    SuppressedByLock,
    SuppressedByCooldown,
    RejectedReloadRequired,
    RejectedConflict,
    RejectedWriteInProgress,
    RejectedMixedSafepoint,
    RejectedSyntaxError,
    AbortedInstanceUnavailable,
};

struct CompiledRuntimeAction {
    CompiledRuntimeFieldKind field     = CompiledRuntimeFieldKind::SpecConcurrencyGate;
    // For SpecConcurrencyGate: 0=Off, 1=Auto, 2=On.
    // For SchedMixedPrefillCap: 0=Off, 1=Auto, 2=Explicit.
    std::uint8_t             mode_code = 0u;
    std::uint32_t            u32_val   = 0u;
    PassId                   pass_id   = PassId::SpecRuntimeControl;
};

struct CompiledRuntimePatch {
    static constexpr std::size_t kMaxActions = 4u;

    std::array<CompiledRuntimeAction, kMaxActions> actions{};
    std::uint8_t                                   action_count      = 0u;
    std::uint64_t                                  touched_pass_mask = 0u;
    bool                                           touches_whitelist = false;
    CompiledRuntimePatchRejection                  static_rejection  = CompiledRuntimePatchRejection::None;
};

const char * rule_stage_name(RuleStage stage) noexcept;
const char * rule_expr_type_name(RuleExprType type) noexcept;

// Whitelisted read-only field catalog for rule expressions.
const std::vector<RuleFieldDescriptor> & rule_field_registry();
const RuleFieldDescriptor * find_rule_field(std::string_view field_name) noexcept;

// Compile and statically type-check a strictly non-Turing-complete rule expression.
bool compile_rule_expression(std::string_view expr_text,
                             RuleStage stage,
                             const std::string & source_file,
                             std::uint32_t line,
                             std::uint32_t col,
                             CompiledRuleExpr & out_compiled,
                             std::vector<ParseDiagnostic> & out_diags);

// Compile and statically validate a parsed TOML [[rule]] block.
bool compile_toml_rule_block(const TomlRuleBlock & block,
                             const std::string & source_file,
                             CompiledRule & out_rule,
                             std::vector<ParseDiagnostic> & out_diags);

// Statically validate a CompiledRule (stage rules, expression, G0-G3 gate, cooldown gate, guard protection).
bool validate_compiled_rule_static(const CompiledRule & rule,
                                   std::vector<ParseDiagnostic> & out_diags);

// Deterministic, bounded, allocation-free expression evaluator.
bool evaluate_rule_expression(const CompiledRuleExpr & expr,
                              const RuleFactsContext & facts_ctx,
                              const RuntimeTelemetrySnapshot * telemetry = nullptr) noexcept;

// Construct a hot-switch TOML patch document representing a runtime rule's actions.
TomlDocument build_runtime_rule_patch(const CompiledRule & rule);

// Pre-compile a runtime rule's actions into a fixed-size zero-allocation POD patch.
CompiledRuntimePatch compile_runtime_rule_patch(const CompiledRule & rule);

// Evaluate all load-stage rules once in declaration order without overriding ExplicitLocks.
void evaluate_load_stage_rules(const RequestedConfig & base_request,
                               const ExecutionFacts & facts,
                               PolicyEnvClass derived_env,
                               RequestedConfig & out_effective_request,
                               std::vector<LoadRuleAuditRecord> & out_audit);

// Per-instance runtime declarative rule evaluator coupled with HotSwitchController.
class RuntimeRuleEvaluator {
public:
    using SteadyClockFn = std::function<std::chrono::steady_clock::time_point()>;

    RuntimeRuleEvaluator(std::vector<CompiledRule> all_rules,
                         PolicyEnvClass derived_env,
                         bool strict_exact);

    bool has_runtime_rules() const noexcept { return !runtime_rules_.empty(); }
    std::size_t total_rules_count() const noexcept { return total_rules_count_; }
    std::size_t load_rules_count() const noexcept { return load_rules_count_; }
    std::size_t runtime_rules_count() const noexcept { return runtime_rules_.size(); }
    const std::string & rule_set_fingerprint() const noexcept { return rule_set_fingerprint_; }

    // Optional injectable monotonic clock used for preflight and post-barrier commit timestamps.
    void set_clock_fn(SteadyClockFn fn);

    // Evaluate runtime rules at a safe epoch and commit actual transitions atomically
    // via HotSwitchController with anti-flapping hysteresis and OperatorOverride precedence.
    // Performs zero heap allocations per step across unmatched, idempotent, locked, cooldown,
    // and committing paths.
    HotPathPlanSnapshot evaluate_at_safe_epoch(
        HotSwitchController & controller,
        const ExecutionFacts & facts,
        const RuntimeTelemetrySnapshot & telemetry,
        const std::function<SafeEpochReadiness()> & prepare_safepoint = {},
        std::optional<std::chrono::steady_clock::time_point> now_override = std::nullopt);

    // Event-gated runtime rule evaluation (fails closed with zero version drift on unknown events).
    HotPathPlanSnapshot evaluate_for_event(
        std::string_view event_name,
        HotSwitchController & controller,
        const ExecutionFacts & facts,
        const RuntimeTelemetrySnapshot & telemetry,
        const std::function<SafeEpochReadiness()> & prepare_safepoint = {},
        std::optional<std::chrono::steady_clock::time_point> now_override = std::nullopt);

    // Thread-safe consistent snapshot of runtime rule counters and bounded recent events.
    RuntimeRuleAuditSummary snapshot_audit() const;

    // Single-version consistent pair snapshot of controller plan view and runtime rule audit.
    void snapshot_consistent_plan_and_audit(const HotSwitchController & controller,
                                            const ExecutionFacts & current_facts,
                                            HotSwitchPlanView & out_view,
                                            RuntimeRuleAuditSummary & out_audit) const;

private:
    struct PodRuntimeRuleAuditEvent {
        std::uint64_t          step               = 0u;
        std::uint32_t          rule_index         = 0u;
        std::uint64_t          new_policy_version = 0u;
        RuntimeRuleOutcomeCode outcome            = RuntimeRuleOutcomeCode::Committed;
        TelemetryRejectReason  reject_reason      = TelemetryRejectReason::None;
    };

    void record_event_locked(std::uint64_t step,
                             std::uint32_t rule_index,
                             RuntimeRuleOutcomeCode outcome,
                             std::uint64_t new_policy_version,
                             TelemetryRejectReason reject_reason) noexcept;
    RuntimeRuleAuditSummary snapshot_audit_impl(std::uint64_t * out_max_observed_ver) const;

    std::size_t                       total_rules_count_ = 0u;
    std::size_t                       load_rules_count_  = 0u;
    PolicyEnvClass                    derived_env_       = PolicyEnvClass::CpuFallback;
    bool                              strict_exact_      = false;
    std::vector<CompiledRule>         runtime_rules_;
    std::vector<CompiledRuntimePatch> precompiled_patches_;
    std::string                       rule_set_fingerprint_;
    SteadyClockFn                     clock_fn_;

    mutable std::mutex                eval_mu_;
    mutable std::mutex                audit_mu_;
    std::atomic<std::uint64_t>        commit_seq_{0u};
    std::uint64_t                     last_committed_policy_version_ = 1u;
    std::uint64_t                     last_observed_policy_version_  = 1u;
    std::uint64_t                     evaluations_                   = 0u;
    std::uint64_t                     triggers_                      = 0u;
    std::uint64_t                     suppressed_by_lock_            = 0u;
    std::uint64_t                     suppressed_by_cooldown_        = 0u;
    std::uint64_t                     rejected_other_                = 0u;
    std::array<PodRuntimeRuleAuditEvent, kMaxRuntimeRuleAuditEvents> event_ring_{};
    std::size_t                       event_head_                    = 0u;
    std::size_t                       event_count_                   = 0u;
};

} // namespace ppr

#ifdef PPR_RULE_ENGINE_RESTORE_NONE_MACRO
#undef PPR_RULE_ENGINE_RESTORE_NONE_MACRO
#pragma pop_macro("None")
#endif
