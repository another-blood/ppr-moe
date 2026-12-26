#pragma once

#include "ppr/desktop_budget.hpp"
#include "ppr/execution_facts.hpp"
#include "ppr/execution_ledger.hpp"
#include "ppr/pass_planner.hpp"
#include "ppr/pass_registry.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef None
#pragma push_macro("None")
#undef None
#define PPR_PASS_COMPOSITION_RESTORE_NONE 1
#endif

namespace ppr {

// Single versioned soft-preference entry shared by planner resolution and runtime projection.
struct PresetPreferenceEntry {
    std::string_view qualified_key;
    std::string_view literal;
    std::string_view reason;
};

const char * preset_preference_table_version() noexcept;
const std::vector<PresetPreferenceEntry> & preset_preference_table(std::string_view preset_name);
const PresetPreferenceEntry * find_preset_preference(std::string_view preset_name,
                                                     std::string_view qualified_key) noexcept;

// Normalized single-instance entry selection combining entry_mode, entry_pass, and provenance.
struct NormalizedEntrySelection {
    std::string entry_pass_id = "entry.auto";
    EntryMode   effective_mode = EntryMode::Auto;
    std::string origin = "default_auto"; // "default_auto" | "explicit_auto" | "explicit_manual" | "manual_custom_entry"
    ValueSource source = ValueSource::Default;
    bool        explicit_lock = false;
    bool        is_custom_entry = false;
    std::string original_entry_mode_literal;
    std::string original_entry_pass_literal;
};

// Bounded orchestration output produced by a qualified entry pass.
// Entry passes may declare allow/require/exclude sets and soft preferences,
// but hold no authority to grant device permissions, allocate memory, or publish plans.
struct EntryPassOutput {
    std::vector<PassId>                allowed_passes;
    std::vector<PassId>                required_passes;
    std::vector<PassId>                excluded_passes;
    std::map<std::string, std::string> soft_preferences;
    bool                               allow_auto_discovery = false;
    bool                               allow_auto_fallback  = false;
    bool                               strict_manual        = false;
    std::string                        selection_origin;
    std::string                        entry_pass_id;
    std::string                        reason;
};

using EntryPassOrchestrateFn = std::function<bool(
    const RequestedConfig & request,
    const ExecutionFacts & facts,
    EntryPassOutput & out_output,
    std::vector<ConflictDiagnostic> & out_diags)>;

struct EntryPassDescriptor {
    std::string            entry_id;
    bool                   is_builtin = false;
    bool                   is_entry_qualified = true;
    bool                   is_strict_manual = false;
    std::string            description;
    EntryPassOrchestrateFn orchestrate;
};

bool is_registered_entry_pass(std::string_view entry_pass_name) noexcept;
bool is_custom_registered_entry_pass(std::string_view entry_pass_name) noexcept;
bool find_entry_pass_descriptor(std::string_view entry_pass_name, EntryPassDescriptor & out_desc);

// Scoped RAII registration handle for isolated custom entry orchestration fixtures.
class ScopedCustomEntryRegistration {
public:
    ScopedCustomEntryRegistration() = default;
    explicit ScopedCustomEntryRegistration(EntryPassDescriptor desc, std::string * out_error = nullptr);
    ~ScopedCustomEntryRegistration();

    ScopedCustomEntryRegistration(const ScopedCustomEntryRegistration &) = delete;
    ScopedCustomEntryRegistration & operator=(const ScopedCustomEntryRegistration &) = delete;
    ScopedCustomEntryRegistration(ScopedCustomEntryRegistration && other) noexcept;
    ScopedCustomEntryRegistration & operator=(ScopedCustomEntryRegistration && other) noexcept;

    bool valid() const noexcept { return registered_; }
    const std::string & entry_id() const noexcept { return entry_id_; }

private:
    void unregister() noexcept;

    std::string entry_id_;
    bool        registered_ = false;
};

bool normalize_entry_selection(const RequestedConfig & request,
                               NormalizedEntrySelection & out_sel,
                               std::vector<ConflictDiagnostic> & out_diags);

bool invoke_entry_pass(const NormalizedEntrySelection & sel,
                       const RequestedConfig & request,
                       const ExecutionFacts & facts,
                       EntryPassOutput & out_output,
                       std::vector<ConflictDiagnostic> & out_diags);

// Explicit dependency & conflict graph representation and verification.
enum class PassEdgeKind : std::uint8_t {
    Required            = 0,
    Conditional         = 1,
    OptionalComposition = 2,
    HardConflict        = 3,
    SoftConflict        = 4,
};

enum class DependencyFailureKind : std::uint8_t {
    Ok                     = 0,
    NoProvider             = 1,
    NotCompiledInBuild     = 2,
    AbiIncompatible        = 3,
    DeviceOrOpInapplicable = 4,
    UserExcluded           = 5,
    BudgetInsufficient     = 6,
    PostLoadBindingFailed  = 7,
    CycleDetected          = 8,
    DanglingReference      = 9,
    HardConflictViolation  = 10,
    GuardOverrideForbidden = 11,
};

const char * pass_edge_kind_name(PassEdgeKind kind) noexcept;
const char * dependency_failure_kind_name(DependencyFailureKind kind) noexcept;

struct PassDependencyEdge {
    PassId       consumer = PassId::Count;
    PassId       provider = PassId::Count;
    PassEdgeKind kind = PassEdgeKind::Required;
    std::string  condition_label;
    std::string  conflict_scope;
    std::uint32_t priority = 100u;
    bool (*condition_predicate)(const ExecutionFacts &, const CandidatePlan *) = nullptr;
};

struct DependencyGraphValidationReport {
    bool                                       ok = true;
    DependencyFailureKind                      failure_kind = DependencyFailureKind::Ok;
    std::vector<PassId>                        cycle_path;
    std::vector<PassId>                        topological_order;
    std::map<PassId, std::vector<PassId>>      consumer_sources_by_provider;
    std::vector<ConflictDiagnostic>            diagnostics;
};

const std::vector<PassDependencyEdge> & builtin_pass_dependency_edges();

DependencyGraphValidationReport validate_and_expand_dependency_graph(
    const std::vector<PassDependencyEdge> & edges,
    const std::vector<PassId> & selected_passes,
    const std::vector<PassId> & excluded_passes,
    const ExecutionFacts & facts,
    const CandidatePlan * candidate_opt = nullptr);

std::vector<PassId> discover_auto_entry_candidates(
    const ExecutionFacts & facts,
    const std::vector<PassId> & excluded_passes);

// Compile-time extension and native capability provider catalog and arbitration helpers.
const char * extension_purpose_name(ExtensionPurpose p) noexcept;
const char * capability_demand_strength_name(CapabilityDemandStrength s) noexcept;
const char * capability_resolution_outcome_name(CapabilityResolutionOutcome o) noexcept;

struct CapabilityProviderDescriptor {
    std::string              provider_id;
    bool                     is_native = false;
    ExtensionPurpose         purpose = ExtensionPurpose::Base;
    std::string              target_platform; // "common" | "hip" | "cuda" | "vulkan" | "android_vulkan" | "metal"
    std::string              capability_id;
    std::uint8_t             min_abi_version = 1u;
    bool                     direct_kernel_or_shader_patch = false;
    std::vector<std::string> build_dependencies;
    std::string              description;
};

struct CapabilityDemand {
    std::string              consumer;
    std::string              capability_id;
    CapabilityDemandStrength strength = CapabilityDemandStrength::OptionalAccel;
    std::uint8_t             min_abi_version = 1u;
    bool                     is_hard_locked = false;
    std::string              locked_scope;
    bool                     has_verified_ordinary_fallback = true;
    std::optional<BackendKind> target_backend = std::nullopt;
    std::string              device_stable_id;
    std::string              op_scope;
    bool                     device_or_op_applicable = true;
    bool                     safety_precondition_met = true;
    bool                     safety_restriction_available = false;
};

const std::vector<CapabilityProviderDescriptor> & capability_provider_catalog();

AsyncTransferCapabilitySplit evaluate_async_transfer_capability_split(
    BackendKind backend,
    const ExtCaps & ext_caps,
    bool is_type_c_paged_moe,
    bool model_traits_compatible);

CapabilityResolutionRecord arbitrate_capability_demand(
    const CapabilityDemand & demand,
    const ExecutionFacts & facts,
    const ExtCaps & ext_caps);

std::vector<CapabilityResolutionRecord> evaluate_candidate_capabilities(
    const RequestedConfig & request,
    const ExecutionFacts & facts,
    const CandidatePlan & candidate,
    AsyncTransferCapabilitySplit & out_async_split,
    std::vector<ConflictDiagnostic> & out_diags);

// Single-source expert cache policy decision shared between planner and runtime config projection.
struct ExpertCachePolicyDecision {
    bool         pass_active = false;
    std::string  audit_reason;
    std::string  requested_policy = "lru";
    std::string  planned_policy = "lru";
    std::string  origin = "inactive_no_paged_pool";
    bool         locked = false;
    bool         l1l2_antipingpong = false;
    std::uint8_t hot_snapshot_code = 0u; // 0 = lru, 1 = auto, 2 = freq
};

ExpertCachePolicyDecision resolve_expert_cache_policy_decision(
    const RequestedConfig & request,
    bool is_manual_mode,
    bool paged_active,
    bool user_touched_vram_policy,
    const FieldProvenance * policy_prov,
    const FieldProvenance * antipingpong_prov);

// Offline deterministic replay bundle and tightening-only recipe round-trip verifier.
struct ReplayAttemptRecord {
    std::uint32_t                 attempt_id = 0u;
    std::string                   expected_candidate_id;
    std::string                   expected_dedup_key;
    bool                          simulate_success = true;
    PlanFailureKind               injected_failure_kind = PlanFailureKind::None;
    FailureScope                  injected_failure_scope = FailureScope::None;
    std::optional<PostLoadLedger> receipt = std::nullopt;
};

struct ReplayBundle {
    std::string                                        solver_version = "0.7.1";
    BinaryBuildIdentity                                build_identity{};
    std::string                                        preset_table_version = "v1";
    std::vector<std::pair<std::string, std::string>>   raw_config_sources;
    std::map<std::string, std::string>                 relevant_env_inputs;
    DesktopPolicyLockTable                             policy_locks{};
    RequestedConfig                                    request{};
    ExecutionFacts                                     facts{};
    std::vector<ReplayAttemptRecord>                   attempt_trace;
};

struct ReplayEvaluationResult {
    bool                     ok = true;
    bool                     deterministic_match = true;
    std::vector<std::string> candidate_ids;
    std::vector<std::string> dedup_keys;
    bool                     published = false;
    std::string              summary;
    std::vector<std::string> mismatches;
};

std::string serialize_replay_bundle_json(const ReplayBundle & bundle);

ReplayEvaluationResult evaluate_replay_bundle_deterministic(const ReplayBundle & bundle);

bool verify_recipe_roundtrip_tightening_only(const RequestedConfig & original,
                                             const RequestedConfig & reloaded,
                                             std::vector<std::string> & out_violations);

} // namespace ppr

#ifdef PPR_PASS_COMPOSITION_RESTORE_NONE
#undef PPR_PASS_COMPOSITION_RESTORE_NONE
#pragma pop_macro("None")
#endif
