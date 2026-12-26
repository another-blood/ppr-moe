#pragma once

#include "ppr/execution_facts.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Protect enumerators named None if a translation unit previously included X11/X.h (#define None 0L).
#ifdef None
#pragma push_macro("None")
#undef None
#define PPR_EXECUTION_LEDGER_RESTORE_NONE_MACRO 1
#endif

namespace ppr {

// Compile-time binary build identity anchored at build time (immune to runtime environment mutation).
struct BinaryBuildIdentity {
    std::string engine_commit;
    std::string engine_tree;
    std::string adapter_patch_sha256;
    std::string build_target;
    std::string ext_request;
    std::string ext_default_table_version;
    std::string ext_profile;
    ExtCaps     ext_caps{};
};

BinaryBuildIdentity sample_binary_build_identity();

// Explicit physical allocation root record distinguishing model-scoped and context-scoped roots.
struct AllocRootRecord {
    std::uint64_t       alloc_id = 0;
    std::uint32_t       mem_pool_id = 0;
    AllocRootScope      scope = AllocRootScope::Unspecified;
    AllocAccountingKind accounting_kind = AllocAccountingKind::ActualAllocated;
    AllocOverlapPolicy  overlap_policy = AllocOverlapPolicy::SharedReadOnly;
    std::uint64_t       capacity_bytes = 0;
    std::uint64_t       alignment_bytes = 0;
    std::uint64_t       owner_id = 0;
    std::uint64_t       generation = 0;
    std::uint64_t       sample_epoch = 0;
    bool                reflected_in_baseline = false;
    std::int32_t        owner_device_idx = -1;
    std::string         owner_stable_device_id;
    std::string         label;
    std::uint64_t       virtual_mapping_bytes = 0;
    std::optional<std::uint64_t> observed_physical_resident_bytes;
};

// Sub-view bound to a physical allocation root for bounds, alignment, overlap, and lifetime verification.
struct AllocSubViewRecord {
    std::uint64_t       root_alloc_id = 0;
    std::uint32_t       mem_pool_id = 0;
    std::uint64_t       offset_bytes = 0;
    std::uint64_t       length_bytes = 0;
    std::uint64_t       required_alignment_bytes = 0;
    std::uint64_t       expected_root_generation = 0;
    bool                exclusive_write = false;
    AllocResourceRole   resource_role = AllocResourceRole::Unspecified;
    AllocResourceKind   resource_kind = AllocResourceKind::Unspecified;
    std::string         owner_subquota;
};

// Diagnostic finding produced by pure read-only execution ledger verification.
enum class LedgerFindingSeverity : std::uint8_t {
    Info  = 0,
    Warn  = 1,
    Error = 2,
};

struct LedgerFinding {
    LedgerFindingSeverity severity = LedgerFindingSeverity::Error;
    std::string           code;
    std::string           rule_id;
    std::string           subject;
    std::string           expected;
    std::string           actual;
    std::string           detail;
};

struct RootViewAuditResult {
    bool                                    ok = true;
    std::map<std::uint32_t, std::uint64_t>  model_root_bytes_by_pool;
    std::map<std::uint32_t, std::uint64_t>  context_root_bytes_by_pool;
    std::map<std::uint32_t, std::uint64_t>  unspecified_root_bytes_by_pool;
    std::map<std::uint32_t, std::uint64_t>  incremental_new_bytes_by_pool;
    std::map<std::uint32_t, std::uint64_t>  reflected_baseline_bytes_by_pool;
    std::uint32_t                           verified_root_count = 0;
    std::uint32_t                           verified_view_count = 0;
    std::vector<LedgerFinding>              findings;
};

RootViewAuditResult verify_alloc_roots_and_views(
    const std::vector<AllocRootRecord> & roots,
    const std::vector<AllocSubViewRecord> & sub_views);

// Exact per-stable-device physical layer assignment used for both commitments and reuse proofs.
struct DeviceLayerPlacement {
    std::int32_t               device_idx = 0;
    std::string                stable_device_id;
    std::vector<std::uint32_t> resident_layer_ids;
    std::vector<std::uint32_t> paged_layer_ids;
};

// Concrete root ownership entry bound into cross-session model reuse proofs.
struct RootOwnershipBinding {
    std::uint64_t  alloc_id = 0;
    std::uint32_t  mem_pool_id = 0;
    std::uint64_t  capacity_bytes = 0;
    std::uint64_t  alignment_bytes = 0;
    std::uint64_t  owner_id = 0;
    std::uint64_t  generation = 0;
    AllocRootScope scope = AllocRootScope::ModelRoot;
};

// Concrete model identity and generation metadata captured on load and context receipts.
struct ModelIdentityReceipt {
    std::string   model_identity;
    std::uint64_t model_handle_id = 0;
    std::uint64_t model_generation = 0;
    std::string   weight_source;
    std::string   sidecar_source;
    std::string   mapping_mode; // "mmap" | "direct_read" | "copied" | "metal_shared" | "unknown"
};

// Object-bound compatibility proof required for cross-session context rebuild over a retained model.
struct ModelReuseProof {
    bool                                    proof_populated = false;
    std::uint64_t                           retained_model_handle_id = 0;
    std::uint64_t                           retained_model_generation = 0;
    std::string                             model_identity;
    std::string                             weight_source_fingerprint;
    std::string                             sidecar_source_fingerprint;
    std::string                             mapping_mode;
    std::vector<std::string>                stable_device_ids;
    std::vector<DeviceLayerPlacement>       layer_placement;
    std::vector<RootOwnershipBinding>       model_roots;
    std::string                             shared_scope; // e.g. "model_weights_only" | "model_weights_and_ple"
    std::map<std::uint32_t, std::uint64_t>  new_candidate_pool_demands;
    std::uint64_t                           target_session_id = 0;
    std::uint32_t                           target_attempt_id = 0;
    std::uint64_t                           source_published_session_id = 0;
    bool                                    from_published_context_receipt = false;
};

// Actual per-device MoE residency, slot capacity, and effective replacement policy receipt.
struct DeviceMoEReceipt {
    std::int32_t               device_idx = 0;
    std::string                stable_device_id;
    std::uint32_t              mem_pool_id = 0;
    std::vector<std::uint32_t> resident_layer_ids;
    std::vector<std::uint32_t> paged_layer_ids;
    std::uint32_t              total_slots = 0;
    std::uint32_t              resident_slots = 0;
    std::uint32_t              paged_slots = 0;
    std::uint32_t              owned_experts = 0;
    std::string                requested_vram_policy; // "auto" | "lru" | "freq"
    std::string                effective_vram_policy; // "lru" | "freq" | "2q" | "freq_2q" | "none"
    std::uint64_t              vram_residency_numerator = 0;
    std::uint64_t              vram_residency_denominator = 0;
    std::uint64_t              vram_allocated_bytes = 0;
    std::uint64_t              resident_vram_bytes = 0;
    std::uint64_t              paged_vram_bytes = 0;
};

// Extension purpose classification orthogonal to Pass class and mutability granularity.
enum class ExtensionPurpose : std::uint8_t {
    Base              = 0,
    Fix               = 1,
    Tuning            = 2,
    MixedFixAndTuning = 3,
};

enum class CapabilityDemandStrength : std::uint8_t {
    OptionalAccel     = 0,
    CandidateRequired = 1,
    SafetyGuard       = 2,
};

enum class CapabilityResolutionOutcome : std::uint8_t {
    ResolvedNative     = 0,
    ResolvedExtension  = 1,
    FallbackToOrdinary = 2,
    PruneCandidate     = 3,
    RejectHardLock     = 4,
    RejectSafetyGuard  = 5,
    NotApplicable      = 6,
};

// Structured per-demand capability resolution decision separating build-time gaps from device/op limits.
struct CapabilityResolutionRecord {
    std::string                 consumer;
    std::string                 capability_id;
    CapabilityDemandStrength    strength = CapabilityDemandStrength::OptionalAccel;
    CapabilityResolutionOutcome outcome = CapabilityResolutionOutcome::NotApplicable;
    std::string                 selected_provider;
    std::uint8_t                actual_abi_version = 0u;
    std::uint8_t                required_min_abi_version = 0u;
    std::string                 device_stable_id;
    std::string                 op_scope;
    bool                        g6_rebuild_required = false;
    std::string                 required_ext_id;
    std::string                 current_ext_profile;
    bool                        direct_patch_in_binary = false;
    std::string                 reason;
};

// Decoupled 4-way arbitration state separating backend async H2D transfer from common:sched node-skip hooks.
struct AsyncTransferCapabilitySplit {
    BackendKind  backend = BackendKind::Cpu;
    bool         has_backend_async_h2d = false;
    std::uint8_t backend_async_h2d_abi = 0u;
    bool         has_common_sched = false;
    std::uint8_t common_sched_abi = 0u;
    bool         async_h2d_eligible = false;
    bool         dual_branch_eligible = false;
    bool         dynamic_empty_branch_skip_eligible = false;
    bool         pinned_sync_eligible = false;
    std::string  merge_path = "sync_ordinary"; // "sync_ordinary" | "ordinary_ggml_add" | "sched_inplace_skip"
    std::string  reason;
};

// Per-capability actual provider, ABI version, and 4-state verification receipt.
struct CapabilityProviderReceipt {
    std::string        cap_name;
    ReceiptVerifyState state = ReceiptVerifyState::NotApplicable;
    std::string        actual_provider;
    std::uint8_t       actual_abi_version = 0;
    std::uint8_t       required_min_abi_version = 0;
    bool               critical = false;
    std::string        device_stable_id;
    std::string        detail;
};

// Shared-pool serial admission metadata stamped by multi-instance coordinators.
struct SharedPoolAdmissionReceipt {
    bool                       admitted = false;
    std::uint64_t              admission_token = 0;
    std::vector<std::uint32_t> admitted_pool_ids;
    std::uint64_t              admitted_sample_epoch = 0;
    std::string                serial_queue_id;
};

// Exact layout commitment verified with strict physical layer-ID set equality per stable device.
struct ExactLayoutCommitment {
    std::int32_t               device_idx = 0;
    std::string                stable_device_id;
    std::vector<std::uint32_t> expected_resident_layer_ids;
    std::vector<std::uint32_t> expected_paged_layer_ids;
    std::optional<std::string> expected_vram_policy;
};

// Authorized inclusive numeric range commitment with optional hard-lock bounds.
struct AuthorizedRangeCommitment {
    std::string                  field_name;
    std::string                  unit;
    std::int64_t                 min_value = 0;
    std::int64_t                 max_value = 0;
    std::string                  selector;
    std::optional<std::int64_t>  hard_lock_min;
    std::optional<std::int64_t>  hard_lock_max;
};

// Authorized finite discrete set commitment with optional hard-lock value.
struct AuthorizedSetCommitment {
    std::string                 field_name;
    std::vector<std::string>    allowed_values;
    std::string                 selector;
    std::optional<std::string>  hard_lock_value;
};

// Reserved dynamic path commitment requiring actual resource binding before opening runtime actions.
struct ReservedDynamicPathCommitment {
    std::string              path_name;
    std::vector<std::string> allowed_paths;
    bool                     requires_reserved_resources = true;
    std::string              trigger_constraint;
    std::string              expected_initial_state;
};

struct ReservedDynamicPathReceipt {
    std::string path_name;
    std::string active_path;
    bool        resources_bound = false;
    bool        action_enabled = false;
    std::string initial_state;
};

// Separation record keeping pre-load predictions distinct from post-load observations.
struct PredictionVsObservationRecord {
    std::string                 metric_name;
    std::string                 prediction_source;
    std::optional<double>       predicted_value;
    std::optional<double>       confidence_low;
    std::optional<double>       confidence_high;
    std::optional<double>       observed_value;
    std::uint64_t               observed_timestamp_ns = 0;
    bool                        observed_known = false;
    bool                        used_as_actual_receipt = false;
};

// Summary produced by the pure read-only execution ledger verifier.
struct ShadowLedgerAuditReport {
    bool                                    strict_ok = true;
    bool                                    shadow_ok = true;
    std::uint32_t                           checked_categories = 0;
    BinaryBuildIdentity                     build_identity{};
    ReceiptReuseKind                        reuse_kind = ReceiptReuseKind::FreshLoad;
    std::map<std::uint32_t, std::uint64_t>  model_root_bytes_by_pool;
    std::map<std::uint32_t, std::uint64_t>  context_root_bytes_by_pool;
    std::map<std::uint32_t, std::uint64_t>  unspecified_root_bytes_by_pool;
    std::vector<LedgerFinding>              findings;
};

// Snapshot of a tracked model-level root record and its live holder/context/async references.
struct ModelRootOwnershipSnapshot {
    std::uint64_t                           model_handle_id = 0;
    std::uint64_t                           model_generation = 0;
    std::string                             model_identity;
    std::string                             weight_source;
    std::string                             sidecar_source;
    std::string                             mapping_mode;
    std::vector<std::string>                stable_device_ids;
    std::vector<DeviceLayerPlacement>       layer_placement;
    std::vector<RootOwnershipBinding>       roots;
    std::map<std::uint32_t, std::uint64_t>  bytes_by_pool;
    std::uint64_t                           sample_epoch = 0;
    bool                                    reflected_in_baseline = false;
    bool                                    explicit_holder_active = false;
    std::string                             retention_reason;
    std::size_t                             active_context_count = 0;
    std::size_t                             async_inflight_refs = 0;
    bool                                    released = false;
    std::uint32_t                           release_count = 0;
};

// Budget transition result computing baseline-aligned remaining capacity via saturated subtraction.
struct AlignedPoolBudgetState {
    std::uint32_t mem_pool_id = 0;
    std::uint64_t authorized_incremental_bytes = 0;
    std::uint64_t new_roots_bytes = 0;
    std::uint64_t unfulfilled_commitments_bytes = 0;
    std::uint64_t remaining_bytes = 0;
    std::uint64_t sample_epoch = 0;
};

AlignedPoolBudgetState compute_aligned_pool_remaining(
    std::uint32_t mem_pool_id,
    std::uint64_t authorized_incremental_bytes,
    const std::vector<AllocRootRecord> & realized_roots,
    std::uint64_t unfulfilled_commitments_bytes,
    std::uint64_t baseline_sample_epoch) noexcept;

// Computes fits_in_cs strictly from effective per-sequence context and aligned CS capacity.
bool compute_fits_in_cs(std::uint32_t effective_n_ctx_seq,
                        std::uint32_t aligned_cs_tokens) noexcept;

// Thread-safe model-root vs context-root ownership ledger enforcing:
// - single billing for shared model roots across multiple contexts,
// - explicit model-holder retention after all contexts exit,
// - single exact budget return once all contexts, explicit holder, and async refs drain,
// - concurrent billing of old + new model generations during reload while readers remain.
class ModelRootOwnershipLedger {
public:
    ModelRootOwnershipLedger() = default;
    ~ModelRootOwnershipLedger() = default;
    ModelRootOwnershipLedger(const ModelRootOwnershipLedger &) = delete;
    ModelRootOwnershipLedger & operator=(const ModelRootOwnershipLedger &) = delete;

    bool register_model_roots(
        std::uint64_t model_handle_id,
        std::uint64_t model_generation,
        std::string model_identity,
        std::string weight_source,
        std::string sidecar_source,
        std::string mapping_mode,
        std::vector<std::string> stable_device_ids,
        std::vector<DeviceLayerPlacement> layer_placement,
        std::vector<RootOwnershipBinding> roots,
        std::uint64_t sample_epoch = 0,
        bool reflected_in_baseline = false,
        bool explicit_holder_active = true,
        std::string retention_reason = "explicit_model_holder");

    bool attach_context(std::uint64_t model_handle_id,
                        std::uint64_t model_generation,
                        std::uint64_t context_id,
                        std::uint64_t session_id);

    bool record_context_roots(std::uint64_t context_id,
                              std::uint64_t session_id,
                              std::vector<RootOwnershipBinding> context_roots);

    bool add_async_ref(std::uint64_t model_handle_id, std::uint64_t model_generation);
    bool release_async_ref(std::uint64_t model_handle_id, std::uint64_t model_generation);
    bool release_explicit_model_holder(std::uint64_t model_handle_id, std::uint64_t model_generation);

    // Destroys one context: releases only its exclusive ContextRoots and its model reference.
    // Returns true if the context existed and was released; idempotent on duplicate release.
    bool release_context(std::uint64_t context_id);

    // Aborts a failed context creation: drops only its pending ContextRoots and reference without
    // disturbing shared ModelRoots retained by neighbor contexts or an explicit holder.
    bool abort_context(std::uint64_t context_id);

    // Returns total active billed bytes on mem_pool_id across all live (unreleased) model and context roots.
    std::uint64_t active_model_root_bytes(std::uint32_t mem_pool_id, bool include_baseline_reflected = true) const;
    std::uint64_t active_context_root_bytes(std::uint32_t mem_pool_id) const;
    std::uint64_t active_total_billed_bytes(std::uint32_t mem_pool_id, bool include_baseline_reflected = true) const;
    std::size_t active_live_model_generation_count(std::uint64_t model_handle_id) const;
    std::optional<ModelRootOwnershipSnapshot> snapshot_model(
        std::uint64_t model_handle_id, std::uint64_t model_generation) const;

private:
    struct ModelKey {
        std::uint64_t handle_id = 0;
        std::uint64_t generation = 0;
        bool operator<(const ModelKey & o) const noexcept {
            return (handle_id != o.handle_id) ? (handle_id < o.handle_id) : (generation < o.generation);
        }
    };
    struct ModelEntry {
        ModelRootOwnershipSnapshot snap{};
        std::set<std::uint64_t> context_ids;
    };
    struct ContextEntry {
        std::uint64_t context_id = 0;
        std::uint64_t session_id = 0;
        ModelKey model_key{};
        bool attached_to_model = false;
        std::vector<RootOwnershipBinding> context_roots;
        std::map<std::uint32_t, std::uint64_t> bytes_by_pool;
    };

    void try_finalize_model_release_locked(ModelEntry & entry) noexcept;

    mutable std::mutex mu_;
    std::map<ModelKey, ModelEntry> models_;
    std::map<std::uint64_t, ContextEntry> contexts_;
};

// Standalone verification helpers for G4 model reuse proof, G5 reload generation,
// binding contracts, and capability receipts.
bool verify_model_reuse_proof(
    const ModelReuseProof & proof,
    bool model_reuse_compat_verified,
    std::uint64_t target_session_id,
    std::uint32_t target_attempt_id,
    const std::string & expected_model_identity,
    const std::vector<std::string> & expected_stable_device_ids,
    const std::vector<DeviceLayerPlacement> & expected_layer_placement,
    const ModelRootOwnershipLedger * model_ledger,
    const std::map<std::uint32_t, std::uint64_t> * remaining_pool_caps,
    std::vector<LedgerFinding> & out_findings);

bool verify_g5_reload_generation(
    const ModelIdentityReceipt & model_receipt,
    std::uint64_t prior_model_generation,
    const std::vector<std::uint64_t> & prior_model_root_alloc_ids,
    const std::vector<AllocViewTag> & actual_views,
    const std::vector<AllocRootRecord> & actual_roots,
    const ModelReuseProof * stale_proof,
    const ModelRootOwnershipLedger * model_ledger,
    const std::map<std::uint32_t, std::uint64_t> * pool_caps,
    std::vector<LedgerFinding> & out_findings);

bool verify_binding_contracts(
    const std::vector<ExactLayoutCommitment> & exact_commitments,
    const std::vector<DeviceMoEReceipt> & device_moe_receipts,
    const std::vector<AuthorizedRangeCommitment> & range_commitments,
    const std::map<std::string, std::int64_t> & actual_range_values,
    const std::vector<AuthorizedSetCommitment> & set_commitments,
    const std::map<std::string, std::string> & actual_set_values,
    const std::vector<ReservedDynamicPathCommitment> & dynamic_commitments,
    const std::vector<ReservedDynamicPathReceipt> & actual_dynamic_paths,
    const std::vector<PredictionVsObservationRecord> & observation_records,
    std::vector<LedgerFinding> & out_findings);

bool verify_capability_receipts(
    const std::vector<CapabilityProviderReceipt> & receipts,
    std::vector<LedgerFinding> & out_findings);

const char * ledger_finding_severity_name(LedgerFindingSeverity severity) noexcept;

} // namespace ppr

#ifdef PPR_EXECUTION_LEDGER_RESTORE_NONE_MACRO
#undef PPR_EXECUTION_LEDGER_RESTORE_NONE_MACRO
#pragma pop_macro("None")
#endif
