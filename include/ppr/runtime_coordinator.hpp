#pragma once

#include "ppr/execution_facts.hpp"
#include "ppr/kv_budget_broker.hpp"
#include "ppr/pass_planner.hpp"
#include "ppr/runtime_config.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#  define PPR_CORE_EXPORT_ATTR __attribute__((visibility("default")))
#else
#  define PPR_CORE_EXPORT_ATTR
#endif

extern "C" {
// Returns the unique process-wide runtime state instance across shared library boundaries.
PPR_CORE_EXPORT_ATTR void * ppr_process_runtime_state_v1(void) noexcept;
}

namespace ppr {

// Process-wide unique session, epoch, token, and reservation ledger accessors.
std::uint64_t allocate_process_session_id() noexcept;
std::uint64_t allocate_process_plan_epoch() noexcept;
void advance_process_plan_epoch_floor(std::uint64_t floor_epoch) noexcept;
std::uint64_t allocate_process_sample_epoch() noexcept;
std::uint64_t allocate_process_attempt_token_id() noexcept;
PoolReservationLedger & default_process_reservation_ledger() noexcept;

// Portable SHA-256 digest over a contiguous byte buffer.
std::array<std::uint8_t, 32> compute_sha256_bytes(const void * data, std::size_t len) noexcept;

// One-shot speculative startup hints bound to a single context construction attempt.
struct ContextAttemptSpecHint {
    std::uint32_t max_draft_tokens          = 0u;
    std::uint64_t draft_vram_reserve_bytes  = 0ULL;
    std::uint64_t target_vram_reserve_bytes = 0ULL;
    std::int32_t  draft_vram_device         = 0;
    int           draft_type_k              = -1;
    int           draft_type_v              = -1;
    bool          auto_yield_allowed        = false;
};

// Consolidated per-thread trial-context binding passed explicitly from planner/server into context init.
struct ContextAttemptBinding {
    std::uint64_t                 attempt_token_id           = 0u;
    const ResolvedRuntimeConfig * resolved_rt                = nullptr;
    const CandidatePlan *         active_candidate           = nullptr;
    const PhysicalPoolMap *       pool_map                   = nullptr;
    bool                          external_plan_owner        = false;
    bool                          model_weights_in_baseline  = false;
    bool                          suppress_env_experts       = false;
    std::optional<bool>           kv_pinned_scratch_override;
    ContextAttemptSpecHint        spec_hint{};
};

ContextAttemptBinding & current_thread_attempt_binding() noexcept;
void consume_thread_attempt_spec_hint() noexcept;

// RAII scope that installs a trial-context binding and optional host budget broker on the calling
// thread and unconditionally restores prior state on normal exit or exception unwind.
class ScopedContextAttemptBinding {
public:
    explicit ScopedContextAttemptBinding(
        const ContextAttemptBinding & next_binding,
        bool bind_host_broker = false,
        std::shared_ptr<PprHostBudgetBroker> host_broker = nullptr) noexcept;
    ~ScopedContextAttemptBinding() noexcept;

    ScopedContextAttemptBinding(const ScopedContextAttemptBinding &) = delete;
    ScopedContextAttemptBinding & operator=(const ScopedContextAttemptBinding &) = delete;

    std::uint64_t token_id() const noexcept { return token_id_; }

private:
    ContextAttemptBinding                prev_binding_{};
    bool                                 bound_host_broker_ = false;
    std::shared_ptr<PprHostBudgetBroker> prev_host_broker_;
    std::uint64_t                        token_id_          = 0u;
};

// Focused RAII guard for KV pinned-scratch override during context construction.
class ScopedAttemptKvPinnedScratchOverride {
public:
    explicit ScopedAttemptKvPinnedScratchOverride(std::optional<bool> next) noexcept;
    ~ScopedAttemptKvPinnedScratchOverride() noexcept;

    ScopedAttemptKvPinnedScratchOverride(const ScopedAttemptKvPinnedScratchOverride &) = delete;
    ScopedAttemptKvPinnedScratchOverride & operator=(const ScopedAttemptKvPinnedScratchOverride &) = delete;

private:
    std::optional<bool> prev_;
};

// Focused RAII guard for suppressing environment-driven expert paging during draft model load.
class ScopedAttemptSuppressEnvExperts {
public:
    explicit ScopedAttemptSuppressEnvExperts(bool suppress) noexcept;
    ~ScopedAttemptSuppressEnvExperts() noexcept;

    ScopedAttemptSuppressEnvExperts(const ScopedAttemptSuppressEnvExperts &) = delete;
    ScopedAttemptSuppressEnvExperts & operator=(const ScopedAttemptSuppressEnvExperts &) = delete;

private:
    bool prev_ = false;
};

// Shared physical-pool serial admission coordinator for multi-child router instances.
enum class RouterAdmissionStatus : std::uint8_t {
    Granted                 = 0,
    WouldBlock              = 1,
    Cancelled               = 2,
    TimedOut                = 3,
    PausedUnverifiedReclaim = 4,
    InvalidRequest          = 5,
};

struct RouterAdmissionRequest {
    std::string                child_id;
    std::uint64_t              load_epoch = 0u;
    std::vector<std::uint32_t> pool_ids; // Empty maps to conservative universal pool serialization.
    std::uint64_t              timeout_ms = 0u;
};

struct RouterAdmissionGrant {
    RouterAdmissionStatus      status    = RouterAdmissionStatus::InvalidRequest;
    std::uint64_t              ticket_id = 0u;
    std::vector<std::uint32_t> canonical_pool_ids;
    bool                       waited    = false;
    std::string                detail;
};

struct RouterPoolCommitment {
    std::uint32_t pool_id                   = 0u;
    std::uint64_t realized_bytes            = 0ULL;
    std::uint64_t unreflected_promised_bytes = 0ULL;
    std::uint64_t baseline_sample_epoch     = 0u;
};

struct RouterAdmissionSnapshot {
    std::size_t   active_lease_count          = 0u;
    std::size_t   committed_record_count      = 0u;
    std::size_t   paused_pool_count           = 0u;
    std::uint64_t admissions_granted          = 0u;
    std::uint64_t admissions_serialized_waits = 0u;
    std::uint64_t admissions_rejected_paused  = 0u;
    std::uint64_t requeue_expansions          = 0u;
    std::uint64_t unverified_reclaim_holds    = 0u;
    std::vector<std::uint32_t> paused_pools;
};

class RouterPoolAdmissionCoordinator {
public:
    static constexpr std::uint32_t kUniversalUnknownPoolId = 0xFFFFFFFFu;

    static std::vector<std::uint32_t> normalize_pool_ids(const std::vector<std::uint32_t> & raw_pool_ids);
    static bool pool_sets_overlap(const std::vector<std::uint32_t> & lhs,
                                  const std::vector<std::uint32_t> & rhs) noexcept;

    RouterAdmissionGrant acquire(const RouterAdmissionRequest & req,
                                 const std::function<bool()> & should_stop = nullptr);
    RouterAdmissionGrant try_acquire(const RouterAdmissionRequest & req);

    // Returns true when candidate_pool_ids require any pool outside the active lease's pool set.
    // Callers must clean up and re-enqueue instead of expanding pools while holding a lease.
    bool requires_requeue_for_expanded_pools(std::uint64_t ticket_id,
                                             const std::vector<std::uint32_t> & candidate_pool_ids);

    // Updates unreflected quoted commitments while the admission lease is still held.
    bool update_inflight_commitments(std::uint64_t ticket_id,
                                     const std::vector<RouterPoolCommitment> & commitments);

    // Finalizes a published load: records committed occupancy and unreflected promises deduplicated
    // by (child_id, load_epoch, pool_id), releases the admission lease, and wakes waiters.
    bool commit_published(std::uint64_t ticket_id,
                          const std::vector<RouterPoolCommitment> & commitments);

    // Aborts an active admission lease on cancel, failure, crash, or timeout.
    // Releases capacity only when release_verified is true; otherwise holds conservative occupancy
    // and pauses affected pools until confirm_external_reclaim proves resource release.
    bool abort_admission(std::uint64_t ticket_id,
                         bool release_verified,
                         const std::map<std::uint32_t, std::uint64_t> & held_bytes_by_pool = {},
                         const std::string & reason = {});

    // Releases or holds committed occupancy when a previously published child unloads, sleeps, or exits.
    void release_child_occupancy(const std::string & child_id,
                                 std::uint64_t load_epoch,
                                 bool release_verified,
                                 const std::string & reason = {});

    // Marks unreflected promises for (child_id, load_epoch) as reflected in live OS/device free memory.
    void confirm_commitments_realized(const std::string & child_id,
                                      std::uint64_t load_epoch,
                                      std::uint64_t realized_sample_epoch);

    // Lifts an unverified-reclaim hold and pool pause once external stop/free has been verified.
    bool confirm_external_reclaim(const std::string & child_id,
                                  std::uint64_t load_epoch);

    // Computes pending bytes on pool_id not yet reflected in a fresh OS/device reading taken at
    // current_sample_epoch, and deducts them conservatively via saturating subtraction.
    std::uint64_t pending_unreflected_bytes_for_pool(std::uint32_t pool_id,
                                                     std::uint64_t current_sample_epoch) const;
    std::uint64_t compute_adjusted_pool_free_bytes(std::uint32_t pool_id,
                                                   std::uint64_t observed_free_bytes,
                                                   std::uint64_t current_sample_epoch) const;

    bool is_pool_paused(std::uint32_t pool_id) const;
    RouterAdmissionSnapshot snapshot() const;

private:
    struct ActiveLease {
        std::uint64_t              ticket_id  = 0u;
        std::string                child_id;
        std::uint64_t              load_epoch = 0u;
        std::vector<std::uint32_t> pools;
    };

    struct CommitmentRecord {
        std::string   child_id;
        std::uint64_t load_epoch                 = 0u;
        std::uint32_t pool_id                    = 0u;
        std::uint64_t realized_bytes             = 0ULL;
        std::uint64_t unreflected_promised_bytes = 0ULL;
        std::uint64_t baseline_sample_epoch      = 0u;
        bool          unverified_hold            = false;
        std::string   hold_reason;
    };

    bool has_paused_conflict_locked(const std::vector<std::uint32_t> & pools,
                                    std::string & out_reason) const;
    bool has_lease_conflict_locked(const std::vector<std::uint32_t> & pools) const;
    void upsert_commitment_locked(const CommitmentRecord & rec);
    void recompute_paused_pools_locked();

    mutable std::mutex                                 mu_;
    std::condition_variable                            cv_;
    std::uint64_t                                      next_ticket_id_ = 1u;
    std::vector<ActiveLease>                           active_leases_;
    std::vector<CommitmentRecord>                      commitments_;
    std::map<std::uint32_t, std::string>               paused_pools_;
    std::uint64_t                                      admissions_granted_          = 0u;
    std::uint64_t                                      admissions_serialized_waits_ = 0u;
    std::uint64_t                                      admissions_rejected_paused_  = 0u;
    std::uint64_t                                      requeue_expansions_          = 0u;
    std::uint64_t                                      unverified_reclaim_holds_    = 0u;
};

// Pure domain policy: per-device expert cache replacement policy and residency accounting.
struct ExpertCacheRuntimePolicyInput {
    HeteroVramPolicy requested_policy         = HeteroVramPolicy::auto_select;
    std::uint64_t    resident_slots           = 0u;
    std::uint64_t    paged_slots              = 0u;
    std::uint64_t    owned_experts            = 0u;
    bool             explicitly_disabled      = false;
    bool             anti_pingpong_enabled    = true;
    std::uint32_t    consecutive_thrash_steps = 0u;
    std::uint32_t    thrash_threshold         = 4u;
};

struct ExpertCacheRuntimePolicyDecision {
    HeteroVramPolicy requested_policy        = HeteroVramPolicy::auto_select;
    HeteroVramPolicy effective_policy        = HeteroVramPolicy::lru;
    std::uint64_t    residency_numerator     = 0u;
    std::uint64_t    residency_denominator   = 0u;
    double           residency_ratio         = 1.0;
    bool             used_auto_threshold     = false;
    bool             anti_pingpong_triggered = false;
    const char *     reason                  = "explicit";
};

ExpertCacheRuntimePolicyDecision resolve_expert_cache_runtime_policy(
    const ExpertCacheRuntimePolicyInput & input) noexcept;

// Pure domain policy: speculative runtime concurrency gating, replay protection, and fair budget cap.
struct SpecRuntimeGateInput {
    HotPathPlanSnapshot hot_snapshot{};
    bool                has_inflight_draft      = false;
    bool                has_ngram               = false;
    bool                has_model_draft         = false;
    std::uint32_t       active_gen_slots        = 1u;
    std::uint32_t       n_expert                = 0u;
    std::uint32_t       n_expert_used           = 0u;
    int                 slot_n_draft_max        = 0;
    std::uint32_t       static_cap              = 0u;
    std::int32_t        adaptive_single_decision = -1;
    std::int32_t        adaptive_ngram_decision  = -1;
    std::int32_t        adaptive_model_decision  = -1;
    int                 remaining_draft_room    = 0;
    int                 remaining_new_drafters  = 1;
    bool                apply_fair_room_cap     = true;
};

struct SpecRuntimeGateDecision {
    int          effective_n_draft_max = 0;
    std::int32_t effective_n_max_ngram = -1;
    std::int32_t effective_n_max_model = -1;
    bool         chained_spec          = false;
    bool         replay_protected      = false;
    bool         gated                 = false;
    bool         skipped               = false;
    bool         room_capped           = false;
    int          consumed_draft_room   = 0;
};

SpecRuntimeGateDecision evaluate_spec_runtime_gate_policy(
    const SpecRuntimeGateInput & input) noexcept;

// Pure domain policy: Streaming QSA eviction overflow, scatter safety, slot reuse, and graph capture.
enum class StreamingQsaSentinelKind : std::uint8_t {
    NoSentinel        = 0,
    MaskF16NegInf     = 1,
    RowsI32Zero       = 2,
    RowsI32NegOne     = 3,
    ScatterDumpRowI64 = 4,
};

struct StreamingQsaStepPolicyInput {
    bool          prior_step_error           = false;
    bool          multi_slot                 = false;
    std::uint32_t cs_slots                   = 0u;
    std::uint32_t pinned_slots               = 0u;
    std::uint32_t required_distinct_pages    = 0u;
    bool          graph_capture_active       = false;
    bool          has_pending_h2d_transfer   = false;
    bool          has_inflight_scatter_write = false;
    bool          slot_reuse_pending_cancel  = false;
    bool          scatter_enabled            = true;
    bool          async_transfer_enabled     = false;
    std::uint32_t scatter_rows_needed        = 0u;
    std::uint32_t scatter_stage_cap_rows     = 0u;
    std::uint8_t  exec_mode                  = 2u; // 0=grouped, 1=compact, 2=cs_mask_direct
};

struct StreamingQsaStepPolicyDecision {
    bool                     allow_execute       = false;
    bool                     allow_graph_capture = false;
    bool                     allow_gpu_scatter   = false;
    bool                     allow_slot_reuse    = false;
    bool                     record_step_error   = false;
    bool                     overflow_detected   = false;
    StreamingQsaSentinelKind sync_sentinel       = StreamingQsaSentinelKind::NoSentinel;
    const char *             reason              = "ok";
};

StreamingQsaSentinelKind streaming_qsa_sync_sentinel_for_mode(std::uint8_t exec_mode) noexcept;

StreamingQsaStepPolicyDecision evaluate_streaming_qsa_step_policy(
    const StreamingQsaStepPolicyInput & input) noexcept;

void fill_streaming_qsa_sentinel(StreamingQsaSentinelKind kind,
                                 void * dst_data,
                                 std::size_t n_elements,
                                 std::int64_t dump_row_idx = 0) noexcept;

} // namespace ppr
