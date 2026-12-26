#include "ppr/runtime_coordinator.hpp"
#include "sha256_port.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <utility>

namespace ppr {
namespace {

struct ProcessRuntimeState {
    std::atomic<std::uint64_t> next_session_id{1u};
    std::atomic<std::uint64_t> next_plan_epoch{0u};
    std::atomic<std::uint64_t> next_sample_epoch{1u};
    std::atomic<std::uint64_t> next_attempt_token_id{1u};
    PoolReservationLedger      default_reservation_ledger;
};

ProcessRuntimeState & process_state() noexcept {
    return *static_cast<ProcessRuntimeState *>(ppr_process_runtime_state_v1());
}

std::uint64_t sat_add_u64(std::uint64_t a, std::uint64_t b) noexcept {
    const std::uint64_t max_v = std::numeric_limits<std::uint64_t>::max();
    return (a > max_v - b) ? max_v : (a + b);
}

std::uint64_t sat_sub_u64(std::uint64_t a, std::uint64_t b) noexcept {
    return (a > b) ? (a - b) : 0ULL;
}

thread_local ContextAttemptBinding g_thread_attempt_binding{};

} // namespace
} // namespace ppr

extern "C" void * ppr_process_runtime_state_v1(void) noexcept {
    static ppr::ProcessRuntimeState state;
    return &state;
}

namespace ppr {

std::uint64_t allocate_process_session_id() noexcept {
    return process_state().next_session_id.fetch_add(1ULL, std::memory_order_relaxed);
}

std::uint64_t allocate_process_plan_epoch() noexcept {
    constexpr std::uint64_t kMaxValid = std::numeric_limits<std::uint64_t>::max();
    auto & ep = process_state().next_plan_epoch;
    std::uint64_t cur = ep.load(std::memory_order_acquire);
    while (true) {
        if (cur >= kMaxValid - 1ULL) {
            return kMaxValid;
        }
        const std::uint64_t next = cur + 1ULL;
        if (ep.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
            return next;
        }
    }
}

void advance_process_plan_epoch_floor(std::uint64_t floor_epoch) noexcept {
    if (floor_epoch == 0ULL) {
        return;
    }
    auto & ep = process_state().next_plan_epoch;
    std::uint64_t cur = ep.load(std::memory_order_acquire);
    while (cur < floor_epoch) {
        if (ep.compare_exchange_weak(cur, floor_epoch, std::memory_order_acq_rel, std::memory_order_acquire)) {
            break;
        }
    }
}

std::uint64_t allocate_process_sample_epoch() noexcept {
    return process_state().next_sample_epoch.fetch_add(1ULL, std::memory_order_relaxed);
}

std::uint64_t allocate_process_attempt_token_id() noexcept {
    return process_state().next_attempt_token_id.fetch_add(1ULL, std::memory_order_relaxed);
}

PoolReservationLedger & default_process_reservation_ledger() noexcept {
    return process_state().default_reservation_ledger;
}

std::array<std::uint8_t, 32> compute_sha256_bytes(const void * data, std::size_t len) noexcept {
    Sha256 hasher;
    if (data != nullptr && len > 0u) {
        hasher.update(data, len);
    }
    std::array<std::uint8_t, 32> digest{};
    hasher.finish(digest.data());
    return digest;
}

ContextAttemptBinding & current_thread_attempt_binding() noexcept {
    return g_thread_attempt_binding;
}

void consume_thread_attempt_spec_hint() noexcept {
    g_thread_attempt_binding.spec_hint = ContextAttemptSpecHint{};
}

ScopedContextAttemptBinding::ScopedContextAttemptBinding(
    const ContextAttemptBinding & next_binding,
    bool bind_host_broker,
    std::shared_ptr<PprHostBudgetBroker> host_broker) noexcept
    : prev_binding_(g_thread_attempt_binding),
      bound_host_broker_(bind_host_broker),
      token_id_(allocate_process_attempt_token_id()) {
    ContextAttemptBinding installed = next_binding;
    installed.attempt_token_id = token_id_;
    g_thread_attempt_binding = installed;
    if (bound_host_broker_) {
        prev_host_broker_ = active_host_budget_broker();
        set_active_host_budget_broker_tls(std::move(host_broker));
    }
}

ScopedContextAttemptBinding::~ScopedContextAttemptBinding() noexcept {
    if (bound_host_broker_) {
        set_active_host_budget_broker_tls(std::move(prev_host_broker_));
    }
    g_thread_attempt_binding = prev_binding_;
}

ScopedAttemptKvPinnedScratchOverride::ScopedAttemptKvPinnedScratchOverride(std::optional<bool> next) noexcept
    : prev_(g_thread_attempt_binding.kv_pinned_scratch_override) {
    g_thread_attempt_binding.kv_pinned_scratch_override = next;
}

ScopedAttemptKvPinnedScratchOverride::~ScopedAttemptKvPinnedScratchOverride() noexcept {
    g_thread_attempt_binding.kv_pinned_scratch_override = prev_;
}

ScopedAttemptSuppressEnvExperts::ScopedAttemptSuppressEnvExperts(bool suppress) noexcept
    : prev_(g_thread_attempt_binding.suppress_env_experts) {
    g_thread_attempt_binding.suppress_env_experts = suppress;
}

ScopedAttemptSuppressEnvExperts::~ScopedAttemptSuppressEnvExperts() noexcept {
    g_thread_attempt_binding.suppress_env_experts = prev_;
}

std::vector<std::uint32_t> RouterPoolAdmissionCoordinator::normalize_pool_ids(
    const std::vector<std::uint32_t> & raw_pool_ids) {
    if (raw_pool_ids.empty()) {
        return { kUniversalUnknownPoolId };
    }
    std::vector<std::uint32_t> out = raw_pool_ids;
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    if (std::binary_search(out.begin(), out.end(), kUniversalUnknownPoolId)) {
        return { kUniversalUnknownPoolId };
    }
    return out;
}

bool RouterPoolAdmissionCoordinator::pool_sets_overlap(
    const std::vector<std::uint32_t> & lhs,
    const std::vector<std::uint32_t> & rhs) noexcept {
    if (lhs.empty() || rhs.empty()) {
        return true;
    }
    if ((lhs.size() == 1u && lhs[0] == kUniversalUnknownPoolId) ||
        (rhs.size() == 1u && rhs[0] == kUniversalUnknownPoolId)) {
        return true;
    }
    std::size_t i = 0u;
    std::size_t j = 0u;
    while (i < lhs.size() && j < rhs.size()) {
        if (lhs[i] == kUniversalUnknownPoolId || rhs[j] == kUniversalUnknownPoolId) {
            return true;
        }
        if (lhs[i] == rhs[j]) {
            return true;
        }
        if (lhs[i] < rhs[j]) {
            ++i;
        } else {
            ++j;
        }
    }
    return false;
}

bool RouterPoolAdmissionCoordinator::has_paused_conflict_locked(
    const std::vector<std::uint32_t> & pools,
    std::string & out_reason) const {
    if (paused_pools_.empty()) {
        return false;
    }
    const bool universal = (!pools.empty() && pools[0] == kUniversalUnknownPoolId);
    for (const auto & kv : paused_pools_) {
        if (universal || kv.first == kUniversalUnknownPoolId ||
            std::binary_search(pools.begin(), pools.end(), kv.first)) {
            out_reason = kv.second.empty()
                ? ("pool " + std::to_string(kv.first) + " paused pending verified reclaim")
                : kv.second;
            return true;
        }
    }
    return false;
}

bool RouterPoolAdmissionCoordinator::has_lease_conflict_locked(
    const std::vector<std::uint32_t> & pools) const {
    for (const auto & lease : active_leases_) {
        if (pool_sets_overlap(lease.pools, pools)) {
            return true;
        }
    }
    return false;
}

void RouterPoolAdmissionCoordinator::upsert_commitment_locked(const CommitmentRecord & rec) {
    for (auto & existing : commitments_) {
        if (existing.child_id == rec.child_id &&
            existing.load_epoch == rec.load_epoch &&
            existing.pool_id == rec.pool_id) {
            existing = rec;
            return;
        }
    }
    commitments_.push_back(rec);
}

void RouterPoolAdmissionCoordinator::recompute_paused_pools_locked() {
    paused_pools_.clear();
    for (const auto & rec : commitments_) {
        if (rec.unverified_hold) {
            paused_pools_[rec.pool_id] = rec.hold_reason.empty()
                ? ("unverified reclaim hold for child '" + rec.child_id + "'")
                : rec.hold_reason;
        }
    }
}

RouterAdmissionGrant RouterPoolAdmissionCoordinator::try_acquire(const RouterAdmissionRequest & req) {
    RouterAdmissionGrant out{};
    if (req.child_id.empty()) {
        out.status = RouterAdmissionStatus::InvalidRequest;
        out.detail = "child_id must be non-empty";
        return out;
    }
    const auto canon = normalize_pool_ids(req.pool_ids);
    std::lock_guard<std::mutex> lk(mu_);
    std::string pause_reason;
    if (has_paused_conflict_locked(canon, pause_reason)) {
        ++admissions_rejected_paused_;
        out.status = RouterAdmissionStatus::PausedUnverifiedReclaim;
        out.canonical_pool_ids = canon;
        out.detail = pause_reason;
        return out;
    }
    if (has_lease_conflict_locked(canon)) {
        out.status = RouterAdmissionStatus::WouldBlock;
        out.canonical_pool_ids = canon;
        out.detail = "overlapping shared physical pool lease is active";
        return out;
    }
    const std::uint64_t tid = next_ticket_id_++;
    active_leases_.push_back(ActiveLease{ tid, req.child_id, req.load_epoch, canon });
    ++admissions_granted_;
    out.status = RouterAdmissionStatus::Granted;
    out.ticket_id = tid;
    out.canonical_pool_ids = canon;
    out.detail = "admitted";
    return out;
}

RouterAdmissionGrant RouterPoolAdmissionCoordinator::acquire(
    const RouterAdmissionRequest & req,
    const std::function<bool()> & should_stop) {
    RouterAdmissionGrant out{};
    if (req.child_id.empty()) {
        out.status = RouterAdmissionStatus::InvalidRequest;
        out.detail = "child_id must be non-empty";
        return out;
    }
    const auto canon = normalize_pool_ids(req.pool_ids);
    const auto has_deadline = (req.timeout_ms > 0u);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(req.timeout_ms);

    std::unique_lock<std::mutex> lk(mu_);
    bool waited_any = false;
    while (true) {
        if (should_stop && should_stop()) {
            out.status = RouterAdmissionStatus::Cancelled;
            out.canonical_pool_ids = canon;
            out.waited = waited_any;
            out.detail = "cancelled while waiting for shared pool admission";
            return out;
        }
        std::string pause_reason;
        if (has_paused_conflict_locked(canon, pause_reason)) {
            ++admissions_rejected_paused_;
            out.status = RouterAdmissionStatus::PausedUnverifiedReclaim;
            out.canonical_pool_ids = canon;
            out.waited = waited_any;
            out.detail = pause_reason;
            return out;
        }
        if (!has_lease_conflict_locked(canon)) {
            const std::uint64_t tid = next_ticket_id_++;
            active_leases_.push_back(ActiveLease{ tid, req.child_id, req.load_epoch, canon });
            ++admissions_granted_;
            out.status = RouterAdmissionStatus::Granted;
            out.ticket_id = tid;
            out.canonical_pool_ids = canon;
            out.waited = waited_any;
            out.detail = waited_any ? "admitted_after_wait" : "admitted";
            return out;
        }
        if (!waited_any) {
            waited_any = true;
            ++admissions_serialized_waits_;
        }
        if (has_deadline) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                out.status = RouterAdmissionStatus::TimedOut;
                out.canonical_pool_ids = canon;
                out.waited = waited_any;
                out.detail = "timed out waiting for shared pool admission";
                return out;
            }
            const auto step_limit = should_stop
                ? std::min(deadline, now + std::chrono::milliseconds(20))
                : deadline;
            cv_.wait_until(lk, step_limit);
        } else if (should_stop) {
            cv_.wait_for(lk, std::chrono::milliseconds(20));
        } else {
            cv_.wait(lk);
        }
    }
}

bool RouterPoolAdmissionCoordinator::requires_requeue_for_expanded_pools(
    std::uint64_t ticket_id,
    const std::vector<std::uint32_t> & candidate_pool_ids) {
    if (ticket_id == 0u) {
        return true;
    }
    const auto needed = normalize_pool_ids(candidate_pool_ids);
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto & lease : active_leases_) {
        if (lease.ticket_id != ticket_id) {
            continue;
        }
        if (!lease.pools.empty() && lease.pools[0] == kUniversalUnknownPoolId) {
            return false;
        }
        if (!needed.empty() && needed[0] == kUniversalUnknownPoolId) {
            ++requeue_expansions_;
            return true;
        }
        for (const std::uint32_t pid : needed) {
            if (!std::binary_search(lease.pools.begin(), lease.pools.end(), pid)) {
                ++requeue_expansions_;
                return true;
            }
        }
        return false;
    }
    return true;
}

bool RouterPoolAdmissionCoordinator::update_inflight_commitments(
    std::uint64_t ticket_id,
    const std::vector<RouterPoolCommitment> & commitments) {
    if (ticket_id == 0u) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto & lease : active_leases_) {
        if (lease.ticket_id != ticket_id) {
            continue;
        }
        for (const auto & c : commitments) {
            CommitmentRecord rec{};
            rec.child_id = lease.child_id;
            rec.load_epoch = lease.load_epoch;
            rec.pool_id = c.pool_id;
            rec.realized_bytes = c.realized_bytes;
            rec.unreflected_promised_bytes = c.unreflected_promised_bytes;
            rec.baseline_sample_epoch = c.baseline_sample_epoch;
            rec.unverified_hold = false;
            upsert_commitment_locked(rec);
        }
        return true;
    }
    return false;
}

bool RouterPoolAdmissionCoordinator::commit_published(
    std::uint64_t ticket_id,
    const std::vector<RouterPoolCommitment> & commitments) {
    if (ticket_id == 0u) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    auto it = std::find_if(active_leases_.begin(), active_leases_.end(),
                           [&](const ActiveLease & l) { return l.ticket_id == ticket_id; });
    if (it == active_leases_.end()) {
        return false;
    }
    const ActiveLease lease = *it;
    active_leases_.erase(it);
    for (const auto & c : commitments) {
        CommitmentRecord rec{};
        rec.child_id = lease.child_id;
        rec.load_epoch = lease.load_epoch;
        rec.pool_id = c.pool_id;
        rec.realized_bytes = c.realized_bytes;
        rec.unreflected_promised_bytes = c.unreflected_promised_bytes;
        rec.baseline_sample_epoch = c.baseline_sample_epoch;
        rec.unverified_hold = false;
        upsert_commitment_locked(rec);
    }
    cv_.notify_all();
    return true;
}

bool RouterPoolAdmissionCoordinator::abort_admission(
    std::uint64_t ticket_id,
    bool release_verified,
    const std::map<std::uint32_t, std::uint64_t> & held_bytes_by_pool,
    const std::string & reason) {
    if (ticket_id == 0u) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    auto it = std::find_if(active_leases_.begin(), active_leases_.end(),
                           [&](const ActiveLease & l) { return l.ticket_id == ticket_id; });
    if (it == active_leases_.end()) {
        return false;
    }
    const ActiveLease lease = *it;
    active_leases_.erase(it);
    if (release_verified) {
        commitments_.erase(
            std::remove_if(commitments_.begin(), commitments_.end(),
                           [&](const CommitmentRecord & r) {
                               return r.child_id == lease.child_id &&
                                      (lease.load_epoch == 0u || r.load_epoch == lease.load_epoch);
                           }),
            commitments_.end());
        recompute_paused_pools_locked();
    } else {
        ++unverified_reclaim_holds_;
        const std::string hold_msg = reason.empty()
            ? ("unverified release for child '" + lease.child_id + "'")
            : reason;
        for (const std::uint32_t pid : lease.pools) {
            std::uint64_t held_b = 0ULL;
            if (const auto hit = held_bytes_by_pool.find(pid); hit != held_bytes_by_pool.end()) {
                held_b = hit->second;
            }
            bool updated = false;
            for (auto & existing : commitments_) {
                if (existing.child_id == lease.child_id &&
                    existing.load_epoch == lease.load_epoch &&
                    existing.pool_id == pid) {
                    existing.unreflected_promised_bytes = std::max(existing.unreflected_promised_bytes, held_b);
                    existing.unverified_hold = true;
                    existing.hold_reason = hold_msg;
                    updated = true;
                    break;
                }
            }
            if (!updated) {
                CommitmentRecord rec{};
                rec.child_id = lease.child_id;
                rec.load_epoch = lease.load_epoch;
                rec.pool_id = pid;
                rec.unreflected_promised_bytes = held_b;
                rec.unverified_hold = true;
                rec.hold_reason = hold_msg;
                commitments_.push_back(std::move(rec));
            }
        }
        for (const auto & kv : held_bytes_by_pool) {
            bool found = false;
            for (auto & existing : commitments_) {
                if (existing.child_id == lease.child_id &&
                    existing.load_epoch == lease.load_epoch &&
                    existing.pool_id == kv.first) {
                    existing.unreflected_promised_bytes = std::max(existing.unreflected_promised_bytes, kv.second);
                    existing.unverified_hold = true;
                    existing.hold_reason = hold_msg;
                    found = true;
                    break;
                }
            }
            if (!found) {
                CommitmentRecord rec{};
                rec.child_id = lease.child_id;
                rec.load_epoch = lease.load_epoch;
                rec.pool_id = kv.first;
                rec.unreflected_promised_bytes = kv.second;
                rec.unverified_hold = true;
                rec.hold_reason = hold_msg;
                commitments_.push_back(std::move(rec));
            }
        }
        recompute_paused_pools_locked();
    }
    cv_.notify_all();
    return true;
}

void RouterPoolAdmissionCoordinator::release_child_occupancy(
    const std::string & child_id,
    std::uint64_t load_epoch,
    bool release_verified,
    const std::string & reason) {
    if (child_id.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (release_verified) {
        commitments_.erase(
            std::remove_if(commitments_.begin(), commitments_.end(),
                           [&](const CommitmentRecord & r) {
                               return r.child_id == child_id &&
                                      (load_epoch == 0u || r.load_epoch == load_epoch);
                           }),
            commitments_.end());
        recompute_paused_pools_locked();
    } else {
        ++unverified_reclaim_holds_;
        const std::string hold_msg = reason.empty()
            ? ("unverified child occupancy release for '" + child_id + "'")
            : reason;
        bool matched_any = false;
        for (auto & r : commitments_) {
            if (r.child_id == child_id && (load_epoch == 0u || r.load_epoch == load_epoch)) {
                r.unverified_hold = true;
                r.hold_reason = hold_msg;
                matched_any = true;
            }
        }
        if (!matched_any) {
            CommitmentRecord rec{};
            rec.child_id = child_id;
            rec.load_epoch = load_epoch;
            rec.pool_id = kUniversalUnknownPoolId;
            rec.unverified_hold = true;
            rec.hold_reason = hold_msg;
            commitments_.push_back(std::move(rec));
        }
        recompute_paused_pools_locked();
    }
    cv_.notify_all();
}

void RouterPoolAdmissionCoordinator::confirm_commitments_realized(
    const std::string & child_id,
    std::uint64_t load_epoch,
    std::uint64_t realized_sample_epoch) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto & r : commitments_) {
        if (r.child_id == child_id && (load_epoch == 0u || r.load_epoch == load_epoch)) {
            r.realized_bytes = sat_add_u64(r.realized_bytes, r.unreflected_promised_bytes);
            r.unreflected_promised_bytes = 0ULL;
            if (realized_sample_epoch > r.baseline_sample_epoch) {
                r.baseline_sample_epoch = realized_sample_epoch;
            }
        }
    }
}

bool RouterPoolAdmissionCoordinator::confirm_external_reclaim(
    const std::string & child_id,
    std::uint64_t load_epoch) {
    if (child_id.empty()) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    const std::size_t before = commitments_.size();
    commitments_.erase(
        std::remove_if(commitments_.begin(), commitments_.end(),
                       [&](const CommitmentRecord & r) {
                           return r.child_id == child_id &&
                                  (load_epoch == 0u || r.load_epoch == load_epoch) &&
                                  r.unverified_hold;
                       }),
        commitments_.end());
    const bool removed = (commitments_.size() < before);
    if (removed) {
        recompute_paused_pools_locked();
        cv_.notify_all();
    }
    return removed;
}

std::uint64_t RouterPoolAdmissionCoordinator::pending_unreflected_bytes_for_pool(
    std::uint32_t pool_id,
    std::uint64_t current_sample_epoch) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::uint64_t total = 0ULL;
    for (const auto & r : commitments_) {
        if (r.pool_id != pool_id && r.pool_id != kUniversalUnknownPoolId) {
            continue;
        }
        total = sat_add_u64(total, r.unreflected_promised_bytes);
        if (r.realized_bytes > 0ULL && current_sample_epoch <= r.baseline_sample_epoch) {
            total = sat_add_u64(total, r.realized_bytes);
        }
    }
    return total;
}

std::uint64_t RouterPoolAdmissionCoordinator::compute_adjusted_pool_free_bytes(
    std::uint32_t pool_id,
    std::uint64_t observed_free_bytes,
    std::uint64_t current_sample_epoch) const {
    return sat_sub_u64(observed_free_bytes, pending_unreflected_bytes_for_pool(pool_id, current_sample_epoch));
}

bool RouterPoolAdmissionCoordinator::is_pool_paused(std::uint32_t pool_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    return paused_pools_.find(pool_id) != paused_pools_.end() ||
           paused_pools_.find(kUniversalUnknownPoolId) != paused_pools_.end();
}

RouterAdmissionSnapshot RouterPoolAdmissionCoordinator::snapshot() const {
    std::lock_guard<std::mutex> lk(mu_);
    RouterAdmissionSnapshot snap{};
    snap.active_lease_count = active_leases_.size();
    snap.committed_record_count = commitments_.size();
    snap.paused_pool_count = paused_pools_.size();
    snap.admissions_granted = admissions_granted_;
    snap.admissions_serialized_waits = admissions_serialized_waits_;
    snap.admissions_rejected_paused = admissions_rejected_paused_;
    snap.requeue_expansions = requeue_expansions_;
    snap.unverified_reclaim_holds = unverified_reclaim_holds_;
    snap.paused_pools.reserve(paused_pools_.size());
    for (const auto & kv : paused_pools_) {
        snap.paused_pools.push_back(kv.first);
    }
    return snap;
}

ExpertCacheRuntimePolicyDecision resolve_expert_cache_runtime_policy(
    const ExpertCacheRuntimePolicyInput & input) noexcept {
    ExpertCacheRuntimePolicyDecision out{};
    out.requested_policy = input.requested_policy;
    out.residency_numerator = sat_add_u64(input.resident_slots, input.paged_slots);
    out.residency_denominator = input.owned_experts;
    out.residency_ratio = (input.owned_experts > 0u)
        ? static_cast<double>(out.residency_numerator) / static_cast<double>(input.owned_experts)
        : 1.0;

    if (input.explicitly_disabled) {
        out.effective_policy = HeteroVramPolicy::lru;
        out.reason = "explicitly_disabled";
        return out;
    }

    if (input.requested_policy == HeteroVramPolicy::auto_select) {
        out.used_auto_threshold = true;
        if (out.residency_ratio >= 0.20) {
            out.effective_policy = HeteroVramPolicy::freq_2q;
            out.reason = "auto_residency_ge_20pct";
        } else {
            out.effective_policy = HeteroVramPolicy::lru;
            out.reason = "auto_residency_lt_20pct";
        }
    } else {
        out.effective_policy = input.requested_policy;
        out.reason = "explicit_policy";
    }

    if (input.anti_pingpong_enabled &&
        out.effective_policy == HeteroVramPolicy::lru &&
        input.consecutive_thrash_steps >= std::max<std::uint32_t>(1u, input.thrash_threshold) &&
        out.residency_ratio >= 0.20) {
        out.anti_pingpong_triggered = true;
    }
    return out;
}

SpecRuntimeGateDecision evaluate_spec_runtime_gate_policy(
    const SpecRuntimeGateInput & input) noexcept {
    SpecRuntimeGateDecision out{};
    out.chained_spec = (input.has_ngram && input.has_model_draft);

    int n_draft_max = std::max(0, input.slot_n_draft_max);
    std::int32_t n_max_ngram = -1;
    std::int32_t n_max_model = -1;

    if (out.chained_spec) {
        if (input.adaptive_ngram_decision == 0 && input.adaptive_model_decision == 0 && !input.has_inflight_draft) {
            n_draft_max = 0;
        } else {
            n_max_ngram = input.adaptive_ngram_decision;
            n_max_model = input.adaptive_model_decision;
            if (input.static_cap > 0u) {
                n_draft_max = std::min(n_draft_max, static_cast<int>(input.static_cap));
            }
        }
    } else {
        if (input.adaptive_single_decision == 0 && !input.has_inflight_draft) {
            n_draft_max = 0;
        } else {
            if (input.adaptive_single_decision > 0) {
                n_draft_max = std::min(n_draft_max, static_cast<int>(input.adaptive_single_decision));
            }
            if (input.static_cap > 0u) {
                n_draft_max = std::min(n_draft_max, static_cast<int>(input.static_cap));
            }
        }
    }

    const SlotSpecGateStepResult step_gate = evaluate_slot_spec_gate_for_step(
        input.hot_snapshot,
        input.has_inflight_draft,
        input.active_gen_slots,
        input.n_expert,
        input.n_expert_used,
        input.has_ngram,
        input.has_model_draft,
        n_draft_max,
        n_max_ngram,
        n_max_model);

    out.replay_protected = step_gate.replay_protected;
    out.gated = step_gate.gated;
    out.skipped = step_gate.skipped;
    if (step_gate.gated) {
        n_draft_max = step_gate.n_draft_max;
        if (out.chained_spec) {
            n_max_ngram = step_gate.n_max_ngram;
            n_max_model = step_gate.n_max_model;
        }
    }

    if (input.apply_fair_room_cap && !input.has_inflight_draft && n_draft_max > 0) {
        const int rem_slots = std::max(1, input.remaining_new_drafters);
        const int rem_room = std::max(0, input.remaining_draft_room);
        const int fair_cap = (rem_room >= rem_slots) ? (rem_room / rem_slots) : rem_room;
        if (fair_cap < n_draft_max) {
            n_draft_max = fair_cap;
            out.room_capped = true;
        }
    }

    out.effective_n_draft_max = std::max(0, n_draft_max);
    out.effective_n_max_ngram = n_max_ngram;
    out.effective_n_max_model = n_max_model;
    out.consumed_draft_room = (!input.has_inflight_draft && out.effective_n_draft_max > 0)
        ? out.effective_n_draft_max
        : 0;
    return out;
}

StreamingQsaSentinelKind streaming_qsa_sync_sentinel_for_mode(std::uint8_t exec_mode) noexcept {
    if (exec_mode == 2u) {
        return StreamingQsaSentinelKind::MaskF16NegInf;
    }
    if (exec_mode == 1u) {
        return StreamingQsaSentinelKind::RowsI32Zero;
    }
    return StreamingQsaSentinelKind::RowsI32NegOne;
}

StreamingQsaStepPolicyDecision evaluate_streaming_qsa_step_policy(
    const StreamingQsaStepPolicyInput & input) noexcept {
    StreamingQsaStepPolicyDecision out{};
    out.sync_sentinel = streaming_qsa_sync_sentinel_for_mode(input.exec_mode);

    const bool inflight_busy =
        input.has_pending_h2d_transfer ||
        input.has_inflight_scatter_write ||
        input.slot_reuse_pending_cancel;

    out.allow_slot_reuse = !inflight_busy && !input.prior_step_error;
    out.allow_graph_capture =
        !input.prior_step_error &&
        !input.has_pending_h2d_transfer &&
        !input.has_inflight_scatter_write;

    if (input.prior_step_error) {
        out.allow_execute = false;
        out.record_step_error = true;
        out.reason = "prior_step_error";
        return out;
    }

    if (input.graph_capture_active && !out.allow_graph_capture) {
        out.allow_execute = false;
        out.record_step_error = true;
        out.reason = "unsafe_graph_capture_with_pending_transfer_or_scatter";
        return out;
    }

    if (input.cs_slots == 0u ||
        input.required_distinct_pages > input.cs_slots ||
        (input.pinned_slots >= input.cs_slots && input.required_distinct_pages > input.pinned_slots)) {
        out.allow_execute = false;
        out.overflow_detected = true;
        out.record_step_error = true;
        out.reason = "cs_slot_pool_overflow";
        return out;
    }

    out.allow_execute = true;
    out.sync_sentinel = StreamingQsaSentinelKind::NoSentinel;
    out.allow_gpu_scatter =
        input.scatter_enabled &&
        !input.has_inflight_scatter_write &&
        (input.scatter_rows_needed <= input.scatter_stage_cap_rows);
    out.reason = out.allow_gpu_scatter ? "execute_with_gpu_scatter" : "execute_direct_upload";
    return out;
}

void fill_streaming_qsa_sentinel(StreamingQsaSentinelKind kind,
                                 void * dst_data,
                                 std::size_t n_elements,
                                 std::int64_t dump_row_idx) noexcept {
    if (dst_data == nullptr || n_elements == 0u || kind == StreamingQsaSentinelKind::NoSentinel) {
        return;
    }
    switch (kind) {
        case StreamingQsaSentinelKind::MaskF16NegInf: {
            auto * out_f16 = static_cast<std::uint16_t *>(dst_data);
            std::fill_n(out_f16, n_elements, static_cast<std::uint16_t>(0xFC00u));
            break;
        }
        case StreamingQsaSentinelKind::RowsI32Zero: {
            auto * out_i32 = static_cast<std::int32_t *>(dst_data);
            std::fill_n(out_i32, n_elements, static_cast<std::int32_t>(0));
            break;
        }
        case StreamingQsaSentinelKind::RowsI32NegOne: {
            auto * out_i32 = static_cast<std::int32_t *>(dst_data);
            std::fill_n(out_i32, n_elements, static_cast<std::int32_t>(-1));
            break;
        }
        case StreamingQsaSentinelKind::ScatterDumpRowI64: {
            auto * out_i64 = static_cast<std::int64_t *>(dst_data);
            std::fill_n(out_i64, n_elements, dump_row_idx);
            break;
        }
        case StreamingQsaSentinelKind::NoSentinel:
            break;
    }
}

} // namespace ppr
