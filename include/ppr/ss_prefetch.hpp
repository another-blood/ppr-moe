#pragma once

#include "ppr/expert_source.hpp"
#include "ppr/linear_predictor.hpp"
#include "ppr/router_signal.hpp"
#include "ppr/runtime_config.hpp"
#include "ppr/slot_pool.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ppr {

// Environment-driven prefetch routing policy (zero-rework seam across Type A/B/C & CPU).
enum class EnvPrefetchPolicy : std::uint8_t {
    disabled = 0,          // Type A (all-resident) or predictor not configured
    ss_to_host_hs = 1,     // Type C / Type B with Host HS SlotPool
    ss_to_unified_cs = 2,  // Tight Type B UMA without Host HS (UnifiedCsTarget)
    legacy_cpu_cs = 3,     // Tight CPU-only SlotPool path
};

const char * env_prefetch_policy_name(EnvPrefetchPolicy policy) noexcept;

EnvPrefetchPolicy select_env_prefetch_policy(bool all_strong_uma,
                                             bool has_host_hs,
                                             bool all_resident) noexcept;

// Target-pool lease returned by PrefetchTarget::try_acquire_cold_slot().
struct PrefetchTargetLease {
    SlotPool::PrefetchLease hs_lease;
    std::size_t ring_slot = SIZE_MAX;
    std::array<unsigned char *, 3> dest_ptrs{nullptr, nullptr, nullptr};
    std::size_t phys_layer = 0;
    std::size_t expert = 0;

    bool valid() const noexcept { return hs_lease.valid() || ring_slot != SIZE_MAX; }
    explicit operator bool() const noexcept { return valid(); }
};

// Abstract cold-slot target for SS -> target speculative prefetch.
// Targets: HostHsSlotPoolTarget, BypassPrefetchRingTarget, and UnifiedCsTarget.
class PrefetchTarget {
public:
    virtual ~PrefetchTarget() = default;
    virtual const char * name() const noexcept = 0;
    virtual bool is_resident_or_inflight(std::size_t phys_layer, std::size_t expert) const = 0;
    virtual PrefetchTargetLease try_acquire_cold_slot(std::size_t phys_layer, std::size_t expert) = 0;
    virtual void commit(PrefetchTargetLease & lease) noexcept = 0;
    virtual void abort(PrefetchTargetLease & lease) noexcept = 0;
    virtual std::size_t cold_budget_slots(std::size_t phys_layer) const noexcept = 0;
    virtual std::uint64_t timely_hits() const noexcept = 0;
    virtual std::uint64_t late_adopted() const noexcept = 0;
};

// Dedicated small bypass ring buffer (4-8 slots) for speculative SS -> HS prefetch.
// Completely decouples speculative P2 writes from demand Host HS SlotPool so P2 NEVER
// evicts any demand Warm or demand Cold slot. Consumed hits are promoted to demand HS
// only on real P0 hits; unconsumed speculative slots rotate cleanly inside the ring.
class BypassPrefetchRing {
public:
    BypassPrefetchRing(const ExpertSource & source, std::size_t n_slots = 8);
    ~BypassPrefetchRing() = default;

    BypassPrefetchRing(const BypassPrefetchRing &) = delete;
    BypassPrefetchRing & operator=(const BypassPrefetchRing &) = delete;

    bool contains_or_inflight(std::size_t phys_layer, std::size_t expert) const noexcept;
    bool try_acquire(std::size_t phys_layer,
                     std::size_t expert,
                     std::size_t & out_slot,
                     std::array<unsigned char *, 3> & out_ptrs) noexcept;
    void commit(std::size_t slot) noexcept;
    void abort(std::size_t slot) noexcept;

    // Attempts to consume (phys_layer, expert) from the ring into dst_ptrs[0..2].
    // If wait_if_inflight is true and P2 is currently reading this exact expert, waits
    // for P2 to commit/abort (late adoption, zero duplicate I/O). On hit, recycles the
    // ring slot immediately and sets out_was_late accordingly.
    bool try_consume(std::size_t phys_layer,
                     std::size_t expert,
                     bool wait_if_inflight,
                     const std::array<unsigned char *, 3> & dst_ptrs,
                     const std::array<std::size_t, 3> & expected_role_bytes,
                     bool & out_was_late) noexcept;

    std::size_t capacity_slots() const noexcept { return slots_.size(); }
    std::size_t total_bytes() const noexcept { return total_bytes_; }
    std::uint64_t timely_hits() const noexcept { return timely_hits_.load(std::memory_order_relaxed); }
    std::uint64_t late_adopted() const noexcept { return late_adopted_.load(std::memory_order_relaxed); }
    std::uint64_t ring_rotations() const noexcept { return ring_rotations_.load(std::memory_order_relaxed); }

private:
    struct Slot {
        enum class State : std::uint8_t { free = 0, reading = 1, ready = 2 };
        State state = State::free;
        std::size_t phys_layer = SIZE_MAX;
        std::size_t expert = 0;
        std::uint64_t seq = 0;
        std::uint32_t busy_readers = 0;
        unsigned char * base = nullptr;
        std::array<unsigned char *, 3> role_ptrs{nullptr, nullptr, nullptr};
        std::array<std::size_t, 3> role_bytes{0, 0, 0};
    };

    const ExpertSource * source_ = nullptr;
    std::size_t page_size_ = 4096;
    std::size_t slot_stride_ = 0;
    std::size_t total_bytes_ = 0;
    std::shared_ptr<AllocationLedger> ledger_;
    AllocationLedger::Allocation storage_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::uint64_t seq_ = 0;
    std::vector<Slot> slots_;
    std::atomic<std::uint64_t> timely_hits_{0};
    std::atomic<std::uint64_t> late_adopted_{0};
    std::atomic<std::uint64_t> ring_rotations_{0};
};

// Zero-eviction PrefetchTarget backed by BypassPrefetchRing (checks hs_pool for residency
// dedup, writes exclusively into BypassPrefetchRing).
class BypassPrefetchRingTarget final : public PrefetchTarget {
public:
    BypassPrefetchRingTarget(SlotPool & hs_pool, BypassPrefetchRing & ring) noexcept
        : hs_pool_(hs_pool), ring_(ring) {}

    const char * name() const noexcept override { return "bypass_prefetch_ring"; }
    bool is_resident_or_inflight(std::size_t phys_layer, std::size_t expert) const override;
    PrefetchTargetLease try_acquire_cold_slot(std::size_t phys_layer, std::size_t expert) override;
    void commit(PrefetchTargetLease & lease) noexcept override;
    void abort(PrefetchTargetLease & lease) noexcept override;
    std::size_t cold_budget_slots(std::size_t phys_layer) const noexcept override;
    std::uint64_t timely_hits() const noexcept override;
    std::uint64_t late_adopted() const noexcept override;

private:
    SlotPool & hs_pool_;
    BypassPrefetchRing & ring_;
};

// PrefetchTarget for tight Type B UMA (host_hs == 0): deduplicates against
// unified CS residency via a thread-safe atomic predicate and stages speculative SS reads
// into a strictly bounded zero-eviction BypassPrefetchRing in unified memory.
class UnifiedCsTarget final : public PrefetchTarget {
public:
    using IsInUnifiedCsFn = std::function<bool(std::size_t phys_layer, std::size_t expert)>;

    UnifiedCsTarget(IsInUnifiedCsFn is_in_unified_cs, BypassPrefetchRing & ring) noexcept
        : is_in_unified_cs_(std::move(is_in_unified_cs)), ring_(ring) {}

    const char * name() const noexcept override { return "unified_cs_target"; }
    bool is_resident_or_inflight(std::size_t phys_layer, std::size_t expert) const override;
    PrefetchTargetLease try_acquire_cold_slot(std::size_t phys_layer, std::size_t expert) override;
    void commit(PrefetchTargetLease & lease) noexcept override;
    void abort(PrefetchTargetLease & lease) noexcept override;
    std::size_t cold_budget_slots(std::size_t phys_layer) const noexcept override;
    std::uint64_t timely_hits() const noexcept override;
    std::uint64_t late_adopted() const noexcept override;

private:
    IsInUnifiedCsFn is_in_unified_cs_;
    BypassPrefetchRing & ring_;
};

// PrefetchTarget backed by Host HS SlotPool (Cold/Probation only; never evicts Warm/demand).
class HostHsSlotPoolTarget final : public PrefetchTarget {
public:
    explicit HostHsSlotPoolTarget(SlotPool & pool) noexcept : pool_(pool) {}

    const char * name() const noexcept override { return "host_hs_slot_pool"; }
    bool is_resident_or_inflight(std::size_t phys_layer, std::size_t expert) const override;
    PrefetchTargetLease try_acquire_cold_slot(std::size_t phys_layer, std::size_t expert) override;
    void commit(PrefetchTargetLease & lease) noexcept override;
    void abort(PrefetchTargetLease & lease) noexcept override;
    std::size_t cold_budget_slots(std::size_t phys_layer) const noexcept override;
    std::uint64_t timely_hits() const noexcept override;
    std::uint64_t late_adopted() const noexcept override;

private:
    SlotPool & pool_;
};

// Cross-platform storage I/O priority & capabilities abstraction (§4 of SS_TO_HS_PREDICTOR_DESIGN).
enum class IoPriority : std::uint8_t {
    p0_demand = 0,
    p2_prefetch = 1,
};

struct StorageIoCapabilities {
    const char * backend_name = "unknown";
    bool supports_async_queue = false;
    bool supports_kernel_cancel = false;
    bool supports_direct_io = false;
    bool supports_os_io_priority = false;
    std::size_t alignment_bytes = 4096;
};

class StorageIoBackend {
public:
    virtual ~StorageIoBackend() = default;
    virtual StorageIoCapabilities capabilities() const noexcept = 0;
    virtual void configure_worker_thread(IoPriority priority) noexcept = 0;
    // Reads all active roles of (phys_layer, expert) into dst_ptrs[0..2] using worker_idx's
    // thread-private ring / aligned bounce buffer. Returns true on verified read completion.
    virtual bool read_expert_roles(std::size_t worker_idx,
                                   const ExpertSource & source,
                                   std::size_t phys_layer,
                                   std::size_t expert,
                                   const std::array<unsigned char *, 3> & dst_ptrs,
                                   bool use_direct,
                                   IoPriority priority,
                                   std::size_t & out_bytes) noexcept = 0;
};

// Creates the best available StorageIoBackend for this runtime (LinuxIoUringBackend when
// requested != pread and io_uring is supported, otherwise PosixPreadPoolBackend).
std::unique_ptr<StorageIoBackend> create_storage_io_backend(const ExpertSource & source,
                                                            IoEngine requested_engine,
                                                            std::size_t n_workers);

struct SsPrefetchRequest {
    static constexpr std::size_t kMaxOwnerStreams = 16;

    std::uint64_t token_gen = 0;
    std::size_t target_virt_layer = 0;
    std::size_t phys_layer = 0;
    std::size_t expert = 0;
    std::size_t expert_bytes = 0;
    float confidence = 0.0f;
    std::array<std::int32_t, kMaxOwnerStreams> owner_seqs{};
    std::uint8_t n_owners = 0;
    bool owners_overflow = false;

    void add_owner(std::int32_t seq_id) noexcept {
        for (std::uint8_t i = 0; i < n_owners; ++i) {
            if (owner_seqs[i] == seq_id) {
                return;
            }
        }
        if (n_owners < kMaxOwnerStreams) {
            owner_seqs[n_owners++] = seq_id;
        } else {
            owners_overflow = true;
        }
    }
};

struct SsPrefetchWorkerStats {
    std::uint64_t enqueued = 0;
    std::uint64_t completed = 0;
    std::uint64_t failed = 0;
    std::uint64_t dropped_stale = 0;
    std::uint64_t skipped_resident = 0;
    std::uint64_t skipped_budget = 0;
    std::uint64_t p0_yields = 0;
    std::uint64_t bytes_read = 0;
};

// Dedicated low-priority P2 SS -> Target prefetch worker implementing the zero-deadlock
// "finish already-started expert / yield unstarted" protocol:
// - Never acquires a PrefetchTargetLease while p0_active_io > 0 (yields in queue).
// - Once a PrefetchTargetLease is acquired, reads all active roles without waiting on P0
//   and immediately commits or aborts to release the lease.
class SsPrefetchWorker {
public:
    SsPrefetchWorker(std::shared_ptr<const ExpertSource> source,
                     PrefetchTarget & target,
                     std::unique_ptr<StorageIoBackend> io_backend,
                     const std::atomic<std::uint32_t> * p0_active_io,
                     const std::atomic<std::int64_t> * current_virt_layer,
                     const std::atomic<std::uint64_t> * current_token_gen,
                     std::size_t n_threads,
                     std::size_t max_inflight_bytes,
                     bool use_direct_io);
    ~SsPrefetchWorker();

    SsPrefetchWorker(const SsPrefetchWorker &) = delete;
    SsPrefetchWorker & operator=(const SsPrefetchWorker &) = delete;

    void enqueue(const SsPrefetchRequest & req);
    void notify_p0_idle() noexcept;
    void flush_queue() noexcept;
    std::size_t cancel_streams(const std::int32_t * seq_ids, std::size_t count) noexcept;
    std::size_t queued_count() const noexcept;
    void stop() noexcept;

    StorageIoCapabilities io_capabilities() const noexcept { return io_backend_->capabilities(); }
    SsPrefetchWorkerStats stats() const noexcept;

private:
    void worker_loop(std::size_t worker_idx) noexcept;

    std::shared_ptr<const ExpertSource> source_;
    PrefetchTarget & target_;
    std::unique_ptr<StorageIoBackend> io_backend_;
    const std::atomic<std::uint32_t> * p0_active_io_ = nullptr;
    const std::atomic<std::int64_t> * current_virt_layer_ = nullptr;
    const std::atomic<std::uint64_t> * current_token_gen_ = nullptr;
    std::size_t n_threads_ = 1;
    std::size_t max_inflight_bytes_ = 24ULL * 1024ULL * 1024ULL;
    bool use_direct_io_ = false;
    static constexpr std::size_t kMaxQueueDepth = 32;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<SsPrefetchRequest> queue_;
    bool stop_ = false;
    std::atomic<std::size_t> inflight_bytes_{0};
    std::vector<std::thread> threads_;

    std::atomic<std::uint64_t> enqueued_{0};
    std::atomic<std::uint64_t> completed_{0};
    std::atomic<std::uint64_t> failed_{0};
    std::atomic<std::uint64_t> dropped_stale_{0};
    std::atomic<std::uint64_t> skipped_resident_{0};
    std::atomic<std::uint64_t> skipped_budget_{0};
    std::atomic<std::uint64_t> p0_yields_{0};
    std::atomic<std::uint64_t> bytes_read_{0};
};

struct SsPrefetchConfig {
    std::string weights_path;
    double tau = 0.80;
    std::size_t max_per_layer = 2;
    LinearPredictorGateMode gate_mode = LinearPredictorGateMode::auto_gate;
    std::size_t max_inflight_mib = 24;
    std::size_t worker_threads = 0; // 0 = auto (1)
    IoEngine io_engine = IoEngine::auto_select;
    bool use_direct_io = false;
    // Optional gate overrides (0 / negative = use PrefetchGateConfig::hetero_defaults)
    std::size_t eval_steps = 0;
    double min_hit_rate = -1.0;
    double min_io_share = -1.0;
    double window_ratio = -1.0;
    std::size_t min_ctx = 0;
};

struct SsPrefetchStats {
    bool enabled = false;
    EnvPrefetchPolicy policy = EnvPrefetchPolicy::disabled;
    std::string io_backend = "none";
    std::uint32_t distance = 0;
    double tau = 0.0;
    std::size_t max_per_layer = 0;
    std::uint64_t submitted = 0;
    std::uint64_t completed = 0;
    std::uint64_t failed = 0;
    std::uint64_t skipped_budget = 0;
    std::uint64_t timely_hits = 0;
    std::uint64_t late_adopted = 0;
    std::uint64_t dropped_stale = 0;
    std::uint64_t p0_yields = 0;
    std::uint64_t bytes_read = 0;
    std::uint64_t wasted_bytes = 0;
    double effective_precision = 0.0;
    double p0_io_ms_ema = 0.0;
    double baseline_p0_io_ms = 0.0;
    std::uint64_t gate_active_steps = 0;
    std::uint64_t gate_total_steps = 0;
    bool gate_final_active = false;
    bool circuit_tripped = false;
    std::string circuit_reason;
    std::string target_name = "none";
    std::uint64_t multi_stream_deduped = 0;
    std::size_t active_streams_max = 0;
    std::uint64_t stream_resets = 0;
};

// Online SS -> HS predictor controller subscribing to HeteroExperts::router_signal_tap().
// Zero cb_eval, zero extra GPU sync, strictly Type 3 opt-in.
class SsPrefetchController final : public RouterSignalObserver {
public:
    using IsLayerResidentFn = std::function<bool(std::size_t phys_layer)>;
    using IsInVramFn = std::function<bool(std::size_t phys_layer, std::size_t expert)>;
    using ResolvePhysLayerFn = std::function<std::size_t(std::size_t virt_layer)>;
    using ExpertStrideBytesFn = std::function<std::size_t(std::size_t phys_layer)>;

    SsPrefetchController(const SsPrefetchConfig & cfg,
                         std::shared_ptr<const ExpertSource> source,
                         std::size_t virtual_layers,
                         EnvPrefetchPolicy policy,
                         std::unique_ptr<PrefetchTarget> target,
                         const std::atomic<std::uint32_t> * p0_active_io,
                         IsLayerResidentFn is_layer_resident,
                         IsInVramFn is_in_vram,
                         ResolvePhysLayerFn resolve_phys_layer,
                         ExpertStrideBytesFn expert_stride_bytes);
    ~SsPrefetchController() override;

    SsPrefetchController(const SsPrefetchController &) = delete;
    SsPrefetchController & operator=(const SsPrefetchController &) = delete;

    void on_decode_token_begin(std::uint64_t pos, std::int32_t token_id) override;
    void on_decode_batch_begin(const std::int32_t * seq_ids,
                               const std::uint64_t * positions,
                               const std::int32_t * token_ids,
                               std::size_t n_tokens) override;
    void on_router_signal(const RouterSignalEvent & ev) override;
    void on_decode_token_end(std::uint64_t pos) override;

    // Called at clean inter-token boundary from HeteroExperts::notify_decode_token_end().
    void observe_token_metrics(std::size_t kv_len,
                               double residency_ratio,
                               double step_miss_rate,
                               double layer_exec_ms,
                               double p0_nvme_ms_per_expert,
                               double io_share);

    void notify_p0_idle() noexcept;
    void flush_pending() noexcept;
    void reset_turn() noexcept;
    void reset_stream(std::int32_t seq_id) noexcept;
    void reset_streams(const std::int32_t * seq_ids, std::size_t count) noexcept;
    std::size_t tracked_streams() const noexcept { return streams_.size(); }
    void stop() noexcept;

    bool active() const noexcept { return gate_ && gate_->active(); }
    EnvPrefetchPolicy policy() const noexcept { return policy_; }
    SsPrefetchStats stats() const;
    std::string summary_json() const;

private:
    struct StreamState {
        std::uint64_t last_pos = 0;
        bool has_pos = false;
        std::vector<float> z_embd;
        std::vector<float> z_prev;
    };

    struct AggCandidate {
        std::size_t expert = 0;
        std::uint32_t votes = 0;
        float sum_prob = 0.0f;
        float max_logit = -1e30f;
        std::array<std::int32_t, SsPrefetchRequest::kMaxOwnerStreams> owner_seqs{};
        std::uint8_t n_owners = 0;
        bool owners_overflow = false;

        void add_owner(std::int32_t seq_id) noexcept {
            for (std::uint8_t i = 0; i < n_owners; ++i) {
                if (owner_seqs[i] == seq_id) {
                    return;
                }
            }
            if (n_owners < SsPrefetchRequest::kMaxOwnerStreams) {
                owner_seqs[n_owners++] = seq_id;
            } else {
                owners_overflow = true;
            }
        }
    };

    StreamState & get_or_create_stream(std::int32_t seq_id);
    void enqueue_predictions(std::size_t target_virt, const float * logits, std::int32_t owner_seq_id);
    void enqueue_aggregated(std::size_t target_virt, std::size_t n_tokens,
                            std::vector<AggCandidate> & candidates);

    SsPrefetchConfig cfg_;
    std::shared_ptr<const ExpertSource> source_;
    std::size_t virtual_layers_ = 0;
    EnvPrefetchPolicy policy_ = EnvPrefetchPolicy::disabled;
    std::unique_ptr<PrefetchTarget> target_;
    LinearPredictor predictor_;
    std::unique_ptr<PrefetchGateController> gate_;
    std::unique_ptr<SsPrefetchWorker> worker_;

    IsLayerResidentFn is_layer_resident_;
    IsInVramFn is_in_vram_;
    ResolvePhysLayerFn resolve_phys_layer_;
    ExpertStrideBytesFn expert_stride_bytes_;

    std::atomic<std::int64_t> current_virt_layer_{-1};
    std::atomic<std::uint64_t> current_token_gen_{0};
    bool turn_started_ = false;
    float logit_tau_ = 0.0f;

    std::unordered_map<std::int32_t, StreamState> streams_;
    std::vector<float> z_cur_;
    std::vector<float> x_in_;
    std::vector<float> pred_logits_;
    std::vector<std::int32_t> top_ids_;
    std::vector<std::uint32_t> agg_gen_;
    std::uint32_t agg_cur_gen_ = 0;
    std::vector<std::size_t> agg_idx_;
    std::vector<AggCandidate> agg_cands_;
    std::uint64_t multi_stream_deduped_ = 0;
    std::size_t active_streams_max_ = 0;
    std::uint64_t stream_resets_ = 0;
};

} // namespace ppr
