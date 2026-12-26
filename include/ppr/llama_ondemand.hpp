#pragma once

#include "ppr/expert_prefetch.hpp"
#include "ppr/expert_residency.hpp"
#include "ppr/pass_joint_solver.hpp"
#include "ppr/runtime_config.hpp"
#include "ppr/slot_pool.hpp"
#include "ppr/startup_capacity.hpp"

#include "ggml-cpu.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>

extern "C" {
typedef void (*ppr_route_observer_fn)(std::uint64_t first_pos,
                                      std::size_t n_tokens,
                                      std::size_t layer,
                                      std::size_t top_k,
                                      const std::int32_t * ids,
                                      const float * weights,
                                      void * user_data);
}

namespace ppr {

// Returns true iff ggml-cpu natively supports MUL_MAT_ID weights of `type`
// (rejects types like GGML_TYPE_Q8_K whose ggml_type_traits_cpu::vec_dot is null).
inline bool cpu_supports_expert_type(ggml_type type) noexcept {
    if (type < 0 || type >= GGML_TYPE_COUNT) {
        return false;
    }
    const auto * traits = ggml_get_type_traits_cpu(type);
    if (!traits || traits->vec_dot == nullptr) {
        return false;
    }
    const auto * dot_traits = ggml_get_type_traits_cpu(traits->vec_dot_type);
    return dot_traits != nullptr && dot_traits->from_float != nullptr;
}

// Verifies the planner's static Cold-CPU quant table against live ggml_get_type_traits_cpu().
ColdCpuQuantParityReport verify_cold_cpu_quant_table_against_ggml_cpu();

using RouteObserver = ppr_route_observer_fn;

enum class BatchPhase : std::uint8_t {
    unknown = 0,
    prefill = 1,
    prefill_final = 2,
    decode = 3,
};

struct PrefillStats {
    std::uint64_t cs_retain_policy = 0;
    std::uint64_t double_buffer_enabled = 0;
    std::uint64_t prefill_cs_retained = 0;
    std::uint64_t prefill_cs_skipped = 0;
    std::uint64_t prefill_cs_retain_bytes = 0;
    std::uint64_t prefill_db_groups = 0;
    std::uint64_t prefill_db_overlap_launches = 0;
    std::uint64_t prefill_db_exposed_wait_ns = 0;
    std::uint64_t prefill_db_compute_ns = 0;
    std::uint64_t prefill_compute_ns = 0;
};

struct PrepareTimingStats {
    std::uint64_t prepare_prefill_ns = 0;
    std::uint64_t prepare_prefill_groups = 0;
    std::uint64_t prepare_decode_ns = 0;
    std::uint64_t prepare_decode_groups = 0;
};

struct SourceFadvStats {
    std::uint64_t fadv_random_applied = 0;
    std::uint64_t fadv_dontneed_calls = 0;
    std::uint64_t fadv_dontneed_bytes = 0;
    std::uint64_t fadv_dontneed_failed = 0;
    std::uint64_t fadv_dontneed_skipped = 0;
};

struct IoStats {
    std::uint64_t coalesce_read = 0;
    std::uint64_t group_identity_check = 0;
    std::uint64_t pread_calls = 0;
    std::uint64_t fstat_calls = 0;
    std::uint64_t merged_reads = 0;
    std::uint64_t merged_blocks = 0;
    std::uint64_t io_uring_enabled = 0;
    std::uint64_t io_uring_direct = 0;
    std::uint64_t io_uring_qd = 0;
    std::uint64_t io_uring_submits = 0;
    std::uint64_t io_uring_reqs = 0;
    std::uint64_t io_uring_cqe_retries = 0;
    std::uint64_t io_uring_fixed_buf_reqs = 0;
    std::uint64_t cs_pretouch = 0;
};

struct SchedStats {
    // D2-1 (ExpertPrefetch demand-first + per-role cancel/ready)
    std::uint64_t p0_demand_pause_events = 0;
    std::uint64_t p2_yielded_for_p0 = 0;
    std::uint64_t p2_cancelled_roles = 0;
    std::uint64_t p2_cancelled_bytes_saved = 0;
    std::uint64_t p0_role_ready_hits = 0;
    // D2-2 (P0 concurrent read pool)
    std::uint64_t p0_io_threads = 1;
    std::uint64_t p0_parallel_groups = 0;
    std::uint64_t p0_parallel_blocks = 0;
    std::uint64_t p0_parallel_disk_blocks = 0;
    // D2-3 (Dynamic multi-round + bounded coalesce)
    std::uint64_t p0_max_rounds = 1;
    std::uint64_t p0_coalesce_us = 0;
    std::uint64_t p0_coalesce_min = 0;
    std::uint64_t p0_rounds_1 = 0;
    std::uint64_t p0_rounds_2 = 0;
    std::uint64_t p0_rounds_gt2 = 0;
    std::uint64_t p0_coalesce_waits = 0;
    std::uint64_t p0_coalesce_hit_all = 0;
    std::uint64_t p0_pass1_experts = 0;
    std::uint64_t p0_pass2_experts = 0;
    std::uint64_t p0_pass1_comp_ns = 0;
    std::uint64_t p0_pass1_overlap_comp_ns = 0;
    std::uint64_t p0_pass2_comp_ns = 0;
    std::uint64_t p0_pass2_wait_ns = 0;
    std::uint64_t p0_io_wait_ns = 0;
    std::uint64_t p0_coalesce_idle_ns = 0;
    std::uint64_t p0_tail_idle_ns = 0;
};

struct CpuExpertConfig {
    std::size_t budget;
    std::size_t slots;
    std::size_t prefetch_slots;
    ResidencyConfig residency;
    std::size_t kv_bytes;
    std::size_t output_bytes;
    void (*report_capacity)(void *, const char *);
    void * report_data;
    bool weights_mapped = true;
    CapacityOptions capacity;
    bool defer_capacity = false;
    RouteObserver route_observer = nullptr;
    void * route_observer_data = nullptr;
    bool route_observer_weights = false;
    SlotPoolOptions slot_pool = {};
    RuntimeOptions runtime = {};
};

// Thread-local RAII config import for callers initializing ExpertSource / CpuExperts /
// ExpertPrefetch inside libllama.so through the ABI-2 llama_init_from_model C API.
class [[gnu::visibility("default")]] ScopedLlamaRuntimeOptions {
public:
    explicit ScopedLlamaRuntimeOptions(RuntimeOptions options) noexcept;
    ~ScopedLlamaRuntimeOptions() noexcept;
    ScopedLlamaRuntimeOptions(const ScopedLlamaRuntimeOptions &) = delete;
    ScopedLlamaRuntimeOptions & operator=(const ScopedLlamaRuntimeOptions &) = delete;

private:
    std::unique_ptr<ScopedLocalRuntimeOptions> guard_;
};

// Backward-compatible RAII wrapper for SlotPool-only scoped options.
class [[gnu::visibility("default")]] ScopedSlotPoolOptions {
public:
    explicit ScopedSlotPoolOptions(SlotPoolOptions options) noexcept;
    ~ScopedSlotPoolOptions() noexcept;
    ScopedSlotPoolOptions(const ScopedSlotPoolOptions &) = delete;
    ScopedSlotPoolOptions & operator=(const ScopedSlotPoolOptions &) = delete;

private:
    std::optional<SlotPoolOptions> previous_;
};

class CpuExperts {
public:
    CpuExperts(std::shared_ptr<const ExpertSource> source, std::size_t budget, std::size_t slots,
               std::size_t max_tokens, int decode_threads, int batch_threads, std::size_t prefetch_slots = 0);
    CpuExperts(std::shared_ptr<const ExpertSource> source, CpuExpertConfig config,
               std::size_t max_tokens, int decode_threads, int batch_threads);
    ~CpuExperts() noexcept;

    ggml_tensor * build(ggml_context * context, ggml_tensor * input,
                        ggml_tensor * selected, ggml_tensor * positions, std::size_t layer,
                        ggml_tensor * weights = nullptr);

    bool wants_route_weights() const { return route_observer_ != nullptr && route_observer_weights_; }
    void set_ubatch_phase(BatchPhase phase, bool is_last_ubatch) noexcept {
        ubatch_phase_ = phase;
        ubatch_is_last_ = is_last_ubatch;
    }
    bool failed() const { return static_cast<bool>(failure_); }
    void check_failure() const;
    bool replace_predictions(std::uint64_t revision, std::vector<ExpertRequest> requests);
    PrefetchStats prefetch_stats() const;
    bool capacity_complete() const { return startup_usage_.context_graph_measured; }
    const CapacityUsage & capacity_usage() const noexcept { return startup_usage_; }
    std::size_t prefetch_slots() const { return startup_usage_.hs_slots; }
    CsPolicy residency_policy() const { return effective_policy_; }
    void reserve_context_workspace(std::size_t graph_bytes, std::size_t kv_bytes);
    AllocationStats allocations() const { return ledger_->stats(); }
    BufferStats reads() const;
    GroupStatus group_status() const;
    ResidencyStats residency_stats() const {
        return slot_pool_ ? slot_pool_->stats() : (residency_ ? residency_->stats() : ResidencyStats{});
    }
    PrefillStats prefill_stats() const {
        return {
            static_cast<std::uint64_t>(prefill_cs_retain_),
            prefill_double_buffer_ ? 1ULL : 0ULL,
            prefill_cs_retained_.load(std::memory_order_relaxed),
            prefill_cs_skipped_.load(std::memory_order_relaxed),
            prefill_cs_retain_bytes_.load(std::memory_order_relaxed),
            prefill_db_groups_.load(std::memory_order_relaxed),
            prefill_db_overlap_launches_.load(std::memory_order_relaxed),
            prefill_db_exposed_wait_ns_.load(std::memory_order_relaxed),
            prefill_db_compute_ns_.load(std::memory_order_relaxed),
            prefill_compute_ns_.load(std::memory_order_relaxed),
        };
    }
    PrepareTimingStats prepare_timing_stats() const {
        return {
            prepare_prefill_ns_.load(std::memory_order_relaxed),
            prepare_prefill_groups_.load(std::memory_order_relaxed),
            prepare_decode_ns_.load(std::memory_order_relaxed),
            prepare_decode_groups_.load(std::memory_order_relaxed),
        };
    }
    SourceFadvStats fadv_stats() const {
        return {
            source_->fadv_random_applied() ? 1ULL : 0ULL,
            source_->fadv_dontneed_calls(),
            source_->fadv_dontneed_bytes(),
            source_->fadv_dontneed_failed(),
            source_->fadv_dontneed_skipped(),
        };
    }
    IoStats io_stats() const {
        return {
            prefill_coalesce_read_ ? 1ULL : 0ULL,
            group_identity_check_ ? 1ULL : 0ULL,
            source_->pread_calls(),
            source_->fstat_calls(),
            source_->merged_reads(),
            source_->merged_blocks(),
            io_config_.engine == IoEngine::io_uring ? 1ULL : 0ULL,
            io_config_.engine == IoEngine::io_uring ? static_cast<std::uint64_t>(io_config_.direct_mode) : 0ULL,
            io_config_.engine == IoEngine::io_uring ? static_cast<std::uint64_t>(io_config_.uring_qd) : 0ULL,
            source_->io_uring_submits(),
            source_->io_uring_reqs(),
            source_->io_uring_cqe_retries(),
            source_->io_uring_fixed_buf_reqs(),
            slot_pool_ ? (slot_pool_->pretouched() ? 1ULL : 0ULL)
                       : ((residency_ && residency_->pretouched()) ? 1ULL : 0ULL),
        };
    }
    SchedStats sched_stats() const {
        const auto pf = prefetch_stats();
        return {
            pf.p0_demand_pause_events,
            pf.p2_yielded_for_p0,
            pf.p2_cancelled_roles,
            pf.p2_cancelled_bytes_saved,
            pf.p0_role_ready_hits,
            static_cast<std::uint64_t>(p0_io_threads_),
            p0_parallel_groups_.load(std::memory_order_relaxed),
            p0_parallel_blocks_.load(std::memory_order_relaxed),
            p0_parallel_disk_blocks_.load(std::memory_order_relaxed),
            static_cast<std::uint64_t>(p0_max_rounds_),
            p0_coalesce_us_,
            static_cast<std::uint64_t>(p0_coalesce_min_),
            p0_rounds_1_.load(std::memory_order_relaxed),
            p0_rounds_2_.load(std::memory_order_relaxed),
            p0_rounds_gt2_.load(std::memory_order_relaxed),
            p0_coalesce_waits_.load(std::memory_order_relaxed),
            p0_coalesce_hit_all_.load(std::memory_order_relaxed),
            p0_pass1_experts_.load(std::memory_order_relaxed),
            p0_pass2_experts_.load(std::memory_order_relaxed),
            p0_pass1_comp_ns_.load(std::memory_order_relaxed),
            p0_pass1_overlap_comp_ns_.load(std::memory_order_relaxed),
            p0_pass2_comp_ns_.load(std::memory_order_relaxed),
            p0_pass2_wait_ns_.load(std::memory_order_relaxed),
            p0_io_wait_ns_.load(std::memory_order_relaxed),
            p0_coalesce_idle_ns_.load(std::memory_order_relaxed),
            p0_tail_idle_ns_.load(std::memory_order_relaxed),
        };
    }

private:
    ggml_cgraph * make_group_ptrs(std::size_t layer, std::size_t tokens, std::size_t top_k,
                                  std::size_t slots, void * input,
                                  const std::array<const void *, 3> * role_ptrs,
                                  const std::array<std::array<const float *, 2>, 3> * scale_ptrs = nullptr);
    ggml_cgraph * make_group(std::size_t layer, std::size_t tokens, std::size_t top_k,
                            std::size_t slots, void * input, const ExpertBuffer::Lease * lease);
    void evaluate(ggml_tensor * output, std::size_t layer);
    void allocate_pools();
    void check_capacity(bool report_on_success) const;
    static void run_eval(ggml_tensor * output, CpuExperts & self) noexcept;
    static void compute(ggml_tensor * output, int thread, int threads, void * userdata) noexcept;

    std::shared_ptr<const ExpertSource> source_;
    std::shared_ptr<AllocationLedger> ledger_;
    // Destruction-order invariant (C++ destroys members in reverse order):
    // 1) alt_bank_ and bank_ destroy FIRST (joining all P0 I/O workers & draining io_uring
    //    CQEs whose writes reference prefetch_ / slot_pool_).
    // 2) prefetch_ destroys SECOND (joining P2 worker & rolling back any active PrefetchLease
    //    while slot_pool_ is still alive!).
    // 3) slot_pool_ destroys THIRD (releasing all SoA slot memory after both P0 and P2 stop).
    std::unique_ptr<SlotPool> slot_pool_;
    std::unique_ptr<ExpertPrefetch> prefetch_;
    std::unique_ptr<ExpertBuffer> bank_;
    std::unique_ptr<ExpertBuffer> alt_bank_;
    const ExpertBuffer * last_active_bank_ = nullptr;
    std::unique_ptr<ExpertResidency> residency_;
    std::size_t max_tokens_;
    int decode_threads_;
    int batch_threads_;
    std::size_t p0_io_threads_ = 1;
    std::size_t p0_max_rounds_ = 1;
    std::uint64_t p0_coalesce_us_ = 0;
    std::size_t p0_coalesce_min_ = 0;
    std::uint64_t p0_tail_wait_us_ = 0;
    PrefillCsRetain prefill_cs_retain_ = PrefillCsRetain::all;
    bool prefill_double_buffer_ = false;
    bool prefill_coalesce_read_ = false;
    bool group_identity_check_ = false;
    bool cs_pretouch_ = false;
    bool slot_pool_enabled_ = false;
    std::vector<double> slot_class_weights_;
    std::string slot_pool_stats_out_;
    RuntimeOptions resolved_runtime_opts_{};
    IoEngineConfig io_config_{};
    BatchPhase ubatch_phase_ = BatchPhase::unknown;
    bool ubatch_is_last_ = false;
    AllocationLedger::Allocation graph_memory_;
    AllocationLedger::Allocation tensor_memory_;
    AllocationLedger::Allocation work_memory_;
    AllocationLedger::Allocation route_scratch_memory_;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> graph_ctx_{nullptr, ggml_free};
    std::unique_ptr<ggml_threadpool, decltype(&ggml_threadpool_free)> threadpool_{nullptr, ggml_threadpool_free};
    ggml_tensor * group_ids_ = nullptr;
    ggml_tensor * group_output_ = nullptr;
    std::array<std::array<std::vector<float>, 2>, 3> slot_scale_scratch_;
    std::exception_ptr failure_;
    CapacityUsage startup_usage_;
    HostMemory startup_memory_;
    CpuExpertConfig config_;
    CsPolicy effective_policy_ = CsPolicy::single;
    void (*report_capacity_)(void *, const char *);
    void * report_data_;
    RouteObserver route_observer_ = nullptr;
    void * route_observer_data_ = nullptr;
    bool route_observer_weights_ = false;
    std::mutex compute_sync_mutex_;
    std::condition_variable compute_sync_cv_;
    bool compute_eval_done_ = false;
    int compute_exited_ = 0;
    std::atomic<std::uint64_t> prepare_prefill_ns_{0};
    std::atomic<std::uint64_t> prepare_prefill_groups_{0};
    std::atomic<std::uint64_t> prepare_decode_ns_{0};
    std::atomic<std::uint64_t> prepare_decode_groups_{0};
    std::atomic<std::uint64_t> p0_parallel_groups_{0};
    std::atomic<std::uint64_t> p0_parallel_blocks_{0};
    std::atomic<std::uint64_t> p0_parallel_disk_blocks_{0};
    std::atomic<std::uint64_t> p0_rounds_1_{0};
    std::atomic<std::uint64_t> p0_rounds_2_{0};
    std::atomic<std::uint64_t> p0_rounds_gt2_{0};
    std::atomic<std::uint64_t> p0_coalesce_waits_{0};
    std::atomic<std::uint64_t> p0_coalesce_hit_all_{0};
    std::atomic<std::uint64_t> p0_pass1_experts_{0};
    std::atomic<std::uint64_t> p0_pass2_experts_{0};
    std::atomic<std::uint64_t> p0_pass1_comp_ns_{0};
    std::atomic<std::uint64_t> p0_pass1_overlap_comp_ns_{0};
    std::atomic<std::uint64_t> p0_pass2_comp_ns_{0};
    std::atomic<std::uint64_t> p0_pass2_wait_ns_{0};
    std::atomic<std::uint64_t> p0_io_wait_ns_{0};
    std::atomic<std::uint64_t> p0_coalesce_idle_ns_{0};
    std::atomic<std::uint64_t> p0_tail_idle_ns_{0};
    std::atomic<std::uint64_t> prefill_cs_retained_{0};
    std::atomic<std::uint64_t> prefill_cs_skipped_{0};
    std::atomic<std::uint64_t> prefill_cs_retain_bytes_{0};
    std::atomic<std::uint64_t> prefill_db_groups_{0};
    std::atomic<std::uint64_t> prefill_db_overlap_launches_{0};
    std::atomic<std::uint64_t> prefill_db_exposed_wait_ns_{0};
    std::atomic<std::uint64_t> prefill_db_compute_ns_{0};
    std::atomic<std::uint64_t> prefill_compute_ns_{0};
};

} // namespace ppr
