#pragma once

#include "ppr/device_backend.hpp"
#include "ppr/device_slot_pool.hpp"
#include "ppr/expert_buffer.hpp"
#include "ppr/expert_source.hpp"
#include "ppr/router_signal.hpp"
#include "ppr/runtime_config.hpp"
#include "ppr/slot_pool.hpp"
#include "ppr/ss_prefetch.hpp"
#ifdef __linux__
#include "ppr/io_uring_ring.hpp"
#endif

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ppr {

using HeteroRouteObserver = void (*)(
    std::uint64_t first_pos,
    std::size_t n_tokens,
    std::size_t layer,
    std::size_t top_k,
    const std::int32_t * ids,
    const float * weights,
    void * user_data);

// HeteroVramPolicy, HeteroColdCpuMode, and HeteroHsTieringMode are defined in ppr/runtime_config.hpp.

// Thin cold-expert execution abstraction (default: CpuColdExecutor over Host HS SlotPool;
// leaves a clean extension seam for a future RemoteGpuExecutor / UmaGpuColdExecutor).
class ColdExpertExecutor {
public:
    virtual ~ColdExpertExecutor() = default;
    virtual void execute(std::size_t layer,
                         const void * input_f32,
                         const SlotPool::DecodeLease & lease,
                         const std::int32_t * phys_slot_for_rank,
                         std::size_t top_k,
                         void * output_f32,
                         std::size_t output_row_stride) = 0;
    // Compact subset execution: computes ONLY `count` active cold experts (no -1 holes)
    // and scatters each result directly into `output_f32 + target_ranks[i] * output_row_stride`.
    // Enables two-phase overlap (HS-hit phase 1 concurrent with NVMe phase 2 read).
    virtual void execute_subset(std::size_t layer,
                                const void * input_f32,
                                const SlotPool::DecodeLease & lease,
                                const std::int32_t * phys_slots,
                                const std::uint8_t * target_ranks,
                                std::size_t count,
                                void * output_f32,
                                std::size_t output_row_stride) = 0;
    // Small-batch multi-token subset execution (1 <= n_tokens <= max_batch_tokens):
    // phys_slot_matrix is row-major [n_tokens][top_k] with -1 for GPU/skipped entries.
    // Reuses ggml_mul_mat_id's native expert grouping so shared cold experts read Host RAM once.
    virtual void execute_batch_subset(std::size_t layer,
                                      const void * input_f32,
                                      std::size_t n_tokens,
                                      std::size_t input_row_stride,
                                      const SlotPool::DecodeLease & lease,
                                      const std::int32_t * phys_slot_matrix,
                                      std::size_t top_k,
                                      void * output_f32,
                                      std::size_t output_rank_stride,
                                      std::size_t output_token_stride) = 0;
    virtual std::size_t max_batch_tokens() const noexcept = 0;
    virtual int threads() const noexcept = 0;
};

// Factory exposed for unit & sanitizer testing of small-batch CpuColdExecutor.
std::unique_ptr<ColdExpertExecutor> create_cpu_cold_executor(
    std::shared_ptr<const ExpertSource> source,
    std::size_t max_pool_slots,
    int threads,
    std::size_t max_batch_tokens = 1);

struct HeteroBatchTokenInfo {
    std::int32_t seq_id = 0;
    std::uint64_t pos = 0;
    std::int32_t token_id = -1;
};

struct HeteroDeviceSpec {
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_type_t buft = nullptr;
    std::int32_t device_index = 0;
};

enum class HeteroBatchPhase : std::uint8_t {
    unknown = 0,
    prefill = 1,
    prefill_final = 2,
    decode = 3,
};

enum class HeteroProbeMode : std::uint8_t {
    none = 0,
    resident_all = 1,
    paged_all = 2,
};

enum class HeteroHsWarmerMode : std::uint8_t {
    auto_select = 0,
    on = 1,
    off = 2,
    sync = 3,
};

struct HeteroDeviceLedgerInput {
    std::uint64_t model_resident_non_expert_bytes = 0;
    std::uint64_t kv_and_ssm_bytes = 0;
    std::uint64_t compute_workspace_bytes = 0;
    std::uint64_t driver_misc_reserve_bytes = 0; // 0 = auto per backend/topology
};

struct HeteroExpertConfig {
    // Optional cap on total VRAM CS pool bytes across all active GPUs
    // (0 = auto-size each GPU independently from live free VRAM minus headroom).
    std::uint64_t vram_cs_budget_bytes = 0;
    // True when vram_cs_budget_bytes was explicitly configured by caller (prevents env fallback).
    bool vram_cs_budget_explicit = false;
    // Optional Host HS RAM pool bytes for two-tier (80B) / three-tier (235B) caching (0 = disabled).
    std::uint64_t host_hs_budget_bytes = 0;
    // True when host_hs_budget_bytes was explicitly configured by caller (e.g. CLI --hs-budget 0).
    bool host_hs_budget_explicit = false;
    // When true and host_hs_budget_bytes == 0 (!explicit), dynamically size Host HS from live MemAvailable.
    bool auto_host_hs_budget = false;
    // Reserved GPU compute workspace bytes subtracted from live free VRAM before sizing CS pool.
    std::uint64_t compute_workspace_reserve_bytes = 512ULL * 1024 * 1024;
    // Optional custom safety headroom (0 = auto from desktop_guard: 2 GiB desktop, 256 MiB headless).
    std::uint64_t safety_headroom_bytes = 0;
    // Controls desktop/Wayland VRAM avoidance (auto = probe GUI vs CLI at startup).
    DesktopVramGuardMode desktop_guard = DesktopVramGuardMode::auto_detect;
    // Integrated/low-CU GPUs (e.g. 2 CU iGPU) are rejected unless explicitly allowed.
    bool allow_integrated_gpu = false;
    // Optional pre-allocated pinned staging ring depth in expert units (0 = auto <= 256 MiB).
    std::size_t staging_slots = 0;
    // Parallel worker threads for Host HS copies and NVMe/O_DIRECT reads (0 = auto up to 8).
    std::size_t io_threads = 0;
    // CPU threads for ColdExpertExecutor (0 = auto max(1, n_threads - 2) to prevent barrier jitter).
    int cold_cpu_threads = 0;
    // VRAM admission/eviction policy (overridable via --hetero-vram-policy / PPR_HETERO_VRAM_POLICY).
    HeteroVramPolicy vram_policy = HeteroVramPolicy::auto_select;
    // Decode cold-expert CPU cooperative execution (overridable via --hetero-cold-cpu / PPR_HETERO_COLD_CPU).
    HeteroColdCpuMode cold_cpu_mode = HeteroColdCpuMode::auto_select;
    // Max P2 hot-expert promotions into VRAM per decode layer under Cold-CPU mode (0..top_k).
    std::size_t max_promotions_per_layer = 1;
    // TinyLFU hysteresis margin over coldest VRAM victim before optional P2 promotion.
    std::uint16_t vram_promo_hysteresis = 2;
    // Decode-step grace window protecting freshly P2-promoted CS slots from immediate churn
    // (overridden automatically on mandatory GPU demand if CS is full!).
    std::uint64_t vram_promo_grace_steps = 2;
    // Decode-step cooldown after CS eviction preventing immediate ping-pong re-promotion
    // (applies only to optional P2 promotion; bypassed on mandatory GPU demand!).
    std::uint64_t vram_evict_cooldown_steps = 4;
    // Enable HS Cold/Warm 2Q tiering + exclusive-leaning CS demotion/promotion hints under Cold-CPU.
    bool hs_cold_warm_tiering = true;
    // Enable heuristic L+1 lookahead pre-staging (Type 3 opt-in, default false).
    bool lookahead_prefetch = false;
    // Allow Cold-CPU cooperative decode execution (set false by engine for non-SiLU / biased / amax models).
    bool allow_cold_cpu = true;
    // Defer heavy VRAM/HS/staging allocation until llama_context::sched_reserve()
    // calls finalize_allocation() with exact KV/SSM and measured compute workspace reserves.
    bool defer_allocation = false;
    // Promote layers that fit net VRAM budget to native direct GPU tensors.
    bool enable_resident_layers = true;
    // Read back lightweight route IDs on resident layers when route_observer is set.
    bool resident_route_observation = true;
    // Automatically clamp microbatch size in llama_context::decode() to safe paged slot cap.
    bool adaptive_ubatch = true;
    // Optional explicit override for per-GPU driver/misc VRAM reserve (0 = auto).
    std::uint64_t driver_misc_reserve_bytes = 0;
    // Optional explicit O_DIRECT policy override (nullopt = inherit runtime_config / ExpertSource).
    std::optional<IoDirectMode> direct_io_mode;
    // Optional virtual-layer -> physical-layer mapping for looped architectures (e.g. inkling2_loop, metis16).
    // Empty = identity mapping [0, source->layers()).
    std::vector<std::size_t> virtual_to_phys;
    // Optional route observer callback.
    HeteroRouteObserver route_observer = nullptr;
    void * route_observer_data = nullptr;
    // Optional opt-in path to record decode router signals + pre-load tier labels ("PPRRSIG1").
    std::string dump_router_signals_path;
    // Optional deterministic desktop probe override for unit tests.
    const DesktopEnvironmentProbe * desktop_probe_override = nullptr;
    // Maximum concurrent sequences (llama_context_params::n_seq_max; 1 = single-stream).
    std::size_t n_seq_max = 1;
    // Direction 2: P2 background low-priority sequential Host HS warmer (nullopt = env PPR_HS_WARMER or auto).
    std::optional<HeteroHsWarmerMode> hs_warmer_mode;
    // Direction 3: Bounded pinned Host HS direct-DMA cap in bytes (nullopt = env PPR_PINNED_HS_CAP_MIB or auto; 0 = off).
    std::optional<std::uint64_t> pinned_hs_cap_bytes;
};

struct HeteroDeviceStats {
    std::int32_t device_index = 0;
    std::string backend_name;
    std::string device_name;
    DeviceTopologyClass topology = DeviceTopologyClass::unknown;
    HeteroVramPolicy vram_policy = HeteroVramPolicy::lru;
    bool cold_cpu_active = false;
    std::size_t owned_layers = 0;
    std::size_t resident_layers = 0;
    std::size_t paged_layers = 0;
    std::uint64_t model_non_expert_bytes = 0;
    std::uint64_t kv_and_ssm_bytes = 0;
    std::uint64_t compute_workspace_bytes = 0;
    std::uint64_t driver_misc_reserve_bytes = 0;
    std::uint64_t vram_budget_bytes = 0;
    std::uint64_t vram_allocated_bytes = 0;
    std::uint64_t resident_vram_bytes = 0;
    std::uint64_t paged_vram_bytes = 0;
    std::size_t vram_chunks = 0;
    std::size_t vram_slots = 0;
    double vram_residency_ratio = 0.0;
    std::uint64_t requests = 0;
    std::uint64_t vram_hits = 0;
    std::uint64_t vram_evictions = 0;
    std::uint64_t vram_promotions = 0;
    std::uint64_t cold_cpu_experts = 0;
    std::uint64_t cold_cpu_ns = 0;
    std::uint64_t h2d_bytes = 0;
    std::uint64_t copy_ns = 0;
    std::uint64_t sync_wait_ns = 0;
};

struct HeteroLayerDecodeStats {
    std::uint64_t steps = 0;
    std::uint64_t requests = 0;
    std::uint64_t vram_hits = 0;
    std::uint64_t full_vram_hits = 0;
    std::uint64_t zero_h2d = 0;
    std::uint64_t zero_nvme = 0;
    std::uint64_t hs_hits = 0;
    std::uint64_t nvme_reads = 0;
    std::uint64_t cold_cpu_experts = 0;
};

struct HeteroStageTraceBuckets {
    std::uint64_t callbacks = 0;
    std::uint64_t inter_callback_ns = 0;
    std::uint64_t first_layer_gap_ns = 0;
    std::uint64_t sync_wait_ns = 0;
    std::uint64_t plan_ns = 0;
    std::uint64_t cold_prep_ns = 0;
    std::uint64_t cold_prep_async_ns = 0;
    std::uint64_t demand_hs_only_ns = 0;
    std::uint64_t demand_nvme_wave_ns = 0;
    std::uint64_t h2d_submit_ns = 0;
    std::uint64_t verify_ns = 0;
    std::uint64_t slotmap_upload_ns = 0;
    std::uint64_t cold_cpu_exec_ns = 0;
};

struct HeteroExpertStats {
    std::size_t gpu_count = 1;
    std::uint64_t vram_budget_bytes = 0;
    std::uint64_t vram_allocated_bytes = 0;
    std::uint64_t resident_vram_bytes = 0;
    std::uint64_t paged_vram_bytes = 0;
    std::size_t resident_layers = 0;
    std::size_t paged_layers = 0;
    double resident_load_ms = 0.0;
    std::size_t safe_ubatch_limit = 0; // 0 = unlimited
    std::size_t vram_chunks = 0;
    std::size_t vram_slots = 0;
    std::size_t paged_vram_slots = 0;
    std::uint64_t host_hs_bytes = 0;
    std::size_t host_hs_slots = 0;
    std::uint64_t bypass_ring_bytes = 0;
    std::size_t bypass_ring_slots = 0;
    EnvClass env_class = EnvClass::type_c;
    bool env_host_hs_usable = false;
    std::string env_policy_reason;
    double capacity_residency_ratio = 0.0;
    double occupied_residency_ratio = 0.0;
    double p0_nvme_p50_ms = 0.0;
    double p0_nvme_p95_ms = 0.0;
    std::uint64_t staging_bytes = 0;
    std::size_t staging_slots = 0;
    std::size_t io_threads = 1;
    int cold_cpu_threads = 0;
    bool cold_cpu_active = false;
    std::uint64_t requests = 0;
    std::uint64_t vram_hits = 0;
    std::uint64_t vram_hit_bytes = 0;
    std::uint64_t vram_evictions = 0;
    std::uint64_t vram_promotions = 0;
    std::uint64_t vram_promo_blocked_cooldown = 0;
    std::uint64_t vram_promo_blocked_hysteresis = 0;
    std::uint64_t vram_grace_overrides = 0;
    std::uint64_t hs_demoted_to_cold = 0;
    std::uint64_t hs_promoted_to_warm = 0;
    std::uint64_t host_hs_hits = 0;
    std::uint64_t nvme_reads = 0;
    std::uint64_t nvme_blocks_read = 0;
    std::uint64_t nvme_bytes = 0;
    std::uint64_t nvme_coalesced_reads = 0;
    std::uint64_t nvme_coalesced_blocks = 0;
    std::uint64_t nvme_uring_submits = 0;
    std::uint64_t nvme_uring_reqs = 0;
    std::uint64_t prefill_direct_reads = 0;
    std::uint64_t prefill_direct_bytes = 0;
    std::uint64_t prefill_buffered_reads = 0;
    std::uint64_t prefill_buffered_bytes = 0;
    std::uint64_t decode_direct_reads = 0;
    std::uint64_t decode_direct_bytes = 0;
    std::uint64_t decode_buffered_reads = 0;
    std::uint64_t decode_buffered_bytes = 0;
    std::uint64_t other_direct_reads = 0;
    std::uint64_t other_direct_bytes = 0;
    std::uint64_t other_buffered_reads = 0;
    std::uint64_t other_buffered_bytes = 0;
    std::uint64_t h2d_bytes = 0;
    std::uint64_t cold_cpu_experts = 0;
    std::uint64_t cold_cpu_ns = 0;
    std::uint64_t copy_callbacks = 0;
    std::uint64_t sync_wait_ns = 0;
    std::uint64_t copy_ns = 0;
    std::uint64_t prepare_prefill_ns = 0;
    std::uint64_t prepare_prefill_groups = 0;
    std::uint64_t prepare_decode_ns = 0;
    std::uint64_t prepare_decode_groups = 0;
    std::uint64_t pf_launched = 0;
    std::uint64_t pf_completed = 0;
    std::uint64_t pf_hits = 0;
    std::uint64_t pf_consumed = 0;
    std::uint64_t pf_wasted_bytes = 0;
    std::uint64_t pf_gate_paused = 0;
    std::uint64_t groups_failed = 0;
    std::uint64_t decode_layer_steps = 0;
    std::uint64_t decode_layer_full_vram_hits = 0;
    std::uint64_t decode_layer_zero_h2d = 0;
    std::uint64_t decode_layer_zero_nvme = 0;
    std::array<std::uint64_t, 10> decode_vram_miss_hist{};
    bool stage_trace_enabled = false;
    HeteroStageTraceBuckets stage_prefill{};
    HeteroStageTraceBuckets stage_decode{};
    bool desktop_guard_active = true;
    // Direction 2: P2 background sequential Host HS warmer stats.
    bool hs_warmer_active = false;
    bool hs_warmer_completed = false;
    std::uint64_t hs_warmer_experts = 0;
    std::uint64_t hs_warmer_bytes = 0;
    std::uint64_t hs_warmer_yields = 0;
    double hs_warmer_ms = 0.0;
    // Direction 3: Bounded pinned Host HS direct-DMA stats.
    std::uint64_t pinned_hs_bytes = 0;
    double pinned_hs_register_ms = 0.0;
    std::uint64_t pinned_hs_direct_hits = 0;
    std::uint64_t pinned_hs_direct_bytes = 0;
};

// Backend-agnostic heterogeneous MoE coordinator (single-GPU & multi-GPU
// Layer Split) integrated with llama.cpp's ggml_backend_sched copy callback (zero ggml/ diff;
// works identically on CUDA, HIP, and Vulkan).
// Dynamically plans a safe Host HS RAM cache budget for Type C discrete-GPU offloading
// from live MemAvailable while preserving OS/desktop headroom and capping at paged expert size.
std::uint64_t compute_auto_host_hs_budget_bytes(std::uint64_t mem_avail_bytes,
                                                std::uint64_t paged_expert_bytes,
                                                std::uint64_t staging_bytes,
                                                bool desktop_active) noexcept;

class HeteroExperts {
public:
    // Single-GPU constructor (delegates to multi-GPU constructor with all layers on device 0).
    HeteroExperts(std::shared_ptr<const ExpertSource> source,
                  ggml_backend_t gpu_backend,
                  ggml_backend_buffer_type_t gpu_buft,
                  const HeteroExpertConfig & config = {});

    // Multi-GPU Layer Split constructor:
    // Each MoE layer `il` in [0, source->layers()) maps uniquely to devices[layer_owner[il]].
    // Fail-closed if any layer_owner[il] >= devices.size() (e.g. partial CPU offload).
    HeteroExperts(std::shared_ptr<const ExpertSource> source,
                  std::vector<HeteroDeviceSpec> devices,
                  std::vector<std::size_t> layer_owner,
                  const HeteroExpertConfig & config = {});

    ~HeteroExperts();

    HeteroExperts(const HeteroExperts &) = delete;
    HeteroExperts & operator=(const HeteroExperts &) = delete;

    std::size_t device_count() const noexcept { return devices_.size(); }
    std::size_t virtual_layers() const noexcept { return virtual_to_phys_.size(); }
    std::size_t phys_layers() const noexcept { return source_ ? source_->layers() : 0; }
    std::size_t resolve_phys_layer(std::size_t virt_layer) const noexcept {
        return virt_layer < virtual_to_phys_.size() ? virtual_to_phys_[virt_layer] : kMissing;
    }
    ggml_backend_t gpu_backend() const noexcept { return devices_.empty() ? nullptr : devices_[0].gpu_backend; }
    ggml_backend_t gpu_backend_for_layer(std::size_t layer) const;
    std::size_t owner_device_for_layer(std::size_t layer) const;
    ggml_tensor * slot_map(std::size_t layer) const;
    ggml_tensor * bank_tensor(std::size_t layer, Role role) const;
    ExpertLayout layer_layout(std::size_t layer) const;
    ggml_tensor * bank_gate_up(std::size_t layer) const;
    ggml_tensor * bank_scale(std::size_t layer, Role role, ScaleKind kind = ScaleKind::weight) const;
    ggml_tensor * bank_gate_up_scale(std::size_t layer, ScaleKind kind = ScaleKind::weight) const;
    bool supports_layer(std::size_t layer) const noexcept;
    static constexpr std::size_t kMaxColdCpuBatchTokens = 16;
    static constexpr std::size_t kMaxDecodeBatchTokens = 16;

    bool cold_cpu_enabled() const noexcept {
        if (!finalized_) {
            return probe_mode_ == HeteroProbeMode::paged_all &&
                   config_.allow_cold_cpu &&
                   config_.cold_cpu_mode != HeteroColdCpuMode::off &&
                   !all_strong_uma_;
        }
        return cold_cpu_active_;
    }
    bool cold_cpu_enabled_for_layer(std::size_t layer) const noexcept;
    std::size_t max_cold_cpu_batch_tokens() const noexcept { return max_cold_batch_tokens_; }
    std::size_t max_decode_batch_tokens() const noexcept {
        return config_.n_seq_max > 1
            ? std::min<std::size_t>(config_.n_seq_max, kMaxDecodeBatchTokens)
            : 1;
    }

    // Deferred allocation, direct-resident & adaptive microbatch APIs
    bool is_finalized() const noexcept { return finalized_; }
    void set_probe_mode(HeteroProbeMode mode) noexcept { probe_mode_ = mode; }
    void finalize_allocation(const std::vector<HeteroDeviceLedgerInput> & ledger_inputs);
    bool is_layer_resident(std::size_t layer) const noexcept;
    ggml_tensor * resident_tensor(std::size_t layer, Role role) const;
    ggml_tensor * resident_gate_up(std::size_t layer) const;
    ggml_tensor * resident_scale(std::size_t layer, Role role, ScaleKind kind = ScaleKind::weight) const;
    ggml_tensor * resident_gate_up_scale(std::size_t layer, ScaleKind kind = ScaleKind::weight) const;
    bool wants_resident_route_observation() const noexcept;
    void observe_resident_route(std::size_t virt_layer, const ggml_tensor * ids_tensor);
    std::size_t safe_ubatch_limit() const noexcept { return safe_ubatch_limit_; }
    bool adaptive_ubatch_enabled() const noexcept { return config_.adaptive_ubatch; }

    // Attaches the CPU cold-expert branch (ggml_custom_4d on backend_cpu) for decode (n_tokens == 1).
    ggml_tensor * build_cold_branch(ggml_context * ctx,
                                    ggml_tensor * cur_2d,
                                    ggml_tensor * slots_2d,
                                    std::size_t layer);

    // Called from llama_context::sched_copy_experts when ggml_backend_sched copies a host
    // slot_map[il] weight onto the GPU before GGML_OP_GET_ROWS -> ggml_mul_mat_id.
    // Verifies runtime backend == owner GPU of layer il fail-closed.
    bool on_copy_slot_map(ggml_backend_t backend, const ggml_tensor * src,
                          ggml_tensor * dst, ggml_cgraph * graph);

    void set_batch_phase(HeteroBatchPhase phase) noexcept;
    HeteroBatchPhase batch_phase() const noexcept { return batch_phase_; }
    void set_batch_first_pos(std::uint64_t first_pos) noexcept { batch_first_pos_ = first_pos; }
    void set_batch_first_token(std::int32_t token_id) noexcept { batch_first_token_ = token_id; }
    void set_batch_tokens(const HeteroBatchTokenInfo * tokens, std::size_t n_tokens);
    void reset_stream(std::int32_t seq_id) noexcept;

    // Immediately drain any in-flight async prefetch / Cold-CPU NVMe wave and release pending
    // Host HS leases when a decode/prefill call is cancelled or aborted mid-graph (e.g. llama-server
    // client disconnect or Ctrl-C). Safe to call even when no wave is active.
    void abort_pending_waves() noexcept;

    // Unified router signal tap (shared by offline recorder and online predictor).
    RouterSignalTap & router_signal_tap() noexcept { return router_signal_tap_; }
    const RouterSignalTap & router_signal_tap() const noexcept { return router_signal_tap_; }
    // True only when GPU router logits must actually be read back (offline recorder attached
    // OR online predictor gate is currently active). Zero GPU D2H when gate is OFF!
    bool wants_router_signals() const noexcept;
    // True when lightweight CPU-only decode token begin/end hooks are needed (router observers
    // or auto-gated predictor monitoring token/I/O metrics while OFF).
    bool wants_decode_token_hooks() const noexcept;
    void bind_active_router_signals(const std::vector<RouterSignalDesc> & descs);
    void notify_decode_token_begin();
    void notify_decode_token_end();

    bool failed() const noexcept { return has_failure_ || !last_error_.empty(); }
    Failure last_failure() const noexcept { return last_failure_; }
    const std::string & last_error() const noexcept { return last_error_; }
    void clear_error() noexcept {
        last_error_.clear();
        last_failure_ = Failure::compute;
        has_failure_ = false;
    }
    const DeviceVramBudgetPlan & vram_budget_plan() const noexcept { return devices_[0].vram_budget; }
    const DeviceSlotPoolPlan & pool_plan() const noexcept { return devices_[0].pool_plan; }
    const DeviceInfo & device_info() const noexcept { return devices_[0].device_info; }
    HeteroExpertStats stats() const noexcept;
    std::vector<HeteroDeviceStats> device_stats() const;
    std::string summary_json() const;

private:
    static constexpr std::size_t kMissing = SIZE_MAX;

    struct SlotEntry {
        std::size_t layer = kMissing;
        std::size_t expert = 0;
        std::uint64_t last_use = 0;
        std::uint64_t grace_until_step = 0;
        bool occupied = false;
        bool protected_hot = false;
    };

    struct ClassStorage {
        std::array<ggml_backend_buffer_t, 3> buffers{nullptr, nullptr, nullptr};
        std::array<ggml_tensor *, 3> banks{nullptr, nullptr, nullptr};
        std::array<std::array<ggml_backend_buffer_t, 2>, 3> scale_buffers{};
        std::array<std::array<ggml_tensor *, 2>, 3> scale_banks{};
        std::array<std::array<std::size_t, 2>, 3> scale_rows{};
        std::vector<SlotEntry> entries;
        std::size_t slots = 0;
        std::size_t occupied_count = 0;
        std::size_t guard_slot = 0;
        std::size_t protected_cap = 0;
        std::size_t protected_count = 0;
        std::array<std::size_t, 3> role_bytes{};
        std::size_t stride = 0;
        bool metal_direct_shared = false;
        std::array<unsigned char *, 3> metal_role_ptrs{nullptr, nullptr, nullptr};
    };

    struct ResidentLayerStorage {
        std::array<ggml_backend_buffer_t, 3> buffers{nullptr, nullptr, nullptr};
        std::array<ggml_tensor *, 3> tensors{nullptr, nullptr, nullptr};
        std::array<std::array<ggml_backend_buffer_t, 2>, 3> scale_buffers{};
        std::array<std::array<ggml_tensor *, 2>, 3> scale_tensors{};
        std::uint64_t total_bytes = 0;
    };

    struct DeviceState {
        ggml_backend_t gpu_backend = nullptr;
        ggml_backend_buffer_type_t gpu_buft = nullptr;
        std::int32_t device_index = 0;
        DeviceInfo device_info{};
        DeviceVramBudgetPlan vram_budget{};
        DeviceSlotPoolPlan pool_plan{};
        HeteroVramPolicy effective_vram_policy = HeteroVramPolicy::lru;
        double vram_residency_ratio = 0.0;
        bool cold_cpu_active = false;
        bool is_metal_uma = false;
        std::vector<std::size_t> owned_layers;
        std::vector<std::size_t> resident_layers;
        std::vector<std::size_t> paged_layers;
        std::uint64_t owned_expert_bytes = 0;
        ggml_context * probe_ctx = nullptr;
        ggml_backend_buffer_t probe_buf = nullptr;
        std::vector<std::array<ggml_tensor *, 3>> probe_tensors; // indexed by phys_layer
        std::vector<std::array<std::array<ggml_tensor *, 2>, 3>> probe_scales; // indexed by phys_layer
        ggml_context * resident_ctx = nullptr;
        std::vector<ResidentLayerStorage> resident_storage; // indexed by phys_layer
        ggml_context * bank_ctx = nullptr;
        ggml_backend_buffer_t paged_scalar_buf = nullptr;
        std::vector<std::array<std::array<ggml_tensor *, 2>, 3>> paged_scalar_scales; // indexed by phys_layer
        std::vector<ClassStorage> classes;
        std::vector<SlotPool::ReadPinLease> pinned_hs_leases;
        HeteroDeviceStats dev_stats{};
    };

    struct WorkerBounce {
        AllocationLedger::Allocation alloc;
        unsigned char * aligned = nullptr;
        std::size_t usable = 0;
    };

    struct MissPlan {
        std::size_t expert = 0;
        std::size_t victim = kMissing;
        std::size_t prefetched_staging_slot = kMissing;
        bool is_p2_promotion = false;
        bool retain_hs = true;
        bool prefer_warm_hs = false;
    };

    struct CoalescedSubItem {
        std::size_t staging_slot = 0;
        std::size_t item_idx = 0;
        std::size_t expert = 0;
        std::uint8_t role_idx = 0;
        std::uint64_t rel_offset = 0;
        std::size_t bytes = 0;
        unsigned char * direct_dst = nullptr;
    };

    struct CoalescedReadGroup {
        std::uint32_t shard = 0;
        std::uint64_t offset = 0;
        std::size_t span_bytes = 0;
        std::vector<CoalescedSubItem> items;
    };

    struct WaveTask {
        std::size_t staging_slot = 0;
        std::size_t item_idx = 0;
        std::size_t expert = 0;
        std::uint8_t is_hs_hit = 0;
        std::uint8_t role_idx = 0;
        unsigned char * direct_dst = nullptr; // Non-null: read directly into Host HS (0 staging, 0 H2D)
        std::size_t coalesced_group_idx = kMissing; // Non-kMissing: execute wave_coalesced_groups_[idx]
    };

    struct PrefetchReadyEntry {
        std::size_t expert = 0;
        std::size_t staging_slot = 0;
        bool from_hs = false;
    };

    static void cold_cpu_callback(ggml_tensor * output, int thread, int threads, void * userdata) noexcept;
    void evaluate_cold_cpu(ggml_tensor * output, std::size_t layer) noexcept;

    void init_probe_tensors();
    void free_probe_tensors() noexcept;
    void build_coalesced_groups(std::size_t layer,
                                const std::vector<WaveTask> & nvme_tasks,
                                std::vector<CoalescedReadGroup> & out_groups) const;
    bool use_direct_io_for_phase(HeteroBatchPhase phase) const noexcept;
    void record_phase_io(HeteroBatchPhase phase, bool is_direct,
                         std::uint64_t reqs, std::uint64_t bytes) const noexcept;
    void execute_coalesced_group(std::size_t worker_idx, const CoalescedReadGroup & grp);
    void read_role_from_source(std::size_t layer, std::size_t expert, std::size_t role_idx,
                               unsigned char * dst_staging, unsigned char * dst_hs,
                               std::size_t bytes, std::size_t worker_idx,
                               bool use_direct, HeteroBatchPhase phase) const;
    void launch_cold_nvme_into_lease(std::size_t il, std::size_t dev_idx, std::size_t cid,
                                     const std::vector<std::int32_t> & cold_ids,
                                     const SlotPool::DecodeLease & lease,
                                     const std::vector<std::uint8_t> & pre_ready,
                                     bool async);
    void wait_cold_nvme_wave(bool rethrow);
    double compute_occupied_residency_ratio() const noexcept;
    double compute_capacity_residency_ratio() const noexcept;
    void record_p0_io_sample(std::uint64_t service_ns, std::size_t nvme_exps) noexcept;
    void compute_p0_io_percentiles(double & out_p50, double & out_p95) const noexcept;
    void maybe_promote_to_protected(const DeviceState & dev, ClassStorage & cls,
                                    std::size_t slot, std::size_t il, std::size_t expert);
    std::size_t select_vram_victim(const DeviceState & dev, ClassStorage & cls, std::size_t il,
                                   bool allow_grace_override,
                                   bool * out_overrode_grace = nullptr) const;
    std::uint16_t coldest_vram_freq(const ClassStorage & cls, std::size_t il,
                                    bool respect_grace) const noexcept;
    void decay_frequencies() noexcept;

    void worker_loop(std::size_t worker_idx) noexcept;
    void execute_wave_task(std::size_t worker_idx, const WaveTask & task);
    void launch_prefetch_for_layer(std::size_t next_il);
    void finish_prefetch_wave(bool collect_ready) noexcept;
    void stop_workers() noexcept;
    void notify_p0_idle_all() noexcept;
    void start_hs_warmer(std::uint64_t paged_expert_bytes);
    void hs_warmer_loop() noexcept;
    void stop_hs_warmer() noexcept;
    void register_pinned_hs(std::optional<std::uint64_t> mem_avail_opt) noexcept;
    bool sync_all_pinned_devices() noexcept;
    void unregister_pinned_hs() noexcept;
    void cleanup() noexcept;

    std::shared_ptr<const ExpertSource> source_;
    HeteroExpertConfig config_{};
    bool cold_cpu_active_ = false;
    std::vector<DeviceState> devices_;
    std::vector<std::size_t> layer_owner_;     // phys_layer -> devices_ index (kMissing for dense layers)
    std::vector<std::size_t> virtual_to_phys_; // virt_layer -> phys_layer
    std::size_t first_moe_virt_layer_ = kMissing;

    ggml_context * host_ctx_ = nullptr;
    ggml_backend_buffer_t slot_map_buf_ = nullptr;
    ggml_backend_buffer_t staging_buf_ = nullptr;
    ggml_backend_buffer_t pinned_ctrl_buf_ = nullptr;
    std::int32_t * pinned_ids_ptr_ = nullptr;
    std::size_t pinned_ids_cap_ = 0;
    std::vector<std::int32_t *> pinned_slotmap_ptrs_;          // indexed by virt_layer (optional pinned DMA mirror)
    unsigned char * staging_base_ = nullptr;
    std::size_t staging_slot_stride_ = 0;
    std::size_t staging_slots_ = 0;
    std::size_t demand_slots_ = 0;
    std::size_t pf_bank_slots_ = 0;

    // Optional per-worker 4 KiB-aligned O_DIRECT bounce buffers.
    std::shared_ptr<AllocationLedger> io_ledger_;
    std::vector<WorkerBounce> worker_bounces_;

    // Shared global Host HS RAM SlotPool (optional; v1.5.1 Cold/Warm 2Q tiering).
    std::shared_ptr<AllocationLedger> host_hs_ledger_;
    std::unique_ptr<SlotPool> host_hs_pool_;

    // Direction 2: P2 background low-priority sequential Host HS warmer.
    bool auto_opt_enabled_ = false;
    bool hs_warmer_explicit_ = false;
    HeteroHsWarmerMode hs_warmer_mode_ = HeteroHsWarmerMode::auto_select;
    std::thread hs_warmer_thread_;
    mutable std::mutex hs_warmer_mutex_;
    std::condition_variable hs_warmer_cv_;
    std::atomic<bool> hs_warmer_stop_{false};
    bool hs_warmer_active_ = false;
    std::atomic<bool> hs_warmer_completed_{false};
    std::atomic<std::uint64_t> hs_warmer_experts_{0};
    std::atomic<std::uint64_t> hs_warmer_bytes_{0};
    std::atomic<std::uint64_t> hs_warmer_yields_{0};
    std::atomic<std::uint64_t> hs_warmer_ns_{0};
    std::atomic<std::uint64_t> last_p0_activity_ns_{0};

    // Direction 3: Bounded pinned Host HS direct-DMA registration (HIP/CUDA via dynamic dlopen).
    struct PinnedHsSpan {
        void * ptr = nullptr;
        std::size_t bytes = 0;
    };
    struct PinnedHsRoleRange {
        const unsigned char * begin = nullptr;
        const unsigned char * end = nullptr;
    };
    std::optional<std::uint64_t> pinned_hs_cap_bytes_;
    bool pinned_hs_explicit_ = false;
    void * pinned_hs_dl_handle_ = nullptr;
    int (*pinned_hs_reg_fn_)(void *, std::size_t, unsigned int) = nullptr;
    int (*pinned_hs_unreg_fn_)(void *) = nullptr;
    int (*pinned_hs_sync_fn_)() = nullptr;
    int (*pinned_hs_get_dev_fn_)(int *) = nullptr;
    int (*pinned_hs_set_dev_fn_)(int) = nullptr;
    int (*pinned_hs_get_dev_count_fn_)(int *) = nullptr;
    int (*pinned_hs_get_last_err_fn_)() = nullptr;
    std::vector<PinnedHsSpan> pinned_hs_spans_;
    std::vector<std::array<PinnedHsRoleRange, 3>> pinned_hs_class_ranges_;

    // Optional ColdExpertExecutor (CpuColdExecutor by default) & per-layer pending decode cold state.
    std::unique_ptr<ColdExpertExecutor> cold_executor_;
    std::size_t max_cold_batch_tokens_ = 1;
    std::optional<SlotPool::DecodeLease> cold_lease_;
    std::size_t cold_pending_layer_ = kMissing;
    std::size_t cold_pending_count_ = 0;
    std::size_t cold_pending_n_tokens_ = 0;
    std::size_t cold_pending_top_k_ = 0;
    bool cold_wave_in_flight_ = false;
    std::size_t cold_wave_layer_ = kMissing;
    std::size_t cold_wave_nvme_count_ = 0;
    std::size_t cold_wave_stride_ = 0;
    std::size_t cold_wave_active_roles_ = 0;
    std::uint64_t cold_wave_launch_ns_ = 0;
    std::vector<std::int32_t> cold_ids_scratch_;
    std::vector<std::int32_t> cold_phys_slot_for_rank_;
    std::vector<std::int32_t> cold_p1_slots_;
    std::vector<std::uint8_t> cold_p1_ranks_;
    std::vector<std::int32_t> cold_p2_slots_;
    std::vector<std::uint8_t> cold_p2_ranks_;
    std::vector<std::int32_t> cold_p1_matrix_;
    std::vector<std::int32_t> cold_p2_matrix_;
    std::size_t cold_p1_active_count_ = 0;
    std::size_t cold_p2_active_count_ = 0;
    std::vector<std::int32_t> cold_slot_by_expert_;
    std::vector<std::uint8_t> cold_p1_by_expert_;
    std::vector<std::uint8_t> is_cold_expert_;
#ifdef __linux__
    struct ColdUringSlot {
        std::size_t group_idx = kMissing;
        std::size_t head = 0;
        std::size_t need_end = 0;
        std::size_t read_len = 0;
        unsigned char * buf_ptr = nullptr;
        bool direct_into_dst = false;
    };
    bool cold_wave_uring_active_ = false;
    bool cold_wave_uring_use_direct_ = false;
    std::size_t cold_wave_uring_next_g_ = 0;
    std::size_t cold_wave_uring_in_flight_ = 0;
    std::vector<ColdUringSlot> cold_uring_slots_;
    std::vector<std::size_t> cold_uring_free_slots_;
#endif

    std::vector<ggml_tensor *> slot_maps_;                     // indexed by virt_layer (nullptr for dense)
    std::vector<std::int32_t *> host_slot_map_ptrs_;           // indexed by virt_layer
    std::vector<std::vector<std::int32_t>> phys_slot_maps_;    // indexed by phys_layer -> [layer_experts(phys)]
    std::unordered_map<const ggml_tensor *, std::size_t> slot_map_to_layer_; // tensor -> virt_layer
    std::vector<std::vector<std::size_t>> layer_slots_;
    // Best-effort atomic VRAM residency bitmap used ONLY for background P2 prefetch
    // deduplication (never for GPU H2D completion synchronization); lazily allocated only
    // when ss_prefetch is configured and not explicitly disabled.
    std::unique_ptr<std::atomic<std::uint8_t>[]> vram_resident_flags_;
    std::size_t vram_resident_layers_ = 0;
    std::size_t vram_resident_stride_ = 0;

    void set_vram_resident_flag(std::size_t phys_layer, std::size_t expert, bool present) noexcept {
        if (vram_resident_flags_ && phys_layer < vram_resident_layers_ && expert < vram_resident_stride_) {
            vram_resident_flags_[phys_layer * vram_resident_stride_ + expert].store(
                present ? 1U : 0U, std::memory_order_release);
        }
    }
    bool is_vram_resident_atomic(std::size_t phys_layer, std::size_t expert) const noexcept {
        if (vram_resident_flags_ && phys_layer < vram_resident_layers_ && expert < vram_resident_stride_) {
            return vram_resident_flags_[phys_layer * vram_resident_stride_ + expert].load(
                       std::memory_order_acquire) != 0U;
        }
        return false;
    }
    std::vector<std::vector<std::uint16_t>> expert_freq_;
    std::vector<std::vector<std::uint64_t>> cs_cooldown_until_step_;
    std::vector<std::vector<std::int32_t>> last_routed_;
    std::uint64_t clock_ = 0;
    std::uint64_t decode_steps_ = 0;

    // Scratch buffers reused across copy callbacks (zero per-token heap allocation).
    std::vector<std::int32_t> ids_buf_;
    std::vector<std::uint32_t> seen_gen_;
    std::vector<std::uint32_t> batch_hits_scratch_;
    std::vector<std::uint8_t> batch_last_tok_scratch_;
    std::uint32_t current_gen_ = 0;
    std::vector<std::int32_t> unique_experts_;
    std::vector<MissPlan> miss_plans_;
    std::vector<std::size_t> demand_miss_indices_;

    // Persistent worker pool for parallel demand waves & optional L+1 lookahead.
    std::size_t worker_count_ = 0;
    std::vector<std::thread> workers_;
    std::mutex wave_mutex_;
    std::mutex wave_err_mutex_;
    std::condition_variable wave_cv_;
    std::condition_variable wave_done_cv_;
    std::uint64_t wave_gen_ = 0;
    std::size_t wave_remaining_ = 0;
    bool workers_stop_ = false;
    bool wave_is_prefetch_ = false;
    HeteroBatchPhase wave_phase_ = HeteroBatchPhase::unknown;
    bool wave_use_direct_ = false;
    std::size_t wave_layer_ = 0;
    std::size_t wave_device_id_ = 0;
    std::size_t wave_class_id_ = 0;
    std::size_t wave_item_count_ = 0;
    std::vector<WaveTask> wave_tasks_;
    std::atomic<std::size_t> wave_next_task_{0};
    std::atomic<std::uint8_t> pf_cancel_{0};
    std::unique_ptr<std::atomic<std::uint8_t>[]> wave_ready_;
    std::unique_ptr<std::atomic<std::uint8_t>[]> wave_roles_left_;
    std::unique_ptr<std::atomic<std::uint8_t>[]> wave_from_hs_;
    std::vector<std::uint8_t> wave_issued_;
    std::vector<SlotPool::PrefetchLease> wave_retain_leases_;
    std::vector<std::array<unsigned char *, 3>> wave_metal_dst_ptrs_;
    bool wave_use_metal_direct_ = false;
    std::exception_ptr wave_error_;

    struct PrefetchBankState {
        ggml_backend_t upload_backend = nullptr;
        ggml_backend_event_t upload_event = nullptr;
        bool upload_pending = false;
    };

    bool pf_in_flight_ = false;
    std::size_t pf_target_layer_ = kMissing;
    std::size_t pf_active_bank_ = 0;
    std::array<PrefetchBankState, 2> pf_banks_{};
    std::vector<std::size_t> pf_cand_experts_;
    std::size_t pf_ready_layer_ = kMissing;
    std::vector<PrefetchReadyEntry> pf_ready_entries_;

    bool finalized_ = false;
    HeteroProbeMode probe_mode_ = HeteroProbeMode::paged_all;
    bool all_strong_uma_ = true;
    bool uma_host_hs_override_ = false;
    std::uint64_t total_owned_expert_bytes_ = 0;
    DesktopEnvironmentProbe resolved_probe_{};
    ResolvedDesktopVramGuard resolved_guard_{};
    std::vector<std::uint64_t> effective_max_chunks_;
    std::vector<bool> phys_is_resident_;       // indexed by phys_layer
    std::size_t safe_ubatch_limit_ = kMissing; // kMissing = unlimited
    bool use_io_uring_ = false;
    std::size_t uring_qd_ = 32;
#ifdef __linux__
    std::unique_ptr<IoUringRing> hetero_uring_;
#endif
    std::vector<CoalescedReadGroup> wave_coalesced_groups_;
    std::vector<std::vector<unsigned char>> uring_bounces_;
    std::vector<std::int32_t> resident_obs_buf_;
    std::uint64_t pf_window_completed_ = 0;
    std::uint64_t pf_window_consumed_ = 0;
    std::uint64_t pf_gate_cooldown_ = 0;
    std::size_t pf_ready_stride_ = 0;
    std::size_t pf_ready_consumed_count_ = 0;

    HeteroBatchPhase batch_phase_ = HeteroBatchPhase::unknown;
    std::uint64_t batch_first_pos_ = 0;
    std::int32_t batch_first_token_ = -1;
    std::vector<std::int32_t> batch_seq_ids_;
    std::vector<std::uint64_t> batch_positions_;
    std::vector<std::int32_t> batch_token_ids_;
    IoDirectMode direct_io_mode_ = IoDirectMode::off;

    RouterSignalTap router_signal_tap_;
    std::unique_ptr<RouterSignalFileRecorder> router_signal_recorder_;
    std::vector<float> router_signal_buf_;
    std::vector<std::uint8_t> router_signal_tier_buf_;
    std::vector<std::uint8_t> router_signal_rmask_buf_;

    // Cross-layer SS -> HS predictor (opt-in, zero cb_eval).
    SsPrefetchConfig ss_prefetch_cfg_{};
    std::unique_ptr<BypassPrefetchRing> bypass_prefetch_ring_;
    std::unique_ptr<SsPrefetchController> ss_prefetch_controller_;
    bool ss_prefetch_disabled_by_gate_ = false;
    std::atomic<std::uint32_t> p0_active_io_{0};
    bool cold_wave_p0_active_ = false;
    std::atomic<bool> cold_wave_p0_released_{true};
    std::uint64_t cold_wave_p0_start_ns_ = 0;
    std::atomic<std::uint64_t> cold_wave_io_done_ns_{0};
    std::uint64_t token_begin_ns_ = 0;
    std::uint64_t token_p0_wait_ns_ = 0;
    std::uint64_t token_p0_io_service_ns_ = 0;
    std::uint64_t token_p0_nvme_experts_ = 0;
    std::uint64_t token_reqs_start_ = 0;
    std::uint64_t token_nvme_reads_start_ = 0;
    std::uint64_t total_model_experts_ = 0;
    std::uint64_t resident_model_experts_ = 0;
    std::vector<double> p0_io_ms_samples_;
    std::vector<std::uint8_t> cold_already_ready_scratch_;
    EnvClass env_class_ = EnvClass::type_c;
    bool env_host_hs_usable_ = false;
    std::string env_policy_reason_;

    mutable std::atomic<std::uint64_t> prefill_direct_reads_{0};
    mutable std::atomic<std::uint64_t> prefill_direct_bytes_{0};
    mutable std::atomic<std::uint64_t> prefill_buffered_reads_{0};
    mutable std::atomic<std::uint64_t> prefill_buffered_bytes_{0};
    mutable std::atomic<std::uint64_t> decode_direct_reads_{0};
    mutable std::atomic<std::uint64_t> decode_direct_bytes_{0};
    mutable std::atomic<std::uint64_t> decode_buffered_reads_{0};
    mutable std::atomic<std::uint64_t> decode_buffered_bytes_{0};
    mutable std::atomic<std::uint64_t> other_direct_reads_{0};
    mutable std::atomic<std::uint64_t> other_direct_bytes_{0};
    mutable std::atomic<std::uint64_t> other_buffered_reads_{0};
    mutable std::atomic<std::uint64_t> other_buffered_bytes_{0};

    // Always-on lightweight per-physical-layer decode hit-rate statistics.
    std::vector<HeteroLayerDecodeStats> layer_decode_stats_;

    // Opt-in lightweight stage markers & optional ROCTX / Chrome Trace timeline export.
    // Disabled by default (zero extra timing calls on uninstrumented throughput runs).
    struct TraceEvent {
        const char * name = "";
        std::uint64_t ts_ns = 0;
        std::uint64_t dur_ns = 0;
        std::uint32_t layer = 0;
        std::uint16_t misses = 0;
        std::uint8_t is_decode = 0;
    };
    bool stage_trace_enabled_ = false;
    bool roctx_enabled_ = false;
    std::string trace_out_path_;
    std::uint64_t trace_origin_ns_ = 0;
    std::uint64_t phase_start_ns_ = 0;
    std::uint64_t last_cb_exit_ns_ = 0;
    bool cb_seen_in_step_ = false;
    std::vector<TraceEvent> trace_events_;
    static constexpr std::size_t kMaxTraceEvents = 16384;
    void * roctx_dl_handle_ = nullptr;
    int (*roctx_range_push_fn_)(const char *) = nullptr;
    int (*roctx_range_pop_fn_)() = nullptr;
    void (*roctx_mark_fn_)(const char *) = nullptr;
    void record_trace_event(const char * name, std::uint64_t start_ns, std::uint64_t end_ns,
                            std::size_t layer, std::size_t misses, bool is_decode) noexcept;
    void write_chrome_trace_if_configured() const noexcept;

    HeteroExpertStats stats_{};
    bool has_failure_ = false;
    Failure last_failure_ = Failure::compute;
    std::string last_error_;
};

} // namespace ppr
