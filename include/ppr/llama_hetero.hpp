#pragma once

#include "ppr/device_backend.hpp"
#include "ppr/device_slot_pool.hpp"
#include "ppr/elastic_kv_tail.hpp"
#include "ppr/hotspot_profile.hpp"
#include "ppr/instance_dispatch.hpp"
#include "ppr/spec_adaptive_draft.hpp"
#include "ppr/expert_buffer.hpp"
#include "ppr/expert_source.hpp"
#include "ppr/kv_budget_broker.hpp"
#include "ppr/runtime_config.hpp"
#include "ppr/slot_pool.hpp"
#ifdef __linux__
#include "ppr/io_uring_ring.hpp"
#endif

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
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

// Unified device-identity + VRAM reading shared across KV planning, HeteroExperts allocation,
// and MTP/margin recommendations (A-P0-3).
struct LiveDeviceVramReading {
    std::uint64_t total_bytes = 0;
    std::uint64_t api_free_bytes = 0;
    std::uint64_t sysfs_free_bytes = 0;
    std::uint64_t effective_free_bytes = 0;
    bool is_uma = false;
    bool sysfs_available = false;
    bool sysfs_matched_by_pci = false;
    bool sysfs_identity_ambiguous = false;
    std::string pci_bus_id;
    std::string sysfs_card;
};

// Authoritative live VRAM query: reads ggml_backend_dev_get_props() (including exact PCI bus ID
// when provided), cross-checks Linux DRM sysfs on discrete GPUs (min(api_free, sysfs_free)),
// and clamps strong UMA devices against live OS available RAM.
LiveDeviceVramReading query_effective_device_vram(
    ggml_backend_dev_t dev,
    bool allow_approx_sysfs_fallback = true) noexcept;

// A-P0-1: Pure constraint descriptor & rebalancer for raising the minimum safe_ubatch across
// bank classes without exceeding the device's paged VRAM hard budget.
struct BankClassSlotConstraint {
    bool active = false;
    std::size_t current_slots = 0;
    std::size_t min_slots = 0;           // hard minimum (max_top_k)
    std::size_t max_slots = 0;           // min(owned_experts_in_class, chunk_cap_usable_slots)
    std::size_t layer_experts = 0;       // whole-layer threshold (max_layer_experts_in_class)
    std::size_t top_k = 1;               // max_top_k
    std::uint64_t weight = 1;            // proportional tie-break weight (owned_layers * stride)
};

struct BankClassRebalanceResult {
    bool rebalanced = false;
    std::size_t old_min_ubatch = 0;      // SIZE_MAX means unrestricted (all classes >= layer_experts)
    std::size_t new_min_ubatch = 0;
    std::uint64_t old_total_bytes = 0;
    std::uint64_t new_total_bytes = 0;
    std::vector<std::size_t> slots;
    std::vector<std::uint64_t> class_bytes;
};

BankClassRebalanceResult rebalance_bank_class_slots_for_ubatch(
    const std::vector<BankClassSlotConstraint> & classes,
    std::uint64_t fixed_bytes,
    std::uint64_t budget_bytes,
    std::size_t external_ubatch_cap,
    const std::function<std::uint64_t(std::size_t, std::size_t, bool &)> & measure_class);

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

enum class AsyncOverlapLevel : std::uint8_t {
    level_0_bypass = 0,         // paged_layers == 0 or async_overlap == off
    level_1_h2d_only = 1,       // Type C dGPU where VRAM + Host HS >= 100% experts
    level_2a_uma_storage = 2,   // Type B UMA with paged_layers > 0 (Level-A only)
    level_2b_full_pipeline = 3, // Type C dGPU with VRAM + Host HS < 100% experts (Level-A + Level-B)
};

inline const char * async_overlap_level_name(AsyncOverlapLevel level) noexcept {
    switch (level) {
        case AsyncOverlapLevel::level_0_bypass: return "level_0_bypass";
        case AsyncOverlapLevel::level_1_h2d_only: return "level_1_h2d_only";
        case AsyncOverlapLevel::level_2a_uma_storage: return "level_2a_uma_storage";
        case AsyncOverlapLevel::level_2b_full_pipeline: return "level_2b_full_pipeline";
        default: return "level_0_bypass";
    }
}

struct HeteroDeviceLedgerInput {
    std::uint64_t model_resident_non_expert_bytes = 0;
    std::uint64_t kv_and_ssm_bytes = 0;
    std::uint64_t compute_workspace_bytes = 0;
    std::uint64_t driver_misc_reserve_bytes = 0; // 0 = auto per backend/topology
    std::uint64_t extra_vram_reserve_bytes = 0;  // additive per-device reserve (e.g. built-in MTP KV + h_nextn_dev + compute)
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
    // Optional custom safety headroom (0 = auto from desktop_guard: 1536 MiB desktop, 256 MiB headless).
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
    // Explicit activation flags for non-Cold-CPU freq_2q anti-thrashing controls
    // (false preserves baseline behavior when parameters remain at defaults).
    bool freq2q_promo_hysteresis_explicit = false;
    bool freq2q_evict_cooldown_explicit = false;
    bool freq2q_promo_grace_explicit = false;
    bool freq2q_max_promo_per_layer_explicit = false;
    // When true, Prefill misses load into Probation for mandatory compute without promoting
    // into or demoting existing Decode Protected slots.
    bool prefill_protect_decode_hot = false;
    bool prefill_protect_decode_hot_explicit = false;
    // Enable HS Cold/Warm 2Q tiering + exclusive-leaning CS demotion/promotion hints under Cold-CPU.
    bool hs_cold_warm_tiering = true;
    // Enable heuristic L+1 lookahead pre-staging (Type 3 opt-in, default false).
    // Deprecated in v0.6.1 (legacy L+1 heuristic prefetch removed); kept as no-op for ABI/config compat.
    bool lookahead_prefetch = false;
    // Allow Cold-CPU cooperative decode execution (set false by engine for non-SiLU / biased / amax models).
    bool allow_cold_cpu = true;
    // Defer heavy VRAM/HS/staging allocation until llama_context::sched_reserve()
    // calls finalize_allocation() with exact KV/SSM and measured compute workspace reserves.
    bool defer_allocation = false;
    // Promote layers that fit net VRAM budget to native direct GPU tensors.
    bool enable_resident_layers = true;
    // Explicit paged floor percentage override (0 = auto, [20..95] = manual floor).
    std::uint32_t explicit_paged_floor_pct = 0;
    // Effective microbatch size used for paged working-set estimation (0 = topology default).
    std::uint32_t effective_ubatch = 512;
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
    // Optional deterministic desktop probe override for unit tests.
    const DesktopEnvironmentProbe * desktop_probe_override = nullptr;
    // Maximum concurrent sequences (llama_context_params::n_seq_max; 1 = single-stream).
    std::size_t n_seq_max = 1;
    // Direction 2: P2 background low-priority sequential Host HS warmer (nullopt = env PPR_HS_WARMER or auto).
    std::optional<HeteroHsWarmerMode> hs_warmer_mode;
    // Direction 3: Bounded pinned Host HS direct-DMA cap in bytes (nullopt = env PPR_PINNED_HS_CAP_MIB or auto; 0 = off).
    std::optional<std::uint64_t> pinned_hs_cap_bytes;
    // v0.6.0 Phase 1: Opt-in Elastic -c KV Tail-Borrowing (L2 VRAM Cache) config.
    ElasticKvTailConfig elastic_kv{};
    // v0.6.2 Step 1: L1<->L2 anti-pingpong eviction/demote policy (default true; env PPR_L1L2_ANTIPINGPONG).
    bool l1l2_antipingpong = true;
    // v0.6.2 Step 1: Opt-in lightweight hotspot expert ID profile path (env PPR_HOTSPOT_PROFILE).
    std::string hotspot_profile_path;
    // v0.6.2 Step 1: Pre-populate top hotspot experts into L1/L2 VRAM at startup when a profile loads.
    bool hotspot_prefill_vram = true;
    // v0.6.1 Phase 1.3: Native speculative decoding verification capacity (0 = disabled,
    // else D + 1 tokens clamped to <= kMaxDecodeBatchTokens = 16, so D <= 15).
    std::size_t spec_verify_max_tokens = 0;
    // v0.6.1 Phase 1.3: Allow mixed-precision Cold-CPU inside explicitly marked speculative
    // verification batches (default false = GPU-exact verification to protect draft acceptance).
    bool spec_cold_cpu = false;
    // v0.6.1 Phase 1.3: Extra VRAM headroom reserved on GPU 0 (e.g. -md draft model + draft KV).
    std::uint64_t extra_vram_reserve_bytes = 0;
    // Target device index for extra_vram_reserve_bytes (-1 = none/CPU-only draft, >= 0 = GPU device index).
    std::int32_t extra_vram_reserve_device = 0;
    // Optional per-instance dual-branch async H2D override (nullopt = resolve from config / PPR_ASYNC_DUAL_BRANCH).
    std::optional<AsyncOverlapMode> async_dual_branch;
    // v0.6.2 Step 5b: dGPU Vulkan dynamic async_h2d miss_bytes threshold (default 16 MiB).
    // 0 = always use transfer_queue; >0 = route small Host-RAM misses inline on compute_queue.
    std::uint64_t vk_async_h2d_min_bytes = 16ULL << 20;
    // Optional frozen per-instance resolved runtime config (prevents cross-instance global reads).
    std::optional<ResolvedRuntimeConfig> resolved_runtime_config;
};

// Pure per-layer routing policy for dynamic async_h2d (v0.6.2 Step 5b).
// HIP/CUDA have negligible stream launch overhead and always use their dedicated H2D stream
// when global async_h2d is active. dGPU Vulkan routes a layer to transfer_queue iff:
//   - min_bytes == 0 (explicit force), OR
//   - the layer has at least one cold NVMe miss (disk I/O overlap pays for queue sync), OR
//   - total demand H2D bytes for this layer >= min_bytes.
inline bool decide_layer_async_h2d(bool global_async_h2d_active,
                                   bool backend_uses_dynamic_threshold,
                                   std::uint64_t layer_miss_bytes,
                                   bool has_nvme_miss,
                                   std::uint64_t min_bytes) noexcept {
    if (!global_async_h2d_active) {
        return false;
    }
    if (!backend_uses_dynamic_threshold) {
        return true;
    }
    if (min_bytes == 0 || has_nvme_miss) {
        return true;
    }
    return layer_miss_bytes >= min_bytes;
}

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
    std::size_t owned_experts = 0;
    std::size_t resident_slots = 0;
    std::size_t paged_slots = 0;
    std::vector<std::uint32_t> resident_layer_ids = {};
    std::vector<std::uint32_t> paged_layer_ids = {};
    HeteroVramPolicy requested_vram_policy = HeteroVramPolicy::lru;
    std::uint64_t vram_residency_numerator = 0;
    std::uint64_t vram_residency_denominator = 0;
    std::uint64_t model_non_expert_bytes = 0;
    std::uint64_t kv_and_ssm_bytes = 0;
    std::uint64_t compute_workspace_bytes = 0;
    std::uint64_t driver_misc_reserve_bytes = 0;
    std::uint64_t extra_vram_reserve_bytes = 0; // A-P1-2: separated MTP / speculative runtime reserve
    std::uint64_t vram_budget_bytes = 0;
    std::uint64_t vram_allocated_bytes = 0;
    std::uint64_t resident_vram_bytes = 0;
    std::uint64_t paged_vram_bytes = 0;
    std::size_t vram_chunks = 0;
    std::size_t vram_slots = 0;
    double vram_residency_ratio = 0.0;
    double effective_vram_residency_ratio = 0.0;
    MemoryRegime memory_regime = MemoryRegime::Q1FullRes;
    std::uint32_t effective_paged_floor_pct = 0;
    double paged_residency_ratio = 1.0;
    std::uint64_t requests = 0;
    std::uint64_t vram_hits = 0;
    std::uint64_t vram_evictions = 0;
    std::uint64_t vram_promotions = 0;
    std::uint64_t cold_cpu_experts = 0;
    std::uint64_t cold_cpu_ns = 0;
    std::uint64_t cold_hs_routed_to_gpu = 0;
    std::uint64_t multi_seq_placed_to_gpu = 0;
    bool auto_direct_io_active = false;
    bool over_ram_disk_bound = false;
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
    bool aos_cache_active = false;
    bool aos_direct_io_active = false;
    std::uint64_t aos_reads = 0;
    std::uint64_t aos_direct_reads = 0;
    std::uint64_t aos_bytes = 0;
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
    std::uint64_t cold_hs_routed_to_gpu = 0;
    std::uint64_t multi_seq_placed_to_gpu = 0;
    bool auto_direct_io_active = false;
    bool over_ram_disk_bound = false;
    std::uint64_t copy_callbacks = 0;
    std::uint64_t sync_wait_ns = 0;
    std::uint64_t copy_ns = 0;
    std::uint64_t prepare_prefill_ns = 0;
    std::uint64_t prepare_prefill_groups = 0;
    std::uint64_t prepare_decode_ns = 0;
    std::uint64_t prepare_decode_groups = 0;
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
    // v0.5.0 3-level static gate & async overlap state.
    AsyncOverlapMode async_overlap_mode = AsyncOverlapMode::auto_select;
    AsyncOverlapMode async_h2d_mode = AsyncOverlapMode::auto_select;
    AsyncOverlapLevel async_overlap_level = AsyncOverlapLevel::level_0_bypass;
    bool async_h2d_active = false;
    std::uint64_t vk_async_h2d_min_bytes = 16ULL << 20;
    std::uint64_t vk_async_h2d_transfer_layers = 0;
    std::uint64_t vk_async_h2d_compute_layers = 0;
    std::uint64_t dual_branch_layers = 0;
    std::uint64_t dual_branch_skipped_hit = 0;
    std::uint64_t dual_branch_skipped_full_miss = 0;
    std::uint64_t per_role_h2d_submits = 0;
    // v0.6.0 Elastic KV Tail-Borrowing (L2 VRAM Cache) stats.
    bool elastic_kv_active = false;
    std::uint32_t elastic_kv_n_ctx = 0;
    std::uint32_t elastic_kv_floor_row = 0;
    std::uint32_t elastic_kv_active_limit = 0;
    std::uint32_t elastic_kv_total_slices = 0;
    std::uint32_t elastic_kv_borrowed_slices_now = 0;
    std::uint32_t elastic_kv_total_net_slots = 0;
    std::uint32_t elastic_kv_borrowed_slots_now = 0;
    std::uint64_t elastic_kv_borrowable_bytes = 0;
    std::uint64_t elastic_l2_hits = 0;
    std::uint64_t elastic_l2_demotes = 0;
    std::uint64_t elastic_l2_evictions = 0;
    std::uint64_t elastic_l2_invalidated_entries = 0;
    std::uint64_t elastic_l2_d2d_bytes = 0;
    std::uint64_t elastic_l2_d2d_ns = 0;
    std::uint64_t elastic_l2_promote_bytes = 0;
    std::uint64_t elastic_l2_demote_bytes = 0;
    std::uint64_t elastic_l2_decode_promotes = 0;
    std::uint64_t elastic_l2_decode_demotes = 0;
    std::uint64_t elastic_l2_decode_promote_bytes = 0;
    std::uint64_t elastic_l2_decode_demote_bytes = 0;
    std::uint64_t elastic_l2_decode_promote_dev_ns = 0;
    std::uint64_t elastic_l2_decode_demote_dev_ns = 0;
    std::uint64_t elastic_l2_pingpong_promotes = 0;
    std::uint64_t elastic_l2_demote_skipped_cold = 0;
    std::uint64_t l1_cold_recycled = 0;
    std::uint64_t hotspot_profile_loaded_entries = 0;
    std::uint64_t hotspot_prefill_l1_experts = 0;
    std::uint64_t hotspot_prefill_l2_experts = 0;
    std::uint64_t elastic_yield_events = 0;
    std::uint64_t elastic_single_slice_yields = 0;
    std::uint64_t elastic_multi_slice_yields = 0;
    std::uint64_t elastic_reclaim_events = 0;
    std::uint64_t elastic_whole_buffer_reclaims = 0;
    std::uint64_t elastic_sync_barriers = 0;
    std::uint64_t elastic_stale_gen_rejections = 0;
    std::uint64_t elastic_single_yield_ns_max = 0;
    std::uint64_t elastic_multi_yield_ns_max = 0;
    double elastic_single_yield_p95_ms = 0.0;
    double elastic_multi_yield_p95_ms = 0.0;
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

// A-P1-2: Calibrated MTP secondary-context compute + runtime pool reserve (based on b13362 HIP/CUDA
// stage-boundary VRAM ledger: static MTP graph ~228 MiB, secondary runtime scratch pool +150..224 MiB,
// ngram verify-shape pool +63 MiB on discrete GPUs).
struct MtpReserveEstimate {
    std::uint64_t static_compute_bytes = 0;
    std::uint64_t runtime_pool_bytes = 0;
    std::uint64_t total_compute_and_pool_bytes() const noexcept {
        return capacity_add(static_compute_bytes, runtime_pool_bytes);
    }
};

inline MtpReserveEstimate compute_calibrated_mtp_compute_reserve(std::uint64_t main_compute_meas_bytes,
                                                                 std::uint32_t spec_max_draft,
                                                                 bool is_uma) noexcept {
    MtpReserveEstimate est{};
    const std::uint64_t scaled = (main_compute_meas_bytes / 5ULL) * 3ULL + ((main_compute_meas_bytes % 5ULL) * 3ULL) / 5ULL;
    est.static_compute_bytes = std::clamp<std::uint64_t>(scaled, 224ULL << 20, 448ULL << 20);
    if (!is_uma) {
        // Discrete GPU runtime scratch pool (ggml_cuda_pool_leg / hipBLAS) for secondary MTP context,
        // plus extra verify-shape pool when combined with deeper speculative drafting (e.g. combo ngram+MTP).
        est.runtime_pool_bytes = (spec_max_draft > 2U) ? (224ULL << 20) : (160ULL << 20);
    }
    return est;
}

inline std::uint64_t compute_spec_verify_pool_reserve(std::uint32_t spec_max_draft, bool is_uma) noexcept {
    if (is_uma || spec_max_draft == 0U) {
        return 0ULL;
    }
    // Non-MTP speculative decoding (e.g. ngram-mod) allocates extra verify-shape runtime pool (~63 MiB measured).
    return 64ULL << 20;
}

// Calibrated discrete-GPU runtime pool reserve for Native Sparse Streaming KV.
// Non-VMM GPU allocators (e.g. ROCm ggml_cuda_pool_leg) accumulate temporary indexer/top-k and sub-chunk
// graph allocations during monotonic long-context Prefill (0 -> 128K/200K/512K) without freeing smaller
// prior chunks until allocation failure. Keeps DRM strictly below the desktop redline while preserving
// maximum MoE VRAM residency, and retains extra cushion when headless or running small Prefill ubatch.
inline std::uint64_t compute_streaming_kv_runtime_pool_reserve(std::uint64_t kv_size,
                                                               std::uint32_t q_sub,
                                                               std::uint64_t dev_total_vram_bytes,
                                                               bool is_uma,
                                                               bool desktop_guard_active = true,
                                                               std::uint32_t n_ubatch = 512u) noexcept {
    if (is_uma || kv_size == 0ULL) {
        return 0ULL;
    }
    constexpr std::uint64_t kMiB = 1ULL << 20;
    // Empirical G=4 ub=256/512 post-ready growth is +166..411 MiB (largely covered by compute + drv
    // reserves); smaller ubatch (<= 64) reaches ~587 MiB and G=16 q_sub<4 reaches ~870 MiB.
    // Retain extra pool cushion when headless (no 1536 MiB desktop cushion) or when n_ubatch <= 64.
    const std::uint64_t base_pool = (!desktop_guard_active || n_ubatch <= 64u)
        ? (384ULL * kMiB)
        : (128ULL * kMiB);
    const std::uint64_t ctx_units = kv_size / 65536ULL;
    const std::uint64_t ctx_term = std::min<std::uint64_t>(ctx_units * (32ULL * kMiB), 128ULL * kMiB);
    const std::uint64_t low_qsub_term = (q_sub < 4u) ? (256ULL * kMiB) : 0ULL;
    std::uint64_t total = base_pool + ctx_term + low_qsub_term;
    if (dev_total_vram_bytes > 0ULL) {
        const std::uint64_t cap = (dev_total_vram_bytes * 3ULL) / 20ULL; // <= 15% of total VRAM
        if (total > cap) {
            total = cap;
        }
    }
    return total;
}

// A-P1-2: Post-warmup secondary VRAM reconciliation (advisory-only; never mutates live pools).
struct PostWarmupVramAuditResult {
    std::uint64_t ready_free_bytes = 0;
    std::uint64_t now_free_bytes = 0;
    std::uint64_t post_ready_growth_bytes = 0;
    std::uint64_t planned_runtime_reserve_bytes = 0;
    std::uint64_t underestimate_bytes = 0;
    std::uint64_t safety_headroom_bytes = 0;
    std::uint64_t advice_next_extra_reserve_bytes = 0;
    const char * status = "ok";
};

inline PostWarmupVramAuditResult evaluate_post_warmup_vram_audit(
    std::uint64_t ready_free_bytes,
    std::uint64_t now_free_bytes,
    std::uint64_t planned_runtime_reserve_bytes,
    std::uint64_t safety_headroom_bytes,
    std::uint64_t hard_floor_bytes = 512ULL << 20) noexcept {
    PostWarmupVramAuditResult r{};
    r.ready_free_bytes = ready_free_bytes;
    r.now_free_bytes = now_free_bytes;
    r.planned_runtime_reserve_bytes = planned_runtime_reserve_bytes;
    r.safety_headroom_bytes = safety_headroom_bytes;
    r.post_ready_growth_bytes = (ready_free_bytes > now_free_bytes) ? (ready_free_bytes - now_free_bytes) : 0ULL;
    r.underestimate_bytes = (r.post_ready_growth_bytes > planned_runtime_reserve_bytes)
        ? (r.post_ready_growth_bytes - planned_runtime_reserve_bytes)
        : 0ULL;
    if (now_free_bytes < hard_floor_bytes) {
        r.status = "low_headroom_warn";
    } else if (now_free_bytes < safety_headroom_bytes) {
        r.status = "within_guard_margin";
    } else {
        r.status = "ok";
    }
    if (now_free_bytes < safety_headroom_bytes) {
        const std::uint64_t deficit = safety_headroom_bytes - now_free_bytes;
        const std::uint64_t raw_adv = std::max(r.underestimate_bytes, deficit);
        constexpr std::uint64_t kAlign = 16ULL << 20;
        r.advice_next_extra_reserve_bytes = ((raw_adv + kAlign - 1ULL) / kAlign) * kAlign;
    }
    return r;
}

// A4: Full-model device-placement Adreno Vulkan quantized tensor risk audit summary
// (covers both non-expert tensors placed on Adreno Vulkan and MoE expert tensors assigned to Adreno Vulkan).
struct AdrenoQuantRiskSummary {
    std::size_t q4_k_expert = 0;
    std::size_t q4_k_non_expert = 0;
    std::size_t q6_k_expert = 0;
    std::size_t q6_k_non_expert = 0;
    std::size_t q8_0_expert = 0;
    std::size_t q8_0_non_expert = 0;
    std::size_t q2_k_expert = 0;
    std::size_t q2_k_non_expert = 0;
    std::size_t q3_k_expert = 0;
    std::size_t q3_k_non_expert = 0;
    std::size_t q5_k_expert = 0;
    std::size_t q5_k_non_expert = 0;
    std::size_t iq4_xs_expert = 0;
    std::size_t iq4_xs_non_expert = 0;
    std::size_t iq2_xxs_expert = 0;
    std::size_t iq2_xxs_non_expert = 0;
    std::size_t iq2_xs_expert = 0;
    std::size_t iq2_xs_non_expert = 0;
    std::size_t iq2_s_expert = 0;
    std::size_t iq2_s_non_expert = 0;
    std::size_t iq3_xxs_expert = 0;
    std::size_t iq3_xxs_non_expert = 0;
    std::size_t iq3_s_expert = 0;
    std::size_t iq3_s_non_expert = 0;
    std::size_t tq2_0_expert = 0;
    std::size_t tq2_0_non_expert = 0;
    std::size_t mxfp4_expert = 0;
    std::size_t mxfp4_non_expert = 0;

    void record_tensor(int ggml_type_id, bool is_expert) noexcept;

    std::size_t total_q4k_q6k() const noexcept {
        return q4_k_expert + q4_k_non_expert + q6_k_expert + q6_k_non_expert;
    }
    std::size_t total_unpatched_unpack8() const noexcept {
        return q8_0_expert + q8_0_non_expert +
               q2_k_expert + q2_k_non_expert +
               q3_k_expert + q3_k_non_expert +
               q5_k_expert + q5_k_non_expert +
               iq4_xs_expert + iq4_xs_non_expert +
               iq2_xxs_expert + iq2_xxs_non_expert +
               iq2_xs_expert + iq2_xs_non_expert +
               iq2_s_expert + iq2_s_non_expert +
               iq3_xxs_expert + iq3_xxs_non_expert +
               iq3_s_expert + iq3_s_non_expert +
               tq2_0_expert + tq2_0_non_expert +
               mxfp4_expert + mxfp4_non_expert;
    }
};

std::vector<std::string> format_adreno_quant_risk_warnings(const AdrenoQuantRiskSummary & summary,
                                                           bool has_adreno_q4k_ext,
                                                           bool has_full_unpack8_ext = false);
std::optional<std::string> format_adreno_integer_dot_hint(const AdrenoQuantRiskSummary & summary,
                                                          bool integer_dot_disabled);
bool has_vulkan_adreno_q4k_ext() noexcept;
bool has_vulkan_adreno_full_unpack8_ext() noexcept;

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
    ggml_tensor * miss_slot_map(std::size_t layer) const;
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
    std::uint64_t cold_cpu_topology_epoch() const noexcept { return cold_cpu_topology_epoch_; }
    std::uint64_t cold_cpu_device_mask() const noexcept { return cold_cpu_device_mask_; }
    bool cold_cpu_enabled_for_layer(std::size_t layer) const noexcept;
    bool async_h2d_active() const noexcept;
    bool async_h2d_dual_branch_enabled() const noexcept;
    bool async_h2d_dual_branch_enabled_for_layer(std::size_t layer) const noexcept;
    AsyncOverlapMode async_dual_branch_mode() const noexcept { return async_dual_branch_mode_; }
    std::uint64_t context_instance_id() const noexcept { return context_instance_id_; }
    bool dispatch_ops_frozen() const noexcept { return dispatch_ops_frozen_; }
    const MoeTransferOps & transfer_ops() const noexcept { return transfer_ops_; }
    BoundInstanceDispatchReceipt bound_dispatch_receipt() const;
    bool bind_test_device_evict_ops(std::size_t dev_idx, const MoeEvictOps & ops) noexcept;
    bool slot_rebalance_enabled() const noexcept { return slot_rebalance_enabled_; }
    bool metal_direct_shared_enabled() const noexcept { return metal_direct_shared_enabled_; }
    bool multi_seq_place_enabled() const noexcept { return multi_seq_place_enabled_; }
    std::uint64_t vk_async_h2d_min_bytes_value() const noexcept { return vk_async_h2d_min_bytes_; }
    const std::string & hotspot_profile_path_value() const noexcept { return hotspot_profile_path_; }
    bool hotspot_prefill_vram_enabled() const noexcept { return hotspot_prefill_vram_enabled_; }
    bool prefill_protect_decode_hot_enabled() const noexcept { return prefill_protect_decode_hot_enabled_; }
    const std::string & trace_out_path_value() const noexcept { return trace_out_path_; }
    bool stage_trace_enabled() const noexcept { return stage_trace_enabled_; }
    bool l2_device_timing_enabled() const noexcept { return l2_device_timing_enabled_; }
    bool route_block_trace_enabled() const noexcept { return route_block_trace_enabled_; }
    bool roctx_enabled() const noexcept { return roctx_enabled_; }
    bool cold_cpu_active() const noexcept { return cold_cpu_active_; }
    static AsyncOverlapMode resolve_async_dual_branch_mode(
        const std::optional<AsyncOverlapMode> & override_mode = std::nullopt) noexcept;
    ggml_tensor * merge_miss_branch(ggml_context * ctx,
                                    ggml_tensor * hot_experts,
                                    ggml_tensor * miss_experts) const;
    void clear_miss_branches() noexcept {
        for (auto & v : miss_branch_nodes_) {
            v.clear();
        }
    }
    void register_miss_branch_nodes(std::size_t layer, const std::vector<ggml_tensor *> & nodes) {
        if (layer >= miss_branch_nodes_.size()) {
            miss_branch_nodes_.resize(layer + 1);
        }
        miss_branch_nodes_[layer] = nodes;
    }
    std::size_t max_cold_cpu_batch_tokens() const noexcept { return max_cold_batch_tokens_; }
    std::size_t max_decode_batch_tokens() const noexcept {
        const std::size_t seq_lim = config_.n_seq_max > 1 ? config_.n_seq_max : 1U;
        const std::size_t spec_lim = config_.spec_verify_max_tokens > 1 ? config_.spec_verify_max_tokens : 1U;
        return std::min<std::size_t>(std::max(seq_lim, spec_lim), kMaxDecodeBatchTokens);
    }
    std::size_t spec_verify_max_tokens() const noexcept {
        return std::min<std::size_t>(config_.spec_verify_max_tokens, kMaxDecodeBatchTokens);
    }
    bool spec_cold_cpu_enabled() const noexcept { return config_.spec_cold_cpu; }
    void flush_current_spec_verify_ubatch() noexcept {
        if (!spec_verify_recording_) {
            return;
        }
        if (!has_failure_ && spec_verify_ubatch_tokens_ > 0U) {
            const std::uint64_t cur_misses = stats_.requests >= stats_.vram_hits
                ? (stats_.requests - stats_.vram_hits) : 0U;
            const std::uint64_t d_misses = cur_misses >= spec_verify_start_misses_
                ? (cur_misses - spec_verify_start_misses_) : 0U;
            const std::uint64_t d_h2d = stats_.h2d_bytes >= spec_verify_start_h2d_bytes_
                ? (stats_.h2d_bytes - spec_verify_start_h2d_bytes_) : 0U;
            const std::uint64_t d_nvme = stats_.nvme_reads >= spec_verify_start_nvme_reads_
                ? (stats_.nvme_reads - spec_verify_start_nvme_reads_) : 0U;
            const std::uint64_t d_copy_ns = stats_.copy_ns >= spec_verify_start_copy_ns_
                ? (stats_.copy_ns - spec_verify_start_copy_ns_) : 0U;
            const std::uint64_t now_ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count());
            const std::uint64_t d_wall_ns = now_ns >= spec_verify_start_wall_ns_
                ? (now_ns - spec_verify_start_wall_ns_) : 0U;
            spec_verify_acc_tokens_ += spec_verify_ubatch_tokens_;
            spec_verify_acc_misses_ += d_misses;
            spec_verify_acc_h2d_bytes_ += d_h2d;
            spec_verify_acc_nvme_reads_ += d_nvme;
            spec_verify_acc_copy_ns_ += d_copy_ns;
            spec_verify_acc_wall_ns_ += d_wall_ns;
        }
        spec_verify_recording_ = false;
        spec_verify_ubatch_tokens_ = 0U;
    }
    void set_spec_verify_batch(bool is_verify,
                               const std::uint8_t * row_mask = nullptr,
                               std::size_t row_count = 0) {
        // P2-2: Settle any prior verify ubatch in this logical decode() before starting the next.
        flush_current_spec_verify_ubatch();
        spec_verify_batch_ = is_verify;
        if (is_verify) {
            ++spec_verify_batches_;
            spec_verify_recording_ = true;
            spec_verify_start_h2d_bytes_ = stats_.h2d_bytes;
            spec_verify_start_nvme_reads_ = stats_.nvme_reads;
            spec_verify_start_misses_ = stats_.requests >= stats_.vram_hits
                ? (stats_.requests - stats_.vram_hits) : 0U;
            spec_verify_start_copy_ns_ = stats_.copy_ns;
            spec_verify_start_wall_ns_ = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count());
            std::size_t verify_rows = 0U;
            if (row_mask && row_count > 0U) {
                for (std::size_t i = 0; i < row_count; ++i) {
                    if (row_mask[i] != 0U) {
                        ++verify_rows;
                    }
                }
            }
            spec_verify_ubatch_tokens_ = (verify_rows > 0U) ? verify_rows : row_count;
        }
        spec_verify_row_mask_.clear();
        if (row_mask && row_count > 0) {
            spec_verify_row_mask_.assign(row_mask, row_mask + row_count);
        }
    }
    void clear_spec_verify_state() noexcept {
        flush_current_spec_verify_ubatch();
        if (!has_failure_ && spec_verify_acc_tokens_ > 1U) {
            const double exposed_ratio = (spec_verify_acc_wall_ns_ > 0U)
                ? std::min(1.0, static_cast<double>(spec_verify_acc_copy_ns_) /
                                static_cast<double>(spec_verify_acc_wall_ns_))
                : 0.0;
            spec_adaptive_draft_.observe_verify_batch(
                spec_verify_acc_tokens_,
                spec_verify_acc_misses_,
                spec_verify_acc_h2d_bytes_,
                spec_verify_acc_nvme_reads_,
                exposed_ratio);
        }
        spec_verify_acc_tokens_ = 0U;
        spec_verify_acc_misses_ = 0U;
        spec_verify_acc_h2d_bytes_ = 0U;
        spec_verify_acc_nvme_reads_ = 0U;
        spec_verify_acc_copy_ns_ = 0U;
        spec_verify_acc_wall_ns_ = 0U;
        spec_verify_batch_ = false;
        spec_verify_row_mask_.clear();
    }
    void observe_spec_accept(std::uint32_t n_drafted, std::uint32_t n_accepted) noexcept {
        spec_adaptive_draft_.observe_accept(n_drafted, n_accepted);
    }
    void observe_slot_spec_accept(std::int32_t slot_id, std::uint32_t n_drafted, std::uint32_t n_accepted) noexcept {
        spec_adaptive_draft_.observe_slot_accept(slot_id, n_drafted, n_accepted);
    }
    void observe_slot_spec_accept_bucket(std::int32_t slot_id, SpecDrafterBucket bucket, std::uint32_t n_drafted, std::uint32_t n_accepted) noexcept {
        spec_adaptive_draft_.observe_slot_accept_bucket(slot_id, bucket, n_drafted, n_accepted);
    }
    void observe_slot_spec_probe_empty(std::int32_t slot_id) noexcept {
        spec_adaptive_draft_.observe_slot_probe_empty(slot_id);
    }
    void observe_slot_spec_probe_empty_bucket(std::int32_t slot_id, SpecDrafterBucket bucket) noexcept {
        spec_adaptive_draft_.observe_slot_probe_empty_bucket(slot_id, bucket);
    }
    void observe_slot_committed_tokens(std::int32_t slot_id, std::uint32_t n_committed) noexcept {
        spec_adaptive_draft_.observe_slot_committed_tokens(slot_id, n_committed);
    }
    void reset_slot_spec_state(std::int32_t slot_id) noexcept {
        spec_adaptive_draft_.reset_slot(slot_id);
    }
    SpecDraftDecision decide_slot_spec_draft(std::int32_t slot_id, std::uint32_t user_max_d) noexcept {
        return spec_adaptive_draft_.decide_slot(slot_id, user_max_d);
    }
    SpecDraftDecision decide_slot_spec_draft_bucket(std::int32_t slot_id, SpecDrafterBucket bucket, std::uint32_t user_max_d) noexcept {
        return spec_adaptive_draft_.decide_slot_bucket(slot_id, bucket, user_max_d);
    }
    std::uint32_t recommended_spec_draft(std::uint32_t user_max_d) const noexcept {
        return spec_adaptive_draft_.recommended_d(user_max_d);
    }
    SpecAdaptiveDraftStats spec_adaptive_draft_stats() const noexcept {
        return spec_adaptive_draft_.stats();
    }
    bool row_is_spec_verify(std::size_t idx) const noexcept {
        if (!spec_verify_row_mask_.empty()) {
            return idx < spec_verify_row_mask_.size() && spec_verify_row_mask_[idx] != 0;
        }
        return spec_verify_batch_;
    }
    std::size_t count_non_verify_rows(std::size_t n_tokens) const noexcept {
        if (spec_verify_row_mask_.empty()) {
            return spec_verify_batch_ ? 0U : n_tokens;
        }
        std::size_t cnt = 0;
        for (std::size_t i = 0; i < n_tokens; ++i) {
            if (!row_is_spec_verify(i)) {
                ++cnt;
            }
        }
        return cnt;
    }
    bool is_spec_verify_batch() const noexcept { return spec_verify_batch_; }
    void set_spec_verify_reserve_probe(bool probing) noexcept { spec_verify_reserve_probe_ = probing; }
    bool is_spec_verify_reserve_probe() const noexcept { return spec_verify_reserve_probe_; }
    std::uint64_t spec_verify_batches() const noexcept { return spec_verify_batches_; }

    // Deferred allocation, direct-resident & adaptive microbatch APIs
    bool is_finalized() const noexcept { return finalized_; }
    void set_probe_mode(HeteroProbeMode mode) noexcept { probe_mode_ = mode; }
    void finalize_allocation(const std::vector<HeteroDeviceLedgerInput> & ledger_inputs);
    bool is_device_uma(std::size_t dev_idx) const noexcept {
        return dev_idx < devices_.size() &&
               devices_[dev_idx].device_info.topology == DeviceTopologyClass::strong_uma_gpu;
    }
    bool desktop_guard_active() const noexcept { return resolved_guard_.guard_active; }
    // A-P1-2: One-shot advisory-only post-warmup VRAM reconciliation (logs [ppr-vram-audit] once).
    void audit_post_warmup_vram_once(const char * trigger = "post_warmup") noexcept;
    bool is_layer_resident(std::size_t layer) const noexcept;
    ggml_tensor * resident_tensor(std::size_t layer, Role role) const;
    ggml_tensor * resident_gate_up(std::size_t layer) const;
    ggml_tensor * resident_scale(std::size_t layer, Role role, ScaleKind kind = ScaleKind::weight) const;
    ggml_tensor * resident_gate_up_scale(std::size_t layer, ScaleKind kind = ScaleKind::weight) const;
    bool wants_resident_route_observation() const noexcept;
    void observe_resident_route(std::size_t virt_layer, const ggml_tensor * ids_tensor);
    std::size_t safe_ubatch_limit() const noexcept { return safe_ubatch_limit_; }
    std::size_t adreno_max_ubatch_limit() const noexcept { return adreno_max_ubatch_limit_; }
    bool has_adreno_vulkan() const noexcept { return has_adreno_vulkan_; }
    void collect_adreno_expert_quant_risks(AdrenoQuantRiskSummary & out) const noexcept;
    bool adaptive_ubatch_enabled() const noexcept { return config_.adaptive_ubatch; }
    std::uint64_t host_hs_allocated_bytes() const noexcept { return stats_.host_hs_bytes; }
    bool p0_io_active() const noexcept { return p0_active_io_.load(std::memory_order_acquire) > 0; }
    bool over_ram_disk_bound() const noexcept { return over_ram_disk_bound_; }
    bool auto_direct_io_active() const noexcept { return auto_direct_io_active_; }
    bool cold_cpu_is_active() const noexcept { return cold_cpu_active_; }
    bool async_h2d_is_active() const noexcept { return stats_.async_h2d_active; }
    std::uint64_t staging_allocated_bytes() const noexcept { return stats_.staging_bytes; }
    bool direct_io_is_supported() const noexcept { return source_ != nullptr && source_->has_direct_io(); }
    bool io_uring_is_active() const noexcept { return use_io_uring_; }
    PprPresetMode resolved_ppr_preset() const noexcept { return resolved_ppr_preset_; }
    ConfigSource resolved_cold_cpu_source() const noexcept { return resolved_cold_cpu_source_; }
    ConfigSource resolved_async_h2d_source() const noexcept { return resolved_async_h2d_source_; }
    std::uint64_t device_vram_net_headroom_bytes(std::size_t dev_idx) const noexcept {
        if (dev_idx >= devices_.size()) {
            return 0;
        }
        const auto & ds = devices_[dev_idx];
        return ds.vram_budget.available_for_cs_bytes > ds.dev_stats.vram_allocated_bytes
            ? (ds.vram_budget.available_for_cs_bytes - ds.dev_stats.vram_allocated_bytes)
            : 0ULL;
    }
    std::uint64_t device_vram_free_margin_bytes(std::size_t dev_idx) const noexcept;
    double effective_vram_residency_ratio() const noexcept {
        return total_model_experts_ > 0
            ? std::min(1.0, static_cast<double>(stats_.vram_slots) / static_cast<double>(total_model_experts_))
            : 1.0;
    }

    void bind_scheduler(ggml_backend_sched_t sched) noexcept { sched_ = sched; }
    void clear_cold_branches() noexcept { cold_branch_nodes_.clear(); }
    void register_cold_branch(std::size_t layer, ggml_tensor * cold_out, ggml_tensor * merged) {
        if (layer >= cold_branch_nodes_.size()) {
            cold_branch_nodes_.resize(layer + 1);
        }
        cold_branch_nodes_[layer] = TrackedColdNodes{cold_out, merged};
    }

    // Attaches the CPU cold-expert branch (ggml_custom_4d on backend_cpu) for decode.
    ggml_tensor * build_cold_branch(ggml_context * ctx,
                                    ggml_tensor * cur_2d,
                                    ggml_tensor * slots_2d,
                                    std::size_t layer);

    // Builds and merges the CPU cold-expert branch with GPU hot experts via SchedBridge.
    ggml_tensor * merge_cold_branch(ggml_context * ctx,
                                    ggml_backend_sched_t sched,
                                    ggml_backend_t backend_cpu,
                                    ggml_tensor * cur_2d,
                                    ggml_tensor * slots_2d,
                                    ggml_tensor * experts,
                                    std::size_t layer,
                                    ggml_tensor ** out_cold_tensor = nullptr);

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

    // Immediately drain any in-flight async Cold-CPU NVMe wave and release pending
    // Host HS leases when a decode/prefill call is cancelled or aborted mid-graph (e.g. llama-server
    // client disconnect or Ctrl-C). Safe to call even when no wave is active.
    void abort_pending_waves() noexcept;

    // v0.5.0 3-level static gate & model fingerprint accessors.
    AsyncOverlapLevel async_overlap_level() const noexcept { return async_overlap_level_; }
    AsyncOverlapMode async_overlap_mode() const noexcept { return async_overlap_mode_; }
    AsyncOverlapMode async_h2d_mode() const noexcept { return async_h2d_mode_; }
    const std::array<std::uint8_t, 32> & model_fingerprint() const noexcept { return model_fingerprint_; }

    // v0.6.0 Phase 1: Elastic -c KV Tail-Borrowing (Same-GPU L2 VRAM Cache) lifecycle APIs.
    int find_device_index_for_ggml_device(ggml_backend_dev_t dev) const noexcept;
    bool attach_elastic_kv_tail(const std::vector<ElasticKvTensorDesc> & tensors,
                                bool v_trans,
                                std::uint32_t n_stream);
    void detach_elastic_kv_tail() noexcept;
    bool elastic_kv_active() const noexcept { return elastic_kv_any_active_; }
    std::uint32_t elastic_kv_active_limit() const noexcept;
    void elastic_kv_prepare_batch(std::uint32_t used_max_p1,
                                  std::uint32_t batch_tokens,
                                  std::uint32_t fa_pad = 256);
    bool elastic_kv_expand_on_oom(std::uint32_t target_rows);
    void elastic_kv_post_batch(std::uint32_t used_max_p1) noexcept;
    void elastic_kv_before_whole_buffer_op();
    void elastic_kv_after_clear();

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

    using SlotEntry = Freq2qSlotEntry;

    struct ClassStorage : public Freq2qBankState {
        std::array<ggml_backend_buffer_t, 3> buffers{nullptr, nullptr, nullptr};
        std::array<ggml_tensor *, 3> banks{nullptr, nullptr, nullptr};
        std::array<std::array<ggml_backend_buffer_t, 2>, 3> scale_buffers{};
        std::array<std::array<ggml_tensor *, 2>, 3> scale_banks{};
        std::array<std::array<std::size_t, 2>, 3> scale_rows{};
        std::size_t guard_slot = 0;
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

    struct L2SlotEntry {
        std::uint32_t slice_id = 0;
        std::uint32_t local_slot = 0;
        ggml_tensor * kv_tensor = nullptr;
        unsigned char * kv_shared_ptr = nullptr;
        std::uint64_t byte_offset = 0;
        std::uint64_t slice_gen = 0;
        std::size_t   layer = kMissing;
        std::size_t   expert = 0;
        std::uint64_t last_use = 0;
        bool          occupied = false;
        bool          pinned_this_layer = false;
    };

    struct DeviceState {
        ggml_backend_t gpu_backend = nullptr;
        ggml_backend_buffer_type_t gpu_buft = nullptr;
        std::int32_t device_index = 0;
        DeviceInfo device_info{};
        DeviceDisplayProbe display_probe{};
        ResolvedDesktopVramGuard resolved_device_guard{};
        AuthorizedDeviceBudgetSnapshot authorized_budget{};
        std::uint32_t mem_pool_id = 0;
        DeviceVramBudgetPlan vram_budget{};
        DeviceSlotPoolPlan pool_plan{};
        HeteroVramPolicy effective_vram_policy = HeteroVramPolicy::lru;
        bool effective_prefill_protect_decode_hot = false;
        MoeEvictOps evict_ops{};
        bool evict_ops_frozen = false;
        double vram_residency_ratio = 0.0;
        double effective_vram_residency_ratio = 0.0;
        std::size_t base_vram_slots = 0;
        std::size_t owned_expert_count = 0;
        double cold_auto_threshold = 0.25;
        bool cold_cpu_capable = false;
        bool cold_cpu_active = false;
        bool is_metal_uma = false;
        bool is_adreno_vulkan = false;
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
        // v0.6.0 Phase 1: Per-device Elastic KV Tail-Borrowing L2 VRAM Cache state.
        ElasticKvTailManager elastic_kv;
        std::size_t elastic_l2_zero_class_id = kMissing;
        std::size_t elastic_l2_zero_role_idx = 0;
        std::vector<L2SlotEntry> l2_entries;
        std::vector<unsigned char *> l2_tensor_shared_ptrs;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> l2_slice_slot_range;
        std::vector<std::uint8_t> l2_slice_dirty;
        std::size_t l2_occupied_count = 0;
        std::size_t l2_cursor = 0;
        std::uint64_t ready_effective_free_bytes = 0; // A-P1-2: live free VRAM sampled at end of finalize_allocation()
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
        std::size_t l2_src_slot = kMissing;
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
        bool from_aos = false;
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
    void read_expert_from_source(std::size_t layer, std::size_t expert,
                                 const std::array<unsigned char *, 3> & dst_staging,
                                 const std::array<unsigned char *, 3> & dst_hs,
                                 const std::array<std::size_t, 3> & role_bytes,
                                 std::size_t worker_idx,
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
    void promote_to_protected_freq2q(const DeviceState & dev, ClassStorage & cls,
                                     std::size_t slot, std::size_t il, std::size_t expert);
    std::size_t select_vram_victim(const DeviceState & dev, ClassStorage & cls, std::size_t il,
                                   bool allow_grace_override,
                                   bool * out_overrode_grace = nullptr,
                                   bool * out_cold_recycled = nullptr) const;
    std::size_t select_vram_victim_cold_cpu(const DeviceState & dev, ClassStorage & cls, std::size_t il,
                                            bool allow_grace_override,
                                            bool * out_overrode_grace,
                                            bool * out_cold_recycled) const;
    std::size_t select_vram_victim_lru(const DeviceState & dev, ClassStorage & cls, std::size_t il,
                                       bool allow_grace_override,
                                       bool * out_overrode_grace,
                                       bool * out_cold_recycled) const;
    std::size_t select_vram_victim_freq2q(const DeviceState & dev, ClassStorage & cls, std::size_t il,
                                          bool allow_grace_override,
                                          bool * out_overrode_grace,
                                          bool * out_cold_recycled) const;
    void bind_and_freeze_instance_ops() noexcept;
    std::uint16_t coldest_vram_freq(const ClassStorage & cls, std::size_t il,
                                    bool respect_grace) const noexcept;
    void decay_frequencies() noexcept;
    void normalize_prefill_frequencies_for_decode() noexcept;

    void worker_loop(std::size_t worker_idx) noexcept;
    void execute_wave_task(std::size_t worker_idx, const WaveTask & task);
    void stop_workers() noexcept;
    void notify_p0_idle_all() noexcept;
    void start_hs_warmer(std::uint64_t paged_expert_bytes);
    void hs_warmer_loop() noexcept;
    void stop_hs_warmer() noexcept;
    void register_pinned_hs(std::optional<std::uint64_t> mem_avail_opt) noexcept;
    bool sync_all_pinned_devices() noexcept;
    void unregister_pinned_hs() noexcept;
    void execute_demand_miss_uploads(ggml_backend_t backend,
                                     std::size_t il,
                                     std::size_t dev_idx,
                                     std::size_t cid,
                                     bool is_decode_step,
                                     bool roctx_is_dec,
                                     bool use_async_h2d,
                                     std::uint64_t t_before_miss_ns,
                                     HeteroStageTraceBuckets & st_bkt,
                                     bool & any_nvme_this_layer);
    bool on_copy_miss_slot_map(ggml_backend_t backend, const ggml_tensor * src,
                               ggml_tensor * dst, ggml_cgraph * graph);
    void launch_cold_cpu_and_finish_layer(std::size_t virt_il,
                                          std::size_t il,
                                          std::size_t dev_idx,
                                          std::size_t cid,
                                          bool use_cold_cpu_this_layer,
                                          bool is_decode_step,
                                          bool is_single_tok_decode,
                                          std::size_t n_tokens,
                                          std::size_t n_used,
                                          std::size_t n_ids,
                                          std::size_t n_experts,
                                          std::size_t layer_vram_hits,
                                          bool layer_had_host_or_nvme_miss,
                                          std::uint64_t hs_hits_before,
                                          std::uint64_t nvme_reads_before,
                                          HeteroStageTraceBuckets & st_bkt);
    void cleanup() noexcept;

    // v0.6.1 Phase 1.2: Recompute per-device effective VRAM residency (Resident + L1 + active L2)
    // and dynamically update auto Cold-CPU gating at batch boundaries without reallocating cold_executor_.
    void update_device_effective_cold_cpu(DeviceState & ds) noexcept;
    void recompute_agg_cold_cpu_active() noexcept;

    // v0.6.0 Phase 1 / v0.6.2 Step 1: Elastic KV L2 VRAM Cache internal helpers.
    std::size_t lookup_valid_l2_slot(DeviceState & dev, std::size_t il, std::size_t expert) noexcept;
    std::size_t select_writable_l2_slot(DeviceState & dev,
                                        std::uint16_t incoming_freq = 0,
                                        bool * out_skipped_cold = nullptr) noexcept;
    void load_hotspot_profile_if_configured() noexcept;
    void save_hotspot_profile_if_configured() noexcept;
    void prefill_hotspot_vram_if_configured() noexcept;
    bool invalidate_device_l2_slice(DeviceState & dev, std::uint32_t slice_id) noexcept;
    // Returns true if async GPU D2D copy was queued (requiring d2d_barrier), or false if
    // completed synchronously via verified Apple Silicon unified-memory shared-pointer memcpy.
    bool d2d_copy_expert_l1_to_l2(ggml_backend_t backend,
                                  const DeviceState & dev,
                                  const ClassStorage & cls,
                                  std::size_t l1_slot,
                                  const L2SlotEntry & l2_ent) noexcept;
    bool d2d_copy_expert_l2_to_l1(ggml_backend_t backend,
                                  const DeviceState & dev,
                                  const ClassStorage & cls,
                                  const L2SlotEntry & l2_ent,
                                  std::size_t l1_slot) noexcept;

    std::shared_ptr<const ExpertSource> source_;
    HeteroExpertConfig config_{};
    bool cold_cpu_active_ = false;
    std::uint64_t cold_cpu_device_mask_ = 0;
    std::uint64_t cold_cpu_topology_epoch_ = 0;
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
    std::vector<std::int32_t *> pinned_miss_slotmap_ptrs_;     // indexed by virt_layer (optional Level-B miss slot_map DMA mirror)
    unsigned char * staging_base_ = nullptr;
    std::size_t staging_slot_stride_ = 0;
    std::size_t staging_slots_ = 0;
    std::size_t demand_slots_ = 0;

    // Optional per-worker 4 KiB-aligned O_DIRECT bounce buffers.
    std::shared_ptr<AllocationLedger> io_ledger_;
    std::vector<WorkerBounce> worker_bounces_;

    // Shared global Host HS RAM SlotPool (optional; v1.5.1 Cold/Warm 2Q tiering).
    std::shared_ptr<PprHostBudgetBroker> host_budget_broker_;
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
    // Per-(class_id, role) sorted list of individual driver-registered host bands [begin, end).
    // Direct H2D DMA is permitted ONLY when [ptr, ptr + role_bytes] fits wholly within ONE band
    // (ROCm/HIP hipMemcpyAsync rejects transfers straddling two hipHostRegister bands).
    std::vector<std::array<std::vector<PinnedHsRoleRange>, 3>> pinned_hs_class_ranges_;

    // Optional ColdExpertExecutor (CpuColdExecutor by default) & per-layer pending decode cold state.
    std::unique_ptr<ColdExpertExecutor> cold_executor_;
    std::size_t max_cold_batch_tokens_ = 1;
    std::optional<SlotPool::DecodeLease> cold_lease_;
    std::size_t cold_pending_layer_ = kMissing;
    std::size_t cold_pending_count_ = 0;
    std::size_t cold_pending_n_tokens_ = 0;
    std::size_t cold_pending_top_k_ = 0;

    // Live scheduler & per-graph cold-branch node tracking for compile-time common:sched skipping.
    struct TrackedColdNodes {
        ggml_tensor * cold_out = nullptr;
        ggml_tensor * merged   = nullptr;
    };
    ggml_backend_sched_t sched_ = nullptr;
    std::vector<TrackedColdNodes> cold_branch_nodes_;
    std::vector<std::vector<ggml_tensor *>> miss_branch_nodes_; // indexed by virt_layer (Level-B dual branch)
    struct PendingDualBranchState {
        bool active = false;
        std::size_t virt_il = kMissing;
        std::size_t il = kMissing;
        std::size_t dev_idx = 0;
        std::size_t cid = 0;
        bool use_cold_cpu_this_layer = false;
        bool is_decode_step = false;
        bool is_single_tok_decode = false;
        bool roctx_is_dec = false;
        std::size_t n_tokens = 0;
        std::size_t n_used = 0;
        std::size_t n_ids = 0;
        std::size_t n_experts = 0;
        std::size_t layer_vram_hits = 0;
        bool layer_had_host_or_nvme_miss = false;
        std::uint64_t hs_hits_before = 0;
        std::uint64_t nvme_reads_before = 0;
        std::uint64_t t_before_miss_ns = 0;
    };
    PendingDualBranchState pending_dual_{};
    std::vector<std::int32_t> hot_sm_scratch_;
    std::vector<std::int32_t> miss_sm_scratch_;
    std::uint64_t sched_skipped_splits_ = 0;
    std::uint64_t sched_skipped_nodes_  = 0;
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
        bool is_direct = false;
    };
    bool cold_wave_uring_active_ = false;
    bool cold_wave_uring_use_direct_ = false;
    bool cold_wave_uring_force_async_ = false;
    std::size_t cold_wave_uring_next_g_ = 0;
    std::size_t cold_wave_uring_in_flight_ = 0;
    std::vector<ColdUringSlot> cold_uring_slots_;
    std::vector<std::size_t> cold_uring_free_slots_;
#endif

    std::vector<ggml_tensor *> slot_maps_;                     // indexed by virt_layer (nullptr for dense)
    std::vector<ggml_tensor *> miss_slot_maps_;                // indexed by virt_layer (Level-B dual branch)
    std::vector<std::int32_t *> host_slot_map_ptrs_;           // indexed by virt_layer
    std::vector<std::int32_t *> host_miss_slot_map_ptrs_;      // indexed by virt_layer
    std::vector<std::vector<std::int32_t>> phys_slot_maps_;    // indexed by phys_layer -> [layer_experts(phys)]
    std::unordered_map<const ggml_tensor *, std::size_t> slot_map_to_layer_; // tensor -> virt_layer
    std::unordered_map<const ggml_tensor *, std::size_t> miss_slot_map_to_layer_; // miss tensor -> virt_layer
    std::vector<std::vector<std::size_t>> layer_slots_;
    std::vector<std::vector<std::size_t>> l2_layer_slots_;
    bool elastic_kv_any_active_ = false;
    bool l2_device_timing_enabled_ = false;
    bool route_block_trace_enabled_ = false;
    struct RouteBlockTrace {
        std::vector<std::uint8_t> cur_step_l1;
        std::vector<std::uint8_t> cur_step_vram;
        std::size_t last_layer = static_cast<std::size_t>(-1);
        std::uint64_t steps_flushed = 0;
        std::array<std::uint64_t, 4> l1_block_hits{0, 0, 0, 0};   // N = 1, 2, 4, 8
        std::array<std::uint64_t, 4> l1_block_total{0, 0, 0, 0};
        std::array<std::uint64_t, 4> vram_block_hits{0, 0, 0, 0}; // N = 1, 2, 4, 8
        std::array<std::uint64_t, 4> vram_block_total{0, 0, 0, 0};
        std::uint64_t cond_l1_prev_hit = 0;
        std::uint64_t cond_l1_both_hit = 0;
        void flush_step() noexcept {
            if (cur_step_l1.empty()) return;
            ++steps_flushed;
            const std::size_t m = cur_step_l1.size();
            constexpr std::array<std::size_t, 4> kNs{1, 2, 4, 8};
            for (std::size_t ni = 0; ni < kNs.size(); ++ni) {
                const std::size_t n = kNs[ni];
                for (std::size_t s = 0; s + n <= m; s += n) {
                    ++l1_block_total[ni];
                    ++vram_block_total[ni];
                    bool ok_l1 = true;
                    bool ok_vram = true;
                    for (std::size_t k = 0; k < n; ++k) {
                        if (!cur_step_l1[s + k]) ok_l1 = false;
                        if (!cur_step_vram[s + k]) ok_vram = false;
                    }
                    if (ok_l1) ++l1_block_hits[ni];
                    if (ok_vram) ++vram_block_hits[ni];
                }
            }
            for (std::size_t i = 0; i + 1 < m; ++i) {
                if (cur_step_l1[i]) {
                    ++cond_l1_prev_hit;
                    if (cur_step_l1[i + 1]) ++cond_l1_both_hit;
                }
            }
            cur_step_l1.clear();
            cur_step_vram.clear();
        }
    };
    RouteBlockTrace route_block_trace_;
    std::uint32_t elastic_kv_global_n_ctx_ = 0;
    std::vector<double> elastic_single_yield_ms_samples_;
    std::vector<double> elastic_multi_yield_ms_samples_;
    std::vector<std::size_t> pinned_l2_this_layer_;
    std::vector<std::vector<std::uint16_t>> expert_freq_;
    std::vector<std::vector<std::uint64_t>> cs_cooldown_until_step_;
    std::vector<std::vector<std::int32_t>> last_routed_;
    std::vector<std::vector<std::uint64_t>> last_l1_evict_step_;
    bool l1l2_antipingpong_enabled_ = true;
    std::string hotspot_profile_path_;
    bool hotspot_prefill_vram_enabled_ = true;
    bool prefill_protect_decode_hot_enabled_ = false;
    bool prefill_protect_decode_hot_explicit_ = false;
    bool freq2q_promo_hysteresis_explicit_ = false;
    bool freq2q_evict_cooldown_explicit_ = false;
    bool freq2q_promo_grace_explicit_ = false;
    bool freq2q_max_promo_per_layer_explicit_ = false;
    bool current_step_is_decode_ = false;
    std::size_t freq2q_prot_promos_this_layer_ = 0;
    bool hotspot_profile_loaded_ = false;
    bool hotspot_vram_prefilled_ = false;
    HotspotProfile hotspot_profile_{};
    std::uint64_t clock_ = 0;
    std::uint64_t decode_steps_ = 0;
    std::uint64_t prefill_steps_ = 0;
    std::uint64_t prefill_tokens_since_decode_ = 0;
    bool last_step_was_prefill_ = false;

    // Scratch buffers reused across copy callbacks (zero per-token heap allocation).
    std::vector<std::int32_t> ids_buf_;
    std::vector<std::uint32_t> seen_gen_;
    std::vector<std::uint32_t> batch_hits_scratch_;
    std::vector<std::uint8_t> batch_last_tok_scratch_;
    std::vector<std::int32_t> batch_nonverify_first_seq_;
    std::vector<std::uint8_t> batch_nonverify_multi_seq_;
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
    HeteroBatchPhase wave_phase_ = HeteroBatchPhase::unknown;
    bool wave_use_direct_ = false;
    std::size_t wave_layer_ = 0;
    std::size_t wave_device_id_ = 0;
    std::size_t wave_class_id_ = 0;
    std::size_t wave_item_count_ = 0;
    std::vector<WaveTask> wave_tasks_;
    std::atomic<std::size_t> wave_next_task_{0};
    std::unique_ptr<std::atomic<std::uint8_t>[]> wave_ready_;
    std::unique_ptr<std::atomic<std::uint8_t>[]> wave_role_ready_mask_;
    std::unique_ptr<std::atomic<std::uint8_t>[]> wave_roles_left_;
    std::unique_ptr<std::atomic<std::uint8_t>[]> wave_from_hs_;
    std::vector<std::uint8_t> wave_issued_;
    std::vector<std::uint8_t> wave_role_issued_;
    std::vector<SlotPool::PrefetchLease> wave_retain_leases_;
    std::vector<std::array<unsigned char *, 3>> wave_metal_dst_ptrs_;
    bool wave_use_metal_direct_ = false;
    std::exception_ptr wave_error_;

    bool finalized_ = false;
    bool post_warmup_vram_audited_ = false;
    std::uint64_t post_warmup_decode_steps_ = 0;
    HeteroProbeMode probe_mode_ = HeteroProbeMode::paged_all;
    bool all_strong_uma_ = true;
    bool uma_host_hs_override_ = false;
    std::uint64_t total_owned_expert_bytes_ = 0;
    DesktopEnvironmentProbe resolved_probe_{};
    ResolvedDesktopVramGuard resolved_guard_{};
    std::vector<std::uint64_t> effective_max_chunks_;
    std::vector<bool> phys_is_resident_;       // indexed by phys_layer
    std::size_t safe_ubatch_limit_ = kMissing; // kMissing = unlimited
    bool has_adreno_vulkan_ = false;
    std::size_t adreno_max_ubatch_limit_ = 0;  // 0 = disabled; 8 = default Adreno Vulkan safe ceiling
    bool use_io_uring_ = false;
    std::size_t uring_qd_ = 32;
#ifdef __linux__
    std::unique_ptr<IoUringRing> hetero_uring_;
#endif
    std::vector<CoalescedReadGroup> wave_coalesced_groups_;
    std::vector<std::vector<unsigned char>> uring_bounces_;
    std::vector<std::int32_t> resident_obs_buf_;

    HeteroBatchPhase batch_phase_ = HeteroBatchPhase::unknown;
    std::uint64_t batch_first_pos_ = 0;
    std::int32_t batch_first_token_ = -1;
    std::vector<std::int32_t> batch_seq_ids_;
    std::vector<std::uint64_t> batch_positions_;
    std::vector<std::int32_t> batch_token_ids_;
    IoDirectMode direct_io_mode_ = IoDirectMode::off;
    bool auto_direct_io_active_ = false;
    bool over_ram_disk_bound_ = false;
    bool multi_seq_place_enabled_ = false;
    double desktop_vram_max_pct_ = 0.0;
    ResolvedRuntimeConfig desktop_policy_rt_{};

    // v0.5.0 3-level static gate & model fingerprint (used by PPRHOT01 hotspot profiles).
    AsyncOverlapMode async_overlap_mode_ = AsyncOverlapMode::auto_select;
    AsyncOverlapMode async_h2d_mode_ = AsyncOverlapMode::auto_select;
    AsyncOverlapMode async_dual_branch_mode_ = AsyncOverlapMode::auto_select;
    bool slot_rebalance_enabled_ = true;
    bool metal_direct_shared_enabled_ = true;
    RuntimeOptions::ScatteredConfigOverrides scattered_overrides_{};
    AsyncOverlapLevel async_overlap_level_ = AsyncOverlapLevel::level_0_bypass;
    std::uint64_t vk_async_h2d_min_bytes_ = 16ULL << 20;
    std::string spec_adaptive_d_mode_str_ = "auto";
    PprPresetMode resolved_ppr_preset_ = PprPresetMode::none;
    ConfigSource resolved_cold_cpu_source_ = ConfigSource::default_value;
    ConfigSource resolved_async_h2d_source_ = ConfigSource::default_value;
    std::array<std::uint8_t, 32> model_fingerprint_{};
    std::uint32_t model_n_embd_ = 0;
    std::uint32_t max_moe_experts_ = 0;

    std::atomic<std::uint32_t> p0_active_io_{0};
    bool cold_wave_p0_active_ = false;
    std::atomic<bool> cold_wave_p0_released_{true};
    std::uint64_t cold_wave_p0_start_ns_ = 0;
    std::atomic<std::uint64_t> cold_wave_io_done_ns_{0};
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
    bool spec_verify_batch_ = false;
    bool spec_verify_reserve_probe_ = false;
    std::vector<std::uint8_t> spec_verify_row_mask_;
    std::vector<std::int32_t> observer_non_verify_ids_scratch_;
    std::uint64_t spec_verify_batches_ = 0;
    bool          spec_verify_recording_ = false;
    std::size_t   spec_verify_ubatch_tokens_ = 0;
    enum class ColdNvmeAsyncPath : std::uint8_t {
        auto_select  = 0, // workers for buffered async cold wave; io_uring for O_DIRECT
        workers      = 1, // always persistent I/O worker pool
        uring_async  = 2, // io_uring with IOSQE_ASYNC
        uring_legacy = 3, // v0.6.2 baseline (io_uring without IOSQE_ASYNC)
    };
    enum class ColdHsCostRouteMode : std::uint8_t {
        off         = 0,
        auto_select = 1,
        always_on   = 2,
    };
    ColdNvmeAsyncPath cold_nvme_async_path_ = ColdNvmeAsyncPath::auto_select;
    ColdHsCostRouteMode cold_hs_cost_route_mode_ = ColdHsCostRouteMode::off; // opt-in (PPR_COLD_HS_COST_ROUTE=auto|on); isolated 80B control showed workers-only is +3.4% faster & -23% H2D
    bool warned_cold_workers_zero_ = false;
    std::uint64_t cold_cpu_bytes_total_ = 0;
    std::uint64_t spec_verify_start_h2d_bytes_ = 0;
    std::uint64_t spec_verify_start_nvme_reads_ = 0;
    std::uint64_t spec_verify_start_misses_ = 0;
    std::uint64_t spec_verify_start_copy_ns_ = 0;
    std::uint64_t spec_verify_start_wall_ns_ = 0;
    std::size_t   spec_verify_acc_tokens_ = 0;
    std::uint64_t spec_verify_acc_misses_ = 0;
    std::uint64_t spec_verify_acc_h2d_bytes_ = 0;
    std::uint64_t spec_verify_acc_nvme_reads_ = 0;
    std::uint64_t spec_verify_acc_copy_ns_ = 0;
    std::uint64_t spec_verify_acc_wall_ns_ = 0;
    SpecAdaptiveDraftController spec_adaptive_draft_{};
    void notify_route_observer_non_verify(std::size_t virt_layer,
                                          std::size_t n_tokens,
                                          std::size_t top_k,
                                          const std::int32_t * ids) noexcept;
    int last_lookup_node_idx_ = 0; // P1-3: wrap-around forward cursor for O(1) amortized GET_ROWS lookup
    std::uint64_t context_instance_id_ = allocate_context_instance_id();
    MoeTransferOps transfer_ops_{make_builtin_moe_transfer_ops("sync_ordinary")};
    bool dispatch_ops_frozen_ = false;
    std::string aos_cache_setting_ = "auto";
    std::string aos_cache_dir_;
    std::string aos_pack_scope_ = "all_moe";
    std::uint64_t aos_pack_min_free_bytes_ = (2ULL << 30);
    AosSidecarReceipt aos_sidecar_receipt_{};
    bool has_failure_ = false;
    Failure last_failure_ = Failure::compute;
    std::string last_error_;
};

} // namespace ppr
