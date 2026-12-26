#pragma once

#include "ppr/batch_io.hpp"
#include "ppr/desktop_budget.hpp"
#include "ppr/device_backend.hpp"
#include "ppr/expert_source.hpp"
#include "ppr/kv_budget_broker.hpp"
#include "ppr/runtime_config.hpp"
#include "ppr/startup_capacity.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ppr {

enum class ProbeStage : std::uint8_t { PreLoad = 0, PostLoad = 1 };

// Intrinsic hardware physical topology (aligned with DeviceTopologyClass).
enum class PhysicalTopology : std::uint8_t { DiscreteGpu, StrongUmaGpu, WeakIgpu, CpuOnly, Unknown };

// Post-budget derived policy environment classification.
enum class PolicyEnvClass : std::uint8_t {
    TypeA,
    TypeB_StrongUMA,
    TypeB_MobileUMA,
    TypeC,
    CpuFallback,
};

// Tri-state operator and I/O capability probe: Unknown is never treated as Supported.
enum class TriStateCap : std::uint8_t { Unknown = 0, Unsupported = 1, Supported = 2 };

// Tri-state user intent (stored separately from resolved effective values).
enum class ValueIntentState : std::uint8_t { Unset = 0, ExplicitAuto = 1, ExplicitValue = 2 };

enum class BackendKind : std::uint8_t { Vulkan, Hip, Cuda, Metal, Cpu };

enum class EntrypointKind : std::uint8_t {
    LlamaServer,
    LlamaServerRouterChild,
    LlamaCli,
    DirectCApi,
    ProbeTool,
};

// Distinct from ppr::KvTier in kv_prefix_index.hpp to avoid naming collisions.
enum class WeightResidencyTier : std::uint8_t { CsAll, CsPlusHs, CsPlusHsPlusSs };
enum class KvResidencyTier : std::uint8_t { CsAll, CsPlusHs, CsPlusHsPlusSs };

enum class SparsityClass : std::uint8_t { Dense, MildMoe, SparseMoe };
enum class FfnActivation : std::uint8_t { StandardSilu, ClampedSwiglu, Situ, ReluSqr, Other };
enum class AttnTopology : std::uint8_t { FullDense, HybridSwa, HybridRecurrentSsm, NativeSparseQsa, Mla };
enum class PrecisionTier : std::uint8_t { Exact, Balanced, Throughput };

// Explicit certainty state for derived layer counts (prevents conflating known zero with missing/malformed metadata).
enum class CountCertainty : std::uint8_t {
    Unknown    = 0,
    MissingKey = 1,
    KnownZero  = 2,
    Determined = 3,
    Malformed  = 4,
};

// Role of a logical layer slot in the model graph (trunk vs trailing speculative draft block).
enum class LayerRole : std::uint8_t {
    Trunk      = 0,
    NextNDraft = 1,
};

// Explicit KV storage layout distinguishing valid K-only layouts from missing/corrupt shapes.
enum class KvStorageLayout : std::uint8_t {
    StandardKV    = 0,
    KOnlyDeclared = 1,
    UnknownV      = 2,
    CorruptShape  = 3,
};

// Sentinels for ModelTraits::per_layer_device_map and host memory pool identity.
inline constexpr std::int32_t  kLayerDeviceCpu          = -1;
inline constexpr std::int32_t  kLayerDeviceUnknown      = -2;
inline constexpr std::uint32_t kDefaultHostRamMemPoolId = 0xFFFFFFFEu;

// Structured resource role and category for allocation views (eliminates substring ambiguity).
enum class AllocResourceRole : std::uint8_t {
    Unspecified = 0,
    Trunk       = 1,
    Draft       = 2,
    Runtime     = 3,
    Shared      = 4,
};

enum class AllocResourceKind : std::uint8_t {
    Unspecified          = 0,
    Weights              = 1,
    KvCache              = 2,
    NonFullState         = 3,
    GraphWorkspace       = 4,
    HostQuota            = 5,
    StreamingHostBacking = 6,
    Other                = 7,
};

// Allocation lifetime ownership boundary distinguishing model-scoped roots from context-scoped roots.
enum class AllocRootScope : std::uint8_t {
    Unspecified = 0,
    ModelRoot   = 1,
    ContextRoot = 2,
};

// Measurement semantics separating allocated bytes from virtual mappings, working-set estimates, and RSS observations.
enum class AllocAccountingKind : std::uint8_t {
    ActualAllocated          = 0,
    VirtualMapping           = 1,
    LazyWorkingSetEstimate   = 2,
    ObservedPhysicalResident = 3,
    Unknown                  = 4,
};

// Sub-view overlap legality policy for a backing physical allocation root.
enum class AllocOverlapPolicy : std::uint8_t {
    SharedReadOnly   = 0,
    DisjointRequired = 1,
};

// Four-state capability receipt verification distinguishing inapplicable paths from unverified gaps.
enum class ReceiptVerifyState : std::uint8_t {
    NotApplicable = 0,
    Unverified    = 1,
    Supported     = 2,
    Unsupported   = 3,
};

// Resource reuse contract classification separating fresh load, same-session retry, cross-session model reuse, and reload.
enum class ReceiptReuseKind : std::uint8_t {
    FreshLoad                = 0,
    SameSessionContextRetry  = 1,
    CrossSessionModelReuseG4 = 2,
    ModelReloadG5            = 3,
};

// Minimal per-layer resource manifest entry supporting hybrid, looped, dual-state, and shared-KV models.
struct LayerResourceDescriptor {
    std::uint32_t   logical_slot_idx              = 0;
    std::uint32_t   physical_block_idx            = 0;
    LayerRole       role                          = LayerRole::Trunk;
    bool            has_full_attn                 = false;
    bool            has_swa                       = false;
    bool            has_native_sparse_qsa         = false;
    bool            has_recurrent_or_conv         = false;
    bool            has_ple_or_table              = false;
    bool            has_indexer_cache             = false;
    std::uint32_t   indexer_row_elems             = 0;
    std::uint32_t   qsa_compress_ratio            = 0;
    std::int32_t    kv_source_layer               = -1; // -1 = owns its KV storage
    std::uint32_t   head_count_q                  = 0;
    std::uint32_t   head_count_kv                 = 0;
    std::uint32_t   key_dim                       = 0;
    std::uint32_t   val_dim                       = 0;
    KvStorageLayout kv_layout                     = KvStorageLayout::StandardKV;
    std::uint64_t   kv_bytes_per_token_f16        = 0;
    std::uint64_t   recurrent_state_bytes_per_seq = 0;
    std::uint64_t   conv_state_bytes_per_seq      = 0;
    std::uint64_t   replay_scratch_bytes          = 0;
    std::uint64_t   ple_history_bytes_per_seq     = 0;
};

// Recurrent, convolution, rollback replay scratch, and per-layer-embedding history sizing parameters.
struct RecurrentStateParams {
    std::uint32_t n_embd_r        = 0; // Base convolution history elements per sequence
    std::uint32_t n_embd_s        = 0; // Recurrent state elements per sequence
    std::uint32_t ssm_d_conv      = 0; // Convolution kernel size
    std::uint32_t ssm_d_state     = 0;
    std::uint32_t ssm_n_group     = 0;
    std::uint32_t ssm_d_inner     = 0;
    std::uint32_t ssm_dt_rank     = 0;
    std::uint32_t kda_head_dim    = 0;
    std::uint32_t n_head          = 0;
    std::uint32_t mem_size        = 1; // Active sequence cell count (max(1, n_seq_max))
    std::uint32_t n_rs_seq        = 0; // Rollback snapshot depth per sequence
    bool          rs_replay       = false;
    bool          has_ple         = false;
    std::uint32_t ple_conv_state  = 0; // Per-layer-embedding conv history elements per sequence
    std::uint32_t ple_conv_kernel = 0;
    std::uint32_t ple_ngram_size  = 0;
    std::uint32_t elem_bytes_r    = 4; // Storage element width for conv/PLE history (F32 = 4)
    std::uint32_t elem_bytes_s    = 4; // Storage element width for recurrent state/scratch (F32 = 4)
};

struct RecurrentLayerStateBreakdown {
    std::uint64_t conv_r_bytes      = 0;
    std::uint64_t state_s_bytes     = 0;
    std::uint64_t replay_spk_bytes  = 0;
    std::uint64_t replay_spv_bytes  = 0;
    std::uint64_t replay_spgb_bytes = 0;
    std::uint64_t ple_history_bytes = 0;
    bool          overflow          = false;

    static constexpr std::uint64_t sat_add(std::uint64_t a, std::uint64_t b) noexcept {
        return (a > (static_cast<std::uint64_t>(-1) - b))
            ? static_cast<std::uint64_t>(-1)
            : (a + b);
    }

    std::uint64_t total_replay_scratch_bytes() const noexcept {
        return sat_add(sat_add(replay_spk_bytes, replay_spv_bytes), replay_spgb_bytes);
    }
    std::uint64_t total_bytes() const noexcept {
        return sat_add(
            sat_add(conv_r_bytes, state_s_bytes),
            sat_add(total_replay_scratch_bytes(), ple_history_bytes));
    }
};

// Physical memory pool vs independent allocation vs shared view accounting:
// Distinct alloc_id entries in the same mem_pool_id accumulate; overlapping or duplicate
// views sharing the same (mem_pool_id, alloc_id) are merged so shared tensors (e.g. lm_head)
// are never double-counted. When alloc_real_size_bytes > 0, all view intervals must fit within
// [0, alloc_real_size_bytes] and the backing allocation root is billed at alloc_real_size_bytes.
struct AllocViewTag {
    std::uint32_t     mem_pool_id = 0;
    std::uint64_t     alloc_id = 0;
    std::uint64_t     view_offset_bytes = 0;
    std::uint64_t     view_size_bytes = 0;
    std::string       owner_subquota = {};
    std::uint64_t     alloc_real_size_bytes = 0;     // Backing allocation real size incl. padding; 0 => view union
    std::uint64_t     sample_epoch = 0;              // Baseline sampling epoch
    bool              reflected_in_baseline = false; // True if already subtracted from sampled free bytes
    std::uint64_t     fulfills_reservation_id = 0;   // Uncommitted reservation fulfilled by this allocation root
    AllocResourceRole resource_role = AllocResourceRole::Unspecified;
    AllocResourceKind resource_kind = AllocResourceKind::Unspecified;
    std::int32_t        owner_device_idx = -1;         // Optional logical device owner (-1 = pool-wide/unspecified)
    std::string         owner_stable_device_id = {};   // Optional stable hardware ID for ownership verification
    std::uint64_t       owner_session_id = 0;          // Optional owning PlanSession ID for reservation credit checks
    AllocRootScope      root_scope = AllocRootScope::Unspecified;
    AllocAccountingKind accounting_kind = AllocAccountingKind::ActualAllocated;
    AllocOverlapPolicy  overlap_policy = AllocOverlapPolicy::SharedReadOnly;
    std::uint64_t       root_alignment_bytes = 0;      // Backing root alignment requirement (0 = unspecified)
    std::uint64_t       root_generation = 0;           // Monotonic generation of backing root (0 = unspecified)
    std::uint64_t       root_owner_id = 0;             // Concrete model handle or context owner ID (0 = unspecified)
    std::uint64_t       expected_root_generation = 0;  // Optional view lifetime check against backing root generation
    std::uint64_t       virtual_mapping_bytes = 0;     // Optional virtual mmap span distinct from billed working set
    std::optional<std::uint64_t> observed_physical_resident_bytes = std::nullopt; // Optional instantaneous physical residency observation
};

struct PoolAllocBreakdown {
    std::uint32_t mem_pool_id = 0;
    std::uint64_t unique_physical_bytes = 0;
    std::uint64_t gross_view_bytes = 0;
    std::uint32_t unique_alloc_count = 0;
    std::uint32_t total_view_count = 0;
    std::uint32_t shared_view_count = 0;
    std::uint64_t incremental_new_bytes = 0;        // Unique physical bytes not yet reflected_in_baseline
    std::uint64_t reflected_baseline_bytes = 0;     // Unique physical bytes already reflected_in_baseline
    std::uint64_t covered_view_union_bytes = 0;     // Sum of merged view interval unions (<= unique_physical_bytes)
    std::uint64_t model_root_physical_bytes = 0;    // Unique physical bytes attributed to ModelRoot entries
    std::uint64_t context_root_physical_bytes = 0;  // Unique physical bytes attributed to ContextRoot entries
    std::uint64_t unspecified_root_physical_bytes = 0; // Unique physical bytes with Unspecified root_scope
};

struct PoolAccountingSummary {
    std::vector<PoolAllocBreakdown> per_pool; // Deterministically sorted by mem_pool_id
    std::uint64_t total_unique_physical_bytes = 0;
    std::uint64_t total_gross_view_bytes = 0;
    bool has_untracked_alloc_id = false;            // Any non-empty view carried alloc_id == 0
    bool cross_pool_alloc_id_conflict = false;      // Same non-zero alloc_id appeared in >1 mem_pool_id
    bool has_invalid_interval_overflow = false;     // Any view had view_offset_bytes + view_size_bytes > UINT64_MAX
    bool has_total_bytes_saturated = false;         // Any byte total saturated at UINT64_MAX
    bool has_counter_saturated = false;             // Any uint32_t view/alloc counter saturated at UINT32_MAX
    bool has_alloc_real_size_conflict = false;      // Same non-zero alloc_id reported conflicting real sizes
    bool has_view_exceeds_alloc_real_size = false;  // Any view had offset + size > alloc_real_size_bytes
    bool has_alignment_violation = false;           // Any view offset violated declared root_alignment_bytes
    bool has_illegal_overlap = false;               // Overlapping intervals on a DisjointRequired root
    bool has_root_scope_conflict = false;           // Same non-zero alloc_id mixed ModelRoot and ContextRoot
    bool has_root_generation_conflict = false;      // Same non-zero alloc_id mixed generations or failed expected_root_generation
    bool has_root_owner_conflict = false;           // Same non-zero alloc_id mixed distinct non-zero root_owner_id values
};

// Lightweight thread-safe uncommitted reservation tracker for parallel loads sharing physical memory pools.
class PoolReservationLedger {
public:
    struct Entry {
        std::uint64_t reservation_id  = 0;
        std::uint32_t mem_pool_id     = 0;
        std::uint64_t session_id      = 0;
        std::uint64_t reserved_bytes  = 0;
        std::uint64_t fulfilled_bytes = 0;
        std::uint64_t realized_bytes  = 0;
        std::uint64_t sample_epoch    = 0;
        std::uint32_t attempt_id      = 0;
        bool          committed       = false;
        std::string   label;
    };

    // Reserve bytes on mem_pool_id against a bounded finite pool_cap_bytes.
    // Returns unique non-zero reservation_id on success, or 0 if unbounded/overflowing/over-cap.
    std::uint64_t reserve(std::uint32_t mem_pool_id,
                          std::uint64_t bytes,
                          std::uint64_t pool_cap_bytes,
                          std::uint64_t session_id,
                          std::string label = "",
                          std::uint64_t already_allocated_new_bytes = 0ULL,
                          std::uint64_t sample_epoch = 0ULL,
                          std::uint32_t attempt_id = 0u);

    // Read-only admission feasibility check matching reserve() without mutating ledger entries.
    bool can_reserve_readonly(std::uint32_t mem_pool_id,
                              std::uint64_t bytes,
                              std::uint64_t pool_cap_bytes,
                              std::uint64_t already_allocated_new_bytes = 0ULL,
                              std::uint64_t sample_epoch = 0ULL) const;

    // Record realized allocation bytes against reservation_id (reduces remaining uncommitted balance
    // while retaining realized bytes for same-baseline concurrent reservation checks).
    bool fulfill(std::uint64_t reservation_id, std::uint64_t realized_bytes);

    // Validated fulfillment verifying pool, owner session, and baseline epoch before crediting.
    bool fulfill_checked(std::uint64_t reservation_id,
                         std::uint32_t mem_pool_id,
                         std::uint64_t session_id,
                         std::uint64_t realized_bytes,
                         std::uint64_t sample_epoch = 0ULL);

    // Atomically convert uncommitted reservations for (session_id, attempt_id) into committed
    // realized roots at sample_epoch, releasing excess uncommitted slack.
    void commit_session_realized(
        std::uint64_t session_id,
        std::uint32_t attempt_id,
        const std::vector<std::pair<std::uint32_t, std::uint64_t>> & realized_by_pool,
        std::uint64_t sample_epoch = 0ULL);

    // Release an uncommitted or committed reservation entry.
    bool release(std::uint64_t reservation_id);

    // Release uncommitted reservations belonging to a failed (session_id, attempt_id).
    std::size_t release_attempt(std::uint64_t session_id, std::uint32_t attempt_id);

    // Release all reservations owned by session_id; returns number of released entries.
    std::size_t release_session(std::uint64_t session_id);

    // Sum remaining uncommitted bytes on mem_pool_id.
    std::uint64_t uncommitted_bytes(std::uint32_t mem_pool_id) const;

    // Sum same-baseline realized bytes held on mem_pool_id for callers sampling at sample_epoch.
    std::uint64_t held_realized_bytes(std::uint32_t mem_pool_id, std::uint64_t sample_epoch = 0ULL) const;

    // Effective committed bytes on mem_pool_id combining non-baseline realized allocation roots
    // and remaining uncommitted reservations without double-counting fulfilled roots or overlapping
    // byte intervals across multiple reservations.
    std::uint64_t effective_pool_committed(std::uint32_t mem_pool_id,
                                           const std::vector<AllocViewTag> & realized_views,
                                           std::uint64_t caller_sample_epoch = 0ULL) const;

    // Watermark-drop / hotplug admission pause control (blocks new reservations without mutating committed entries).
    void pause_pool(std::uint32_t mem_pool_id, std::string reason = "");
    void resume_pool(std::uint32_t mem_pool_id);
    bool is_pool_paused(std::uint32_t mem_pool_id) const;
    std::string pool_pause_reason(std::uint32_t mem_pool_id) const;

    std::size_t active_reservation_count() const;

    // Create a lifetime-safe RAII lease that releases all reservations owned by session_id
    // when the last copy of the lease is destroyed (safe regardless of ledger destruction order).
    std::shared_ptr<void> make_session_release_lease(std::uint64_t session_id);

    PoolReservationLedger();
    ~PoolReservationLedger();
    PoolReservationLedger(const PoolReservationLedger &) = delete;
    PoolReservationLedger & operator=(const PoolReservationLedger &) = delete;

private:
    struct State {
        mutable std::mutex mu;
        std::uint64_t next_id = 1ULL;
        std::vector<Entry> entries;
        std::map<std::uint32_t, std::string> paused_pools;
    };
    std::shared_ptr<State> state_;
};

// Process-wide default shared PoolReservationLedger (cross-DSO bridged when libllama is loaded).
PoolReservationLedger & default_pool_reservation_ledger();

struct DeviceFacts {
    std::int32_t device_idx = 0;          // Participating logical device slot assigned by caller
    std::int32_t native_device_idx = -1;  // Driver/backend native enumeration ordinal (info.device_index)
    std::uint32_t mem_pool_id = 0;
    std::string backend_name;             // Raw backend label reported by device info
    std::optional<BackendKind> resolved_backend;
    std::string gpu_arch;
    bool gpu_arch_is_device_label = false; // True if gpu_arch is only a backend label (e.g. ROCm0), not an ISA arch
    std::uint64_t vram_total_bytes = 0;
    std::uint64_t vram_free_bytes = 0;
    bool vram_free_known = false;           // Distinguishes known exact 0 free bytes from unsampled/unknown
    bool is_primary_display = false;
    bool is_unified_memory = false;
    bool is_adreno = false;
    bool is_mobile_gpu = false;
    bool is_apple_silicon = false;
    bool is_amd_rdna3 = false;
    bool is_amd_cdna_mfma = false;
    bool has_pinned_dma = false;          // Pinned host staging capability (distinct from cached D2H)
    bool has_host_cached_d2h = false;     // Fast CPU-cached D2H readback capability (e.g. HOST_CACHED)
    bool has_metal_direct_shared = false; // Runtime mach_vm_region probe result
    // Logical-index-invariant physical device identity & 3-state per-device display protection metadata
    std::string stable_device_id;                  // Canonical stable ID (e.g. "pci:0000:03:00.0", "luid:...", "metal:...")
    DisplayProbeState display_state = DisplayProbeState::Unknown;
    bool display_state_probed = false;             // True when display_state was explicitly probed or set
    bool has_display_output_evidence = false;
    bool has_render_activity_evidence = false;
    std::uint64_t probe_timestamp_ns = 0;
    std::string probe_reason;                      // Structured reason (e.g. drm_connector_enabled, drm_permission_denied, wsl2_dxg_desktop_shared, ...)
    std::optional<std::uint64_t> os_api_avail_cap_bytes; // Optional DXGI/Metal single-subtraction incremental API cap
    std::uint64_t lmkd_pressure_reserve_bytes = 0; // Android lmkd pressure reserve propagated from mobile probe
    bool is_android_mobile = false;
    bool is_display_active_or_unknown = false;     // Legacy mirror synchronized with display_state
    std::uint64_t sample_epoch = 0;                // Monotonic memory sampling epoch
    std::uint64_t device_vram_cap_bytes = 0;       // Optional independent per-device cap (0 = use vram_free_bytes)
};

// Resolves effective 3-state DisplayProbeState from DeviceFacts (respecting both probed 3-state
// metadata and backward-compatible synthetic fixtures).
DisplayProbeState effective_device_display_state(const DeviceFacts & dev) noexcept;

// Frozen physical-device-to-pool mapping shared across pre-load probing, execution, and post-load collection.
struct PhysicalPoolDeviceEntry {
    std::int32_t  logical_device_idx = 0;
    std::int32_t  native_device_idx  = -1;
    std::uint32_t mem_pool_id        = 0;
    std::string   stable_device_id;
    std::string   backend_name;
    std::string   device_name;
    bool          is_unified_memory  = false;
};

struct PhysicalPoolMap {
    std::uint32_t host_mem_pool_id = kDefaultHostRamMemPoolId;
    std::vector<PhysicalPoolDeviceEntry> devices;

    static PhysicalPoolMap freeze_from_devices(std::vector<DeviceFacts> & devices);
    std::optional<std::uint32_t> find_pool_for_stable_id(std::string_view stable_id) const noexcept;
    std::optional<std::uint32_t> find_pool_for_native_idx(std::string_view backend_name,
                                                          std::int32_t native_device_idx) const noexcept;
    std::optional<std::uint32_t> find_pool_for_logical_idx(std::int32_t device_idx) const noexcept;
    std::optional<std::int32_t> find_logical_idx_for_stable_id(std::string_view stable_id) const noexcept;
    std::optional<std::int32_t> find_logical_idx_for_native_idx(std::string_view backend_name,
                                                                std::int32_t native_device_idx) const noexcept;
    bool is_known_pool(std::uint32_t mem_pool_id) const noexcept;
};

// Mirrors all 14 compile-time ggml-ext capabilities from ppr::ggml_ext::CompileTimeCaps
// plus real per-extension ABI versions from ppr::ggml_ext::kAbiVersions (0 when disabled).
// Runtime Metal direct shared memory is tracked separately in DeviceFacts::has_metal_direct_shared.
struct ExtCaps {
    bool common_sched = false;
    bool hip_async_h2d = false;
    bool cuda_async_h2d = false;
    bool vulkan_async_h2d = false;
    bool vulkan_adreno_q4k = false;
    bool vulkan_fused_ops = false;
    bool vulkan_kv_quant_warm = false;
    bool vulkan_mmid_small_batch = false;
    bool hip_kv_quant_warm = false;
    bool cuda_kv_quant_warm = false;
    bool hip_fattn_kv_rows = false;
    bool hip_fattn_bias_scan_mask = false;
    bool hip_rdna3_mmvq = false;
    bool metal_top_k_rows = false;

    std::uint8_t common_sched_abi = 0;
    std::uint8_t hip_async_h2d_abi = 0;
    std::uint8_t cuda_async_h2d_abi = 0;
    std::uint8_t vulkan_async_h2d_abi = 0;
    std::uint8_t vulkan_adreno_q4k_abi = 0;
    std::uint8_t vulkan_fused_ops_abi = 0;
    std::uint8_t vulkan_kv_quant_warm_abi = 0;
    std::uint8_t vulkan_mmid_small_batch_abi = 0;
    std::uint8_t hip_kv_quant_warm_abi = 0;
    std::uint8_t cuda_kv_quant_warm_abi = 0;
    std::uint8_t hip_fattn_kv_rows_abi = 0;
    std::uint8_t hip_fattn_bias_scan_mask_abi = 0;
    std::uint8_t hip_rdna3_mmvq_abi = 0;
    std::uint8_t metal_top_k_rows_abi = 0;

    constexpr bool any_enabled() const noexcept {
        return common_sched || hip_async_h2d || cuda_async_h2d ||
               vulkan_async_h2d || vulkan_adreno_q4k || vulkan_fused_ops ||
               vulkan_kv_quant_warm || vulkan_mmid_small_batch ||
               hip_kv_quant_warm || cuda_kv_quant_warm ||
               hip_fattn_kv_rows || hip_fattn_bias_scan_mask ||
               hip_rdna3_mmvq || metal_top_k_rows;
    }
};

// Indexed by (device_idx, shape_key); aggregate view sets Supported only when all
// required relevant layer shapes report Supported.
struct DeviceOpCaps {
    std::int32_t device_idx = 0;
    std::string shape_key; // e.g. "k128_v128_q32_kv8_s0_nq1" or "all_relevant_layers"
    TriStateCap supports_fa_q8_0 = TriStateCap::Unknown;
    TriStateCap supports_fa_q4_0 = TriStateCap::Unknown;
    TriStateCap supports_fa_kv_rows = TriStateCap::Unknown;
    TriStateCap supports_top_k_rows = TriStateCap::Unknown;
    TriStateCap supports_fa_scan_mask_bias_indexed = TriStateCap::Unknown;
    TriStateCap supports_conv_2d_dw_direct = TriStateCap::Unknown;
    TriStateCap supports_bf16_mmid_down = TriStateCap::Unknown;
};

struct TopologyFacts {
    PhysicalTopology physical_topology = PhysicalTopology::Unknown;
    BackendKind backend = BackendKind::Cpu;
    std::vector<DeviceFacts> devices;
    std::vector<DeviceOpCaps> per_device_op_caps;
    std::int32_t primary_device_idx = 0;
    std::int32_t draft_device_idx = -1;
    bool is_multi_gpu = false;
    bool multi_gpu_layer_split = true; // True for standard layer split; false for row/non-layer split
    bool ppr_experts_enabled = false; // Model-load-time switch
    bool adreno_auto_fa_guard_active = false; // Adreno Vulkan with GGML_VK_DISABLE_F16 unset disables auto FA
    std::uint32_t host_mem_pool_id = kDefaultHostRamMemPoolId; // Canonical host RAM pool ID (shared with UMA when UMA active)
    PhysicalPoolMap pool_map;         // Frozen physical device/pool mapping
    ExtCaps ext_caps;                 // Compile-time capabilities
};

struct ModelTraits {
    // 1. MoE & FFN traits
    bool is_moe = false;
    std::uint32_t n_expert = 0;
    std::uint32_t n_expert_used = 0;
    std::uint32_t n_expert_groups = 0;
    std::uint32_t n_physical_moe_layers = 0; // Distinct physical blocks containing expert tensors (0 = unknown/dense)
    SparsityClass sparsity_class = SparsityClass::Dense;
    ExpertLayout expert_layout = ExpertLayout::none;
    bool has_any_ungated_moe_layer = false; // Conservative scan across all physical MoE layers
    bool has_mixed_expert_layouts = false;  // Multiple distinct layouts across MoE layers
    FfnActivation ffn_activation = FfnActivation::StandardSilu;
    bool has_expert_bias = false;
    bool has_expert_scale = false;
    bool has_expert_input_scale = false;
    bool has_scaled_quant_experts = false;
    bool has_mmid_down_bf16 = false;        // Engine execution predicate (distinct from weight storage dtype)
    bool has_bf16_down_weight = false;      // Storage dtype of Role::down weights is GGML_TYPE_BF16
    bool shared_physical_layers = false;
    std::uint64_t active_weight_bytes_b1 = 0;
    std::uint64_t total_expert_bytes = 0;      // Full physical expert pool footprint (source.expert_bytes())
    std::uint64_t total_non_expert_bytes = 0;  // Non-expert resident footprint (source.resident_tensor_bytes())

    // 2. Attention & state traits
    AttnTopology attn_topology = AttnTopology::FullDense;
    std::uint32_t n_layer_logical = 0;
    std::uint32_t n_layer_physical = 0;
    std::vector<std::uint32_t> logical_to_physical_layer;
    std::uint32_t n_layer_kv_full = 0;
    std::uint32_t n_layer_kv_swa = 0;
    std::uint32_t n_layer_recurrent = 0;
    bool has_kv_rows_native = false;
    bool has_bias_indexed = false;
    std::uint32_t kv_head_dim_k = 0;
    std::uint32_t kv_head_dim_v = 0;
    std::uint32_t kv_row_elements_k = 0;
    std::uint32_t kv_row_elements_v = 0;     // Max per-layer V row width (n_embd_v_gqa)
    std::uint32_t kv_max_row_elements_v = 0; // Effective V row width (respecting v_trans max width)
    bool kv_v_transposed = false;
    std::uint32_t kv_row_align_gcd = 0;
    bool kv_geometry_valid = false;
    bool kv_geometry_from_engine = false;
    bool engine_facts_populated = false;
    bool has_hybrid_dense_kv = false;
    bool has_recurrent_state = false;
    bool has_lazy_ple_table = false;
    TriStateCap group_identity_verified = TriStateCap::Unknown;
    std::vector<std::int32_t> per_layer_device_map;

    // 3. Quantization & storage traits (true dense 64-bit masks; safe for all ggml_type ordinals)
    std::uint64_t non_expert_quant_mask = 0;
    std::uint64_t expert_quant_mask = 0;
    bool is_mixed_quant_experts = false;
    bool has_aos_sidecar = false;
    bool aos_sidecar_valid = false;
    std::string aos_model_fingerprint_hex16;
    std::uint64_t aos_est_all_moe_bytes = 0;
    std::uint32_t aos_packable_experts = 0;
    std::string aos_active_sidecar_path;
    std::string aos_active_sidecar_origin;

    // 4. Speculative compatibility traits
    std::uint32_t n_layer_nextn = 0;
    bool arch_supports_mtp_graph = false;
    bool arch_supports_eagle3_layer_inp = false;
    bool arch_supports_eagle3_nextn = false;
    std::uint64_t nextn_weight_bytes = 0;       // Measured or upper-bound NextN draft block weights
    std::uint64_t estimated_draft_kv_bytes = 0; // Independent NextN draft KV cache bytes
    bool          draft_kv_bytes_already_typed = false; // True when estimated_draft_kv_bytes was probed at draft_kv_type_k/v

    // Explicit multi-slot recurrent/conv state rollback capabilities for speculative coordination.
    struct RecurrentRollbackCaps {
        bool          has_recurrent_layers           = false;
        bool          supports_snapshot_rollback     = false; // Per-token rollback snapshots (n_rs_seq > 0 && !rs_replay)
        bool          supports_replay_rollback       = false; // Pending-column replay rollback (n_rs_seq > 0 && rs_replay)
        bool          supports_full_checkpoint       = false; // Full per-slot state checkpoint save/restore
        std::uint32_t max_reject_depth               = 0u;    // Maximum safe single-step reject depth
        bool          intra_ubatch_contiguous_tail   = true;  // Partial seq_rm constrained to contiguous tail of last ubatch
        bool          supports_cross_ubatch_rollback = false; // Cross-microbatch rollback permitted (requires checkpoint)
        bool          supports_slot_cancel_clean     = true;  // Full seq_rm resets tail and rollback indices cleanly
        bool          supports_slot_reuse_clean      = true;  // Reused slot carries zero stale rollback state
        bool          neighbor_slot_isolated         = true;  // Per-sequence cells isolate rollback from neighbor slots
    };
    RecurrentRollbackCaps recurrent_rollback_caps{};
    bool has_explicit_recurrent_rollback_caps = false;

    // 5. Layer-count certainty, trunk/draft role split, and minimal per-layer resource manifest
    CountCertainty kv_full_layers_certainty   = CountCertainty::Unknown;
    CountCertainty swa_layers_certainty       = CountCertainty::Unknown;
    CountCertainty recurrent_layers_certainty = CountCertainty::Unknown;
    bool has_native_sparse_qsa                = false;
    bool has_valid_qsa_indexer                = false;
    bool has_k_only_kv_layout                 = false;
    bool has_corrupt_kv_shape                 = false;
    std::uint32_t n_embd                      = 0;
    std::uint32_t n_vocab                     = 0;
    std::uint32_t n_layer_trunk               = 0;
    std::uint32_t n_layer_trunk_full_attn     = 0;
    std::uint32_t n_layer_trunk_qsa           = 0;
    std::uint32_t n_layer_trunk_swa           = 0;
    std::uint32_t n_layer_trunk_recurrent     = 0;
    std::uint32_t n_layer_nextn_draft         = 0;
    std::uint32_t n_ple_layers                = 0;
    std::uint32_t n_hyper_connections         = 0;
    std::uint32_t swa_window                  = 0;
    std::uint32_t qsa_compress_ratio          = 0;
    std::uint32_t indexer_top_k               = 0;
    std::uint32_t indexer_head_count          = 0;
    std::uint32_t indexer_head_dim            = 0;
    std::uint32_t indexer_kpool_row           = 0;
    bool          has_engram_or_ngram_table   = false;
    std::uint32_t ple_ngram_size              = 0;
    std::uint64_t ple_static_table_bytes      = 0;
    bool          ple_table_included_in_non_expert_bytes = false;
    std::uint64_t estimated_recurrent_state_bytes = 0;
    std::uint64_t estimated_swa_kv_bytes      = 0;
    std::uint64_t estimated_ple_history_bytes = 0;
    std::uint64_t estimated_replay_scratch_bytes = 0;
    std::uint64_t estimated_indexer_kv_bytes  = 0;
    std::uint64_t estimated_draft_indexer_kv_bytes = 0;
    std::vector<LayerResourceDescriptor> layer_resources;
};

// Protect DraftSourceKind::None if a translation unit previously included X11/X.h (#define None 0L).
#ifdef None
#pragma push_macro("None")
#undef None
#define PPR_EXECUTION_FACTS_RESTORE_NONE_MACRO 1
#endif

enum class DraftSourceKind : std::uint8_t {
    None,
    ExplicitExternalPath,
    AutoDiscoveredExternal,
    BuiltinMtp,
    ZeroCostNgram,
};

struct DraftCandidateInfo {
    DraftSourceKind source_kind = DraftSourceKind::None;
    std::string spec_kind; // "ngram-mod" | "draft-mtp" | "draft-eagle3" | "draft" | "chained"
    std::string model_path;
    std::int32_t target_device_idx = -1;
    std::uint64_t weight_vram_bytes = 0;
    std::uint64_t kv_vram_bytes = 0;
    std::uint64_t compute_slack_bytes = 0;
    std::uint64_t shared_lm_head_bytes = 0;
    bool shares_target_lm_head = false;
    bool pre_load_compat_checked = false;
};

#ifdef PPR_EXECUTION_FACTS_RESTORE_NONE_MACRO
#undef PPR_EXECUTION_FACTS_RESTORE_NONE_MACRO
#pragma pop_macro("None")
#endif

struct WorkloadFacts {
    EntrypointKind entrypoint = EntrypointKind::LlamaServer;
    std::uint32_t n_parallel = 1;
    std::uint32_t n_ctx_total = 0;
    std::uint32_t n_ctx_per_slot = 0;
    std::uint32_t n_batch = 0;
    std::uint32_t n_ubatch = 0;
    bool kv_unified_requested = false;
    bool kv_offload_gpu = true; // True when KV cache is offloaded to GPU (false under -nkvo / CPU KV)
    bool cont_batching = false;
    bool cache_prompt = false;
    std::int32_t cache_ram_mib = 8192; // Prompt cache MiB (0 = disabled, <0 = unlimited)
    bool has_multimodal = false;
    bool is_decision_or_embed = false;
    std::uint32_t n_rs_seq = 0;
    bool rs_replay = false;
    bool prefer_prefill = false;           // Explicit prefill-first workload preference
    std::uint32_t requested_spec_draft_max = 0; // Requested draft depth (0 = strategy default)
};

struct HostEnvFacts {
    bool has_desktop_compositor = false;
    bool desktop_reserve_active = false;      // Effective guard state used for OS safety reserve
    std::uint64_t cgroup_v2_mem_limit_bytes = 0;
    std::uint64_t cgroup_v2_mem_current_bytes = 0;
    std::uint64_t cgroup_v2_avail_bytes = 0;  // Container incremental available RAM from cgroup v2 hierarchy
    bool cgroup_v2_avail_known = false;       // Distinguishes known exact 0 cgroup avail from unsampled 0
    bool cgroup_v2_limit_active = false;
    std::uint64_t os_safety_reserve_bytes = 0; // Pre-load base OS safety reserve (+ fixed overhead)
    bool has_settled_host_budget = false;
    std::uint64_t settled_os_safety_reserve_bytes = 0; // Settled broker reserve (may be 0 on passthrough)
    std::uint64_t host_ram_total_bytes = 0;
    std::uint64_t host_ram_avail_bytes = 0;
    bool host_ram_avail_known = false;        // Distinguishes known exact 0 avail bytes from unsampled/unknown
    std::uint64_t host_ram_physical_avail_bytes = 0; // Physical host MemAvailable before cgroup intersection
    bool host_ram_physical_avail_known = false;
    bool cgroup_v2_missing_current = false;   // True if finite cgroup memory.max lacked readable memory.current
    std::vector<CgroupV2LevelBound> cgroup_v2_levels; // Per-level nested cgroup v2 bounds
    std::uint64_t android_lmkd_pressure_reserve_bytes = 0; // Host-level Android LMKD/PSI pressure reserve
    bool same_physical_disk = true;           // Conservative default: true unless split-disk is proven
    bool storage_topology_known = false;      // True only when both model & KV device IDs resolved non-empty
    std::string model_block_dev_id;
    std::string kv_disk_block_dev_id;
    bool io_uring_available = false;          // Strictly true only when io_uring_cap == Supported
    bool o_direct_supported = false;          // Strictly true only when all relevant targets verified Supported
    TriStateCap io_uring_cap = TriStateCap::Unknown;
    TriStateCap model_o_direct_cap = TriStateCap::Unknown;
    TriStateCap aos_o_direct_cap = TriStateCap::Unknown;
    TriStateCap kv_o_direct_cap = TriStateCap::Unknown;
    std::uint32_t fs_block_size = 4096;
    std::string host_os_override; // Optional canonical OS override ("linux"|"macos"|"android"|"windows"|"other")
};

struct ExecutionFacts {
    ProbeStage stage = ProbeStage::PreLoad;
    std::string gguf_arch_tag; // Used only for [match].arch; never hardcoded inside passes
    TopologyFacts topology;
    ModelTraits model;
    WorkloadFacts workload;
    HostEnvFacts host;
    std::vector<DraftCandidateInfo> draft_candidates;
    std::vector<AllocViewTag> alloc_views;
    // Optional pre-load budget classification deductions (default 0 preserves legacy/synthetic callers).
    std::uint64_t estimated_kv_bytes = 0;
    std::uint64_t f16_equiv_kv_bytes = 0;
    bool          kv_is_fp16_or_bf16 = true;
    ggml_type     kv_type_k = GGML_TYPE_F16;
    ggml_type     kv_type_v = GGML_TYPE_F16;
    ggml_type     draft_kv_type_k = GGML_TYPE_F16;
    ggml_type     draft_kv_type_v = GGML_TYPE_F16;
    bool          has_explicit_draft_kv_types = false;
    std::uint64_t compute_workspace_bytes = 0;
    std::uint64_t driver_misc_reserve_bytes = 0;
    std::uint64_t safety_headroom_bytes = 0;
    std::string   model_path;
    std::uint64_t fixed_overhead_bytes = 0;
    std::uint64_t uma_shared_vram_bytes = 0;
    bool          model_weights_already_in_baseline = false;
};

// Runtime read-only telemetry snapshot (sampled independently of control-plane policy_version).
struct RuntimeTelemetryFacts {
    std::uint64_t telemetry_tick = 0;
    std::uint32_t active_generating_slots = 0;
    std::uint32_t active_prefill_slots = 0;
    bool has_urgent_starved_slot = false;
    std::uint32_t p0_io_inflight_count = 0;
    float ema_union_misses_layer = 0.0f;
    float ema_h2d_mib_per_step = 0.0f;
    float kv_active_util_pct = 0.0f;
    float spill_ram_dirty_ratio = 0.0f;
};

// Read-only catalog and collector for environment variables read outside runtime_config.cpp.
enum class ScatteredEnvScope : std::uint8_t {
    SrcInclude = 0,               // Direct getenv in core src/ or include/ppr/
    EnginePatch = 1,              // Direct getenv in engine adapter patch
    BackendReadOnlyException = 2, // Backend-only diagnostic or hardware disable toggle
    HostSessionEnv = 3,           // OS desktop/session detection variable
    EngineDiagnosticException = 4, // Engine-only diagnostic trace variable (separate from adapter count)
};

struct ScatteredEnvDescriptor {
    std::string_view env_name;
    std::string_view canonical_target;
    ScatteredEnvScope scope = ScatteredEnvScope::SrcInclude;
    std::string_view reader_location;
    bool has_static_latch = false;
};

struct ScatteredEnvObservation {
    std::string_view env_name;
    std::string_view canonical_target;
    ScatteredEnvScope scope = ScatteredEnvScope::SrcInclude;
    std::string_view reader_location;
    bool has_static_latch = false;
    bool present = false;
    std::string raw_value; // Captured verbatim without parsing or tightening validation
};

struct ScatteredEnvSnapshot {
    std::vector<ScatteredEnvObservation> entries; // Sorted by env_name

    const ScatteredEnvObservation * find(std::string_view env_name) const noexcept;
    std::size_t count_present(ScatteredEnvScope scope) const noexcept;
};

// Optional pre-sampled inputs so callers reuse an existing single sample with zero duplicate probes.
struct HostEnvProbeOptions {
    std::optional<DesktopEnvironmentProbe> desktop_probe;
    std::optional<bool> guard_active_override;
    std::optional<HostMemory> host_memory;
    std::optional<std::uint64_t> initial_avail_host_override; // e.g. PprHostBudgetBroker::initial_avail_host_bytes()
    std::optional<std::uint64_t> cgroup_limit_override;
    std::optional<std::uint64_t> host_ram_total_override;
    std::optional<std::uint64_t> android_lmkd_pressure_reserve_override;
    std::optional<HostBudgetPlan> settled_host_budget_plan;
    std::uint64_t fixed_overhead_bytes = 0;
    std::string model_path;
    std::string kv_disk_dir;
    std::optional<IoCapabilityProbe> io_capability_probe;
    bool io_capability_probe_checked_o_direct = false;
    std::optional<TriStateCap> io_uring_cap;
    std::optional<TriStateCap> model_o_direct_cap;
    std::optional<TriStateCap> aos_o_direct_cap;
    std::optional<TriStateCap> kv_o_direct_cap;
    std::optional<std::uint32_t> fs_block_size_override;
};

// Optional overrides when sampling DeviceFacts from DeviceInfo without extra driver probes.
struct DeviceFactsProbeOptions {
    bool is_primary_display = false;
    bool confirmed_headless = false; // False => conservatively treat display status as active/unknown
    std::optional<DeviceDisplayProbe> display_probe;
    std::optional<DisplayProbeState>  display_state_override;
    bool has_metal_direct_shared = false;
    std::optional<std::string> native_arch_override;
    std::optional<bool> has_pinned_dma_override;
    std::optional<bool> is_apple_silicon_override;
    std::optional<bool> is_android_mobile_override;
    std::uint64_t sample_epoch = 0;
};

// Per-layer KV geometry input supplied by the engine (authoritative PostLoad facts).
struct EngineLayerKvInfo {
    bool is_recurrent = false;
    bool is_swa = false;
    std::uint32_t n_embd_k_gqa = 0;
    std::uint32_t n_embd_v_gqa = 0;
    std::uint32_t head_dim_k = 0;
    std::uint32_t head_dim_v = 0;
    LayerRole       role                   = LayerRole::Trunk;
    std::uint32_t   physical_block_idx     = 0;
    bool            has_physical_block_idx = false;
    bool            has_attention_kv       = false; // True when attention KV coexists with recurrent/conv state
    bool            has_conv_or_recurrent  = false; // True when conv/recurrent state coexists with attention KV
    bool            has_native_sparse_qsa  = false;
    std::uint32_t   qsa_compress_ratio     = 0;
    bool            has_ple_or_table       = false;
    bool            has_indexer_cache      = false;
    std::uint32_t   indexer_row_elems      = 0;
    std::int32_t    kv_source_layer        = -1; // -1 = owns its KV storage
    std::uint32_t   head_count_q           = 0;
    std::uint32_t   head_count_kv          = 0;
    KvStorageLayout kv_layout              = KvStorageLayout::StandardKV;
    std::uint64_t   recurrent_state_bytes_per_seq = 0;
    std::uint64_t   conv_state_bytes_per_seq = 0;
    std::uint64_t   replay_scratch_bytes   = 0;
    std::uint64_t   ple_history_bytes_per_seq = 0;
};

// Read-only engine-level model facts supporting both PPR_EXPERTS=0 and PPR_EXPERTS=1
// without hardcoding architecture names inside passes.
struct EngineModelFactsInput {
    std::string gguf_arch_tag;

    std::uint32_t n_layer_logical = 0;
    std::uint32_t n_layer_physical = 0; // 0 => defaults to n_layer_logical (or ExpertSource::layers())
    std::vector<std::uint32_t> logical_to_physical_layer;
    std::vector<std::int32_t> per_layer_device_map; // -1 = CPU, >= 0 = logical GPU device slot

    bool is_moe = false;
    std::uint32_t n_expert = 0;
    std::uint32_t n_expert_used = 0;
    std::uint32_t n_expert_groups = 0;
    std::uint32_t n_physical_moe_layers = 0;
    std::vector<ExpertLayout> per_phys_layer_expert_layout;
    ExpertLayout fallback_expert_layout = ExpertLayout::none;
    FfnActivation ffn_activation = FfnActivation::Other; // Conservative default unless engine confirms
    bool has_swiglu_clamp = false;
    bool has_expert_bias = false;
    bool has_expert_scale = false;
    bool has_expert_input_scale = false;
    bool has_scaled_quant_experts = false;
    bool arch_requires_mmid_down_bf16 = false; // Authoritative llm_arch_mmid_down_bf16(arch)
    bool has_bf16_down_weight = false;         // Storage weight dtype (distinct from execution predicate)
    std::uint64_t active_weight_bytes_b1 = 0;
    std::uint64_t total_expert_bytes = 0;
    std::uint64_t total_non_expert_bytes = 0;

    AttnTopology attn_topology = AttnTopology::FullDense;
    bool has_kv_rows_native = false;
    bool has_bias_indexed = false;
    bool has_hybrid_dense_kv = false;
    bool has_recurrent_state = false;
    bool has_lazy_ple_table = false;
    bool kv_v_transposed = false;
    std::uint32_t kv_head_dim_k = 0;
    std::uint32_t kv_head_dim_v = 0;
    std::uint32_t kv_n_embd_v_gqa_max = 0;
    std::vector<EngineLayerKvInfo> per_layer_kv;

    std::vector<ggml_type> non_expert_weight_types;
    std::vector<ggml_type> expert_weight_types;

    std::uint32_t n_layer_nextn = 0;
    bool arch_supports_mtp_graph = false;
    bool arch_supports_eagle3_layer_inp = false;
    bool arch_supports_eagle3_nextn = false;

    // Extended structural resource & certainty metadata (additive, default-initialized)
    CountCertainty kv_full_layers_certainty   = CountCertainty::Unknown;
    CountCertainty swa_layers_certainty       = CountCertainty::Unknown;
    CountCertainty recurrent_layers_certainty = CountCertainty::Unknown;
    bool has_native_sparse_qsa                = false;
    bool has_valid_qsa_indexer                = false;
    std::uint32_t n_embd                      = 0;
    std::uint32_t n_vocab                     = 0;
    std::uint32_t n_hyper_connections         = 0;
    std::uint32_t swa_window                  = 0;
    std::uint32_t qsa_compress_ratio          = 0;
    std::uint32_t indexer_top_k               = 0;
    std::uint32_t indexer_head_count          = 0;
    std::uint32_t indexer_head_dim            = 0;
    std::uint32_t indexer_kpool_row           = 0;
    bool          has_engram_or_ngram_table   = false;
    std::uint32_t ple_ngram_size              = 0;
    std::uint64_t ple_static_table_bytes      = 0;
    bool          ple_table_included_in_non_expert_bytes = false;
    std::uint64_t estimated_recurrent_state_bytes = 0;
    std::uint64_t estimated_swa_kv_bytes      = 0;
    std::uint64_t estimated_ple_history_bytes = 0;
    std::uint64_t estimated_replay_scratch_bytes = 0;
    std::uint64_t estimated_indexer_kv_bytes  = 0;
    std::uint64_t estimated_draft_indexer_kv_bytes = 0;
    std::uint64_t nextn_weight_bytes          = 0;
    std::uint64_t estimated_draft_kv_bytes    = 0;
    ModelTraits::RecurrentRollbackCaps recurrent_rollback_caps{};
    bool has_explicit_recurrent_rollback_caps = false;
};

// Bit 63 is reserved for unknown/out-of-range ggml_type values; GGML_TYPE_COUNT maps to 0.
inline constexpr std::uint64_t kUnknownQuantTypeBit = 1ULL << 63u;

// Canonical name and legacy bridge helpers.
const char * physical_topology_name(PhysicalTopology topology) noexcept;
PhysicalTopology from_device_topology_class(DeviceTopologyClass topology) noexcept;
DeviceTopologyClass to_device_topology_class(PhysicalTopology topology) noexcept;

const char * policy_env_class_name(PolicyEnvClass cls) noexcept;
PolicyEnvClass derive_policy_env_class(EnvClass env_class, PhysicalTopology topology) noexcept;

const char * tri_state_cap_name(TriStateCap cap) noexcept;
TriStateCap combine_tri_state_cap(TriStateCap lhs, TriStateCap rhs) noexcept;

const char * backend_kind_name(BackendKind kind) noexcept;
std::optional<BackendKind> try_backend_kind_from_preference(BackendPreference pref) noexcept;
std::optional<BackendKind> infer_backend_kind_from_name(std::string_view backend_name) noexcept;
BackendKind from_backend_preference(BackendPreference pref) noexcept;
BackendPreference to_backend_preference(BackendKind kind) noexcept;

const char * entrypoint_kind_name(EntrypointKind kind) noexcept;
const char * sparsity_class_name(SparsityClass cls) noexcept;
SparsityClass classify_sparsity(bool is_moe, std::uint32_t n_expert) noexcept;

const char * weight_residency_tier_name(WeightResidencyTier tier) noexcept;
const char * kv_residency_tier_name(KvResidencyTier tier) noexcept;
const char * attn_topology_name(AttnTopology topology) noexcept;
const char * count_certainty_name(CountCertainty certainty) noexcept;
const char * layer_role_name(LayerRole role) noexcept;
const char * kv_storage_layout_name(KvStorageLayout layout) noexcept;
const char * alloc_resource_role_name(AllocResourceRole role) noexcept;
const char * alloc_resource_kind_name(AllocResourceKind kind) noexcept;
const char * alloc_root_scope_name(AllocRootScope scope) noexcept;
const char * alloc_accounting_kind_name(AllocAccountingKind kind) noexcept;
const char * alloc_overlap_policy_name(AllocOverlapPolicy policy) noexcept;
const char * receipt_verify_state_name(ReceiptVerifyState state) noexcept;
const char * receipt_reuse_kind_name(ReceiptReuseKind kind) noexcept;

// Engine-identical context and microbatch normalization matching llama_context construction.
struct NormalizedContextDims {
    std::uint32_t n_ctx     = 0;
    std::uint32_t n_ctx_seq = 0;
    std::uint32_t n_batch   = 0;
    std::uint32_t n_ubatch  = 0;
    std::uint32_t n_seq_max = 1;
    std::uint32_t n_stream  = 1;
};

NormalizedContextDims normalize_context_dims(std::uint32_t n_ctx_req,
                                             std::uint32_t n_ctx_train,
                                             std::uint32_t n_seq_max,
                                             std::uint32_t n_batch_req,
                                             std::uint32_t n_ubatch_req,
                                             bool          kv_unified,
                                             bool          causal_attn = true) noexcept;

// Quant-block-aligned safe row byte calculation (never invokes ggml_row_size on unaligned dims).
bool safe_ggml_row_size(ggml_type type, std::uint32_t ne0, std::uint64_t & out_bytes) noexcept;

// Canonical structural trunk model identity shared by pre-load probes and live Phase 5 verification.
std::string compute_trunk_model_identity(std::string_view arch,
                                         std::uint32_t n_layer_physical,
                                         std::uint32_t n_layer_logical,
                                         std::uint32_t n_expert,
                                         std::uint32_t n_embd,
                                         std::uint32_t n_vocab);
std::string compute_expected_trunk_identity(const ExecutionFacts & facts);

// Exact ISWA SWA cache cell-count formula matching llama_kv_cache_iswa:
//   swa_full ? n_ctx_base : pad256(min(n_ctx_base, n_swa * (unified ? n_seq_max : 1) + n_ubatch))
std::uint32_t compute_iswa_swa_cell_count(std::uint32_t n_swa,
                                          std::uint32_t n_ctx_base,
                                          std::uint32_t n_seq_max,
                                          std::uint32_t n_ubatch,
                                          bool          unified,
                                          bool          swa_full) noexcept;

// Exact per-layer recurrent, convolution, rollback replay scratch, and PLE conv history sizing
// matching llama_memory_recurrent tensor allocation.
RecurrentLayerStateBreakdown compute_recurrent_layer_state_bytes(const RecurrentStateParams & params) noexcept;

// Compile-time capability and ABI sampling (single source of truth, zero allocation).
ExtCaps sample_compile_time_ext_caps() noexcept;

// Per-shape operator capability key formatting and strict tri-state aggregation.
// Coarse 3-arg key helper (retained for compatibility); prefer the full 5/6-arg overload
// covering all Q8 FlashAttention probe dimensions (head_dim_k, head_dim_v, n_head, n_head_kv, has_sinks, n_q).
std::string make_op_shape_key(std::uint32_t head_dim_k,
                              std::uint32_t head_dim_v,
                              std::uint32_t n_head_kv);
std::string make_op_shape_key(std::uint32_t head_dim_k,
                              std::uint32_t head_dim_v,
                              std::uint32_t n_head,
                              std::uint32_t n_head_kv,
                              bool has_sinks,
                              std::uint32_t n_q = 0);

DeviceOpCaps aggregate_device_op_caps(std::int32_t device_idx,
                                      const std::vector<DeviceOpCaps> & per_shape_caps);
DeviceOpCaps aggregate_device_op_caps(std::int32_t device_idx,
                                      const std::vector<DeviceOpCaps> & per_shape_caps,
                                      const std::vector<std::string> & required_shape_keys);

// True dense 64-bit quantization bitmask mapping (unique bit per valid ggml_type;
// GGML_TYPE_COUNT sentinel returns 0; unknown/out-of-range returns kUnknownQuantTypeBit).
std::uint64_t quant_type_dense_bit(ggml_type type) noexcept;
bool quant_mask_contains(std::uint64_t mask, ggml_type type) noexcept;

// Greatest common divisor across KV layer row widths (exact parity with kv_budget_broker.cpp:
// skips {0, 0} empty layers, rejects {0, V>0}, permits {K>0, 0}, returns 0 when none remain).
std::uint32_t compute_kv_row_align_gcd(const std::vector<KvLayerGeometry> & geoms) noexcept;

// Overflow-checked KV row geometry helper from per-layer KV head counts and head dimensions.
void populate_kv_geometry_from_heads(const std::vector<std::uint32_t> & kv_heads,
                                     std::uint32_t head_dim_k,
                                     std::uint32_t head_dim_v,
                                     ModelTraits & out);

// Pure OS safety reserve calculation (exact byte-for-byte parity with kv_budget_broker.cpp).
std::uint64_t compute_os_safety_reserve_bytes(std::uint64_t avail_bytes,
                                              bool desktop_active,
                                              std::uint64_t fixed_overhead_bytes = 0) noexcept;

// Deterministic physical-pool allocation view accounting (order-independent, overflow-checked).
PoolAccountingSummary account_alloc_views_by_pool(const std::vector<AllocViewTag> & views);

// Read-only samplers aligned with legacy sampling points (zero trial allocations).
DeviceFacts sample_device_facts_from_info(const DeviceInfo & info,
                                          std::int32_t device_idx,
                                          std::uint32_t mem_pool_id,
                                          const DeviceFactsProbeOptions & opts);

DeviceFacts sample_device_facts_from_info(const DeviceInfo & info,
                                          std::int32_t device_idx,
                                          std::uint32_t mem_pool_id,
                                          bool is_primary_display,
                                          bool has_metal_direct_shared = false);

void sample_model_traits_from_expert_source(const ExpertSource & source,
                                            ModelTraits & out,
                                            std::string * out_gguf_arch_tag = nullptr);

void sample_model_traits_from_engine_facts(const EngineModelFactsInput & engine,
                                           ModelTraits & out,
                                           const ExpertSource * source = nullptr,
                                           std::string * out_gguf_arch_tag = nullptr);

HostEnvFacts sample_host_env_facts(const HostEnvProbeOptions & opts = {});

// Canonical host OS and UMA budget platform classification shared across planner, rules, and match filters.
const char * classify_host_os_name() noexcept;
const char * classify_host_os_name(const HostEnvFacts & host) noexcept;
bool is_valid_host_os_name(std::string_view os) noexcept;
UmaBudgetPlatform classify_host_uma_budget_platform(const HostEnvFacts & host) noexcept;
UmaBudgetPlatform classify_device_uma_budget_platform(const DeviceFacts & dev,
                                                      const HostEnvFacts * host = nullptr) noexcept;
UmaBudgetPlatform classify_primary_uma_budget_platform(const ExecutionFacts & facts) noexcept;

// Read-only scattered environment registry and observation collector (zero validation tightening).
const std::vector<ScatteredEnvDescriptor> & scattered_env_registry();
ScatteredEnvSnapshot sample_scattered_env_snapshot();

} // namespace ppr
