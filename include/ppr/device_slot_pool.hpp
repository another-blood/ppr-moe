#pragma once

#include "ppr/device_backend.hpp"
#include "ppr/expert_source.hpp"
#include "ppr/pinned_ring.hpp"
#include "ppr/slot_pool.hpp"

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace ppr {

struct DeviceVramBudgetOptions {
    std::uint64_t resident_non_expert_bytes = 0;
    std::uint64_t kv_and_ssm_bytes = 0;
    std::uint64_t compute_workspace_bytes = 0;
    // 0 = auto-resolved from desktop_guard (1536 MiB when desktop guard active, 256 MiB headless CLI).
    std::uint64_t safety_headroom_bytes = 0;
    std::uint64_t cs_budget_cap_bytes = 0; // 0 = no extra cap beyond available VRAM & model size
    DesktopVramGuardMode desktop_guard = DesktopVramGuardMode::auto_detect;
    // Optional probe override for deterministic tests; nullptr runs live probe_desktop_environment().
    const DesktopEnvironmentProbe * desktop_probe_override = nullptr;
    // Optional resolved desktop VRAM cap percentage (<0.0 = fall back to PPR_DESKTOP_VRAM_MAX_PCT env,
    // 0.0 = explicitly disabled, [50.0, 99.5] = authoritative cap).
    double desktop_vram_max_pct = -1.0;
    // Optional per-device 3-state display probe (preferred over legacy boolean flag).
    std::optional<DeviceDisplayProbe> device_display_probe;
    // Legacy compatibility fallback used only when device_display_probe is unset and desktop_probe_override is set.
    bool is_primary_display_device = true;
};

struct DeviceVramBudgetPlan {
    std::uint64_t total_vram_bytes = 0;
    std::uint64_t observed_free_vram_bytes = 0;
    std::uint64_t resident_non_expert_bytes = 0;
    std::uint64_t kv_and_ssm_bytes = 0;
    std::uint64_t compute_workspace_bytes = 0;
    std::uint64_t safety_headroom_bytes = 0;
    std::uint64_t available_for_cs_bytes = 0;
    std::uint64_t max_chunk_bytes = kDefaultMaxDeviceChunkBytes;
    ResolvedDesktopVramGuard desktop_guard{};
    bool fits = false;
    std::string error;

    std::string json() const;
};

// Explicit fail-closed VRAM budget planner. Reserves desktop/compositor safety
// headroom (default 1536 MiB) plus resident non-expert, KV/SSM, and compute buffers
// before exposing discretionary VRAM CS budget. Never allows silent GTT spill.
DeviceVramBudgetPlan plan_device_vram_budget(const DeviceInfo & device,
                                             const ExpertSource & source,
                                             const DeviceVramBudgetOptions & options = {});

struct DeviceSlotPoolConfig {
    std::uint64_t vram_cs_budget_bytes = 0;
    std::uint64_t max_chunk_bytes = 0; // 0 = use DeviceInfo::max_chunk_bytes
    std::vector<double> class_weights;
    // Extra sentinel/guard slots per active class (e.g. 1 for HeteroExperts guard_slot).
    // Accounted against both max_chunk_bytes and vram_cs_budget_bytes during planning.
    std::size_t extra_guard_slots = 0;
    // Optional hard cap on usable slots per bank class (0 = unlimited).
    // On Metal, ggml_metal_op_mul_mat_id_use_mm() requires src0->ne[2] <= 1024 to engage
    // simdgroup_mm GEMM (kernel_mul_mm_id); capping usable slots to 1023 (+1 guard slot = 1024)
    // lets DeviceSlotPool auto-split large classes into sub-classes so every paged layer stays
    // on the fast GEMM prefill path without shrinking total VRAM pool capacity.
    std::size_t max_slots_per_class = 0;
    // Optional subset of layer indices to include in bank classes (empty = all MoE layers).
    // Allows HeteroExperts to plan paged sub-classes strictly over non-resident paged layers.
    std::vector<std::size_t> active_layers;
};

struct DeviceSlotClassPlan {
    std::size_t class_id = 0;
    BankClassKey key;
    std::vector<std::size_t> layers;
    std::size_t experts_per_layer = 0;
    std::size_t total_experts = 0;
    std::size_t max_top_k = 0;
    std::size_t stride = 0;
    std::size_t slots = 0;
    std::array<std::size_t, 3> role_chunk_bytes{};
    std::size_t total_bytes = 0;
    bool fallback_to_host = false;
    double effective_weight = 0.0;
};

struct DeviceSlotLayerPlan {
    std::size_t layer = 0;
    std::size_t class_id = 0;
    std::size_t experts = 0;
    std::size_t top_k = 0;
    std::array<std::size_t, 3> role_bytes{};
};

struct DeviceSlotPoolPlan {
    std::uint64_t max_chunk_bytes = kDefaultMaxDeviceChunkBytes;
    std::vector<DeviceSlotClassPlan> classes;
    std::vector<DeviceSlotLayerPlan> layers;
    std::size_t total_slots = 0;
    std::size_t total_bytes = 0;
    std::size_t total_chunks = 0;
    std::size_t active_classes = 0;
    std::size_t fallback_classes = 0;
    std::size_t max_active_class_slots = 0;

    std::string json() const;
};

// Plans a chunk-safe (<= max_chunk_bytes per role DeviceChunk) VRAM SoA slot pool.
// If a discovered BankClass would exceed max_chunk_bytes on any role array, its layers
// are split deterministically across sub-classes so every layer still binds to one
// contiguous SoA role chunk per role (0 ggml diff) while strictly obeying <= 4 GiB.
DeviceSlotPoolPlan plan_device_slot_pool(const ExpertSource & source,
                                         const DeviceInfo & device,
                                         const DeviceSlotPoolConfig & config);

// Memory residency regime classification for MoE resident/paged split planning.
enum class MemoryRegime : std::uint8_t {
    Q1FullRes     = 0,
    Q2TypeCUpload = 1,
    Q3TypeCDisk   = 2,
    Q4aUmaMid     = 3,
    Q4bUmaLow     = 4,
};

const char * memory_regime_name(MemoryRegime regime) noexcept;

struct PagedFloorInput {
    DeviceTopologyClass topology = DeviceTopologyClass::discrete_gpu;
    bool is_adreno_vulkan = false;
    bool is_upload_bound_typec = false;
    double gross_residency_ratio = 0.0;
    bool fits_all_resident = false;
    std::size_t experts_per_layer = 0;
    std::size_t top_k = 0;
    std::uint32_t effective_ubatch = 512;
    std::uint32_t explicit_paged_floor_pct = 0; // 0 = auto, [20..95] = manual override
};

struct PagedFloorDecision {
    MemoryRegime regime = MemoryRegime::Q3TypeCDisk;
    std::uint32_t floor_bps = 2500;
    std::uint32_t floor_pct = 25;
    double active_working_set_est = 0.0;
    std::uint32_t effective_ubatch = 512;
    bool explicit_override = false;
    const char * reason = "q3_typec_disk_conservative";
};

// Single-source pure classifier and paged-floor estimator shared by JointCapacitySolver
// and HeteroExperts resident-layer selection.
PagedFloorDecision compute_effective_paged_floor_bps(const PagedFloorInput & input) noexcept;

// Pure per-device resident-layer selection planner.
// Accounts for splittable per-layer paged bank capacity (matching DeviceSlotPool multi-bank
// splitting) and updates per-class resident lock counts dynamically only when a layer locks.
struct HeteroResidentLayerInput {
    std::size_t layer_id = 0;
    std::size_t class_id = 0;
    std::uint64_t resident_bytes = 0;
    std::uint64_t max_paged_alloc_bytes = 0;
    std::size_t virt_ref_count = 1;
    bool can_be_resident = true;
};

struct HeteroResidentPlanInput {
    std::vector<HeteroResidentLayerInput> layers;
    std::size_t num_classes = 0;
    std::uint64_t dev_hard_budget = 0;
    std::uint64_t min_paged_floor = 0;
    DeviceTopologyClass topology = DeviceTopologyClass::discrete_gpu;
    bool is_adreno_vulkan = false;
    std::uint64_t host_usable_for_hs = 0;
    std::size_t experts_per_layer = 0;
    std::size_t top_k = 0;
    std::uint32_t effective_ubatch = 512;
    std::uint32_t explicit_paged_floor_pct = 0; // 0 = auto, [20..95] = manual override
};

struct HeteroResidentPlanResult {
    std::vector<std::size_t> resident_layers;
    std::uint64_t resident_bytes = 0;
    std::uint64_t rem_paged_bytes = 0;
    std::size_t rem_paged_count = 0;
    MemoryRegime memory_regime = MemoryRegime::Q1FullRes;
    std::uint32_t effective_paged_floor_bps = 0;
    std::uint32_t effective_paged_floor_pct = 0;
    double paged_residency_ratio = 1.0;
    bool explicit_paged_floor_override = false;
    const char * floor_reason = "q1_full_resident";
};

HeteroResidentPlanResult select_hetero_resident_layers(const HeteroResidentPlanInput & input);

struct DeviceSlotPoolStats {
    std::size_t total_slots = 0;
    std::size_t total_bytes = 0;
    std::size_t total_chunks = 0;
    std::uint64_t requests = 0;
    std::uint64_t hits = 0;
    std::uint64_t evictions = 0;
    std::uint64_t miss_bytes = 0;
    std::uint64_t host_hs_hits = 0;
    std::uint64_t nvme_reads = 0;
    std::uint64_t h2d_bytes = 0;
    std::uint64_t prefetch_admitted = 0;
    std::uint64_t prefetch_ready = 0;
    std::uint64_t prefetch_hits = 0;
    std::uint64_t probation_evictions = 0;
    std::uint64_t inflight_waits = 0;
    std::uint64_t fence_stream_waits = 0;
};

// Backend-agnostic VRAM-domain BankClass SoA SlotPool (Type C v1.0).
// Manages <= max_chunk_bytes DeviceChunks per (class, role), whole-expert atomic
// state transitions with Probation anti-pollution, single-reader deduplication,
// and async completion via uint64_t ready_fence.
class DeviceSlotPool {
public:
    class DecodeLease {
    public:
        DecodeLease() = default;
        ~DecodeLease() noexcept;
        DecodeLease(DecodeLease && other) noexcept;
        DecodeLease & operator=(DecodeLease &&) = delete;
        DecodeLease(const DecodeLease &) = delete;
        DecodeLease & operator=(const DecodeLease &) = delete;

        bool active() const noexcept { return active_ && owner_ != nullptr; }
        std::size_t layer() const noexcept { return layer_; }
        std::size_t class_id() const noexcept { return class_id_; }
        std::size_t class_slots() const noexcept { return class_slots_; }
        std::size_t count() const noexcept { return count_; }
        const std::array<DeviceChunk, 3> & role_chunks() const noexcept { return role_chunks_; }
        const std::uint8_t * already_ready() const noexcept { return already_ready_.data(); }
        std::size_t physical_slot(std::size_t logical_slot) const noexcept { return phys_slots_[logical_slot]; }
        std::array<std::size_t, 3> slot_byte_offsets(std::size_t logical_slot) const noexcept {
            return slot_offsets_[logical_slot];
        }

        // Commits newly transferred demand-miss slots with optional async `ready_fence`
        // (recorded after H2D copies on transfer_h2d) and unpins all slots in this group.
        void commit(std::uint64_t ready_fence = 0) noexcept;

    private:
        friend class DeviceSlotPool;
        DeviceSlotPool * owner_ = nullptr;
        std::size_t layer_ = 0;
        std::size_t class_id_ = 0;
        std::size_t class_slots_ = 0;
        std::size_t count_ = 0;
        std::array<DeviceChunk, 3> role_chunks_{};
        std::vector<std::int32_t> expert_ids_;
        std::vector<std::size_t> phys_slots_;
        std::vector<std::array<std::size_t, 3>> slot_offsets_;
        std::vector<std::uint8_t> already_ready_;
        bool active_ = false;
        bool committed_ = false;
    };

    class PrefetchLease {
    public:
        PrefetchLease() = default;
        ~PrefetchLease() noexcept;
        PrefetchLease(PrefetchLease && other) noexcept;
        PrefetchLease & operator=(PrefetchLease && other) noexcept;
        PrefetchLease(const PrefetchLease &) = delete;
        PrefetchLease & operator=(const PrefetchLease &) = delete;

        bool valid() const noexcept { return active_ && owner_ != nullptr; }
        std::size_t layer() const noexcept { return layer_; }
        std::size_t expert() const noexcept { return expert_; }
        std::size_t class_id() const noexcept { return class_id_; }
        std::size_t physical_slot() const noexcept { return phys_slot_; }
        const std::array<DeviceChunk, 3> & role_chunks() const noexcept { return role_chunks_; }
        const std::array<std::size_t, 3> & slot_byte_offsets() const noexcept { return slot_offsets_; }

        void commit(std::uint64_t ready_fence) noexcept;
        void rollback() noexcept;

    private:
        friend class DeviceSlotPool;
        DeviceSlotPool * owner_ = nullptr;
        std::size_t layer_ = 0;
        std::size_t expert_ = 0;
        std::size_t class_id_ = 0;
        std::size_t phys_slot_ = SIZE_MAX;
        std::array<DeviceChunk, 3> role_chunks_{};
        std::array<std::size_t, 3> slot_offsets_{};
        bool active_ = false;
        bool committed_ = false;
    };

    DeviceSlotPool(DeviceSlotPoolPlan plan, std::shared_ptr<DeviceSlotBackend> backend);
    ~DeviceSlotPool();

    DeviceSlotPool(const DeviceSlotPool &) = delete;
    DeviceSlotPool & operator=(const DeviceSlotPool &) = delete;

    bool supports_layer(std::size_t layer) const;
    const DeviceSlotPoolPlan & plan() const noexcept { return plan_; }
    const std::shared_ptr<DeviceSlotBackend> & backend() const noexcept { return backend_; }

    bool contains(std::size_t layer, std::size_t expert) const;

    // Acquires a cold/probation VRAM slot for P2 asynchronous H2D prefetch.
    PrefetchLease acquire_prefetch_slot(std::size_t layer, std::size_t expert);

    // Acquires & pins VRAM slots for a decode layer's active experts.
    // Waits for overlapping in-flight P2/P0 reads, enqueues non-blocking device-side
    // stream waits on any hit slot's ready_fence, and reserves slots for misses.
    DecodeLease acquire_decode_group(std::size_t layer, const std::int32_t * expert_ids,
                                     std::size_t count);

    // Two-tier / three-tier staging helper:
    // Reads expert from optional `host_hs_pool` (fast path) or `source` (NVMe fallback +
    // optional Host HS retain) into `ring`, launches async H2D copies into `dst_chunks`
    // at `dst_offsets`, records a transfer_h2d fence, releases the ring slot with that
    // fence, and returns the monotonic ready_fence.
    std::uint64_t stage_expert_async(const ExpertSource & source,
                                     PinnedRing & ring,
                                     SlotPool * host_hs_pool,
                                     std::size_t layer,
                                     std::size_t expert,
                                     const std::array<DeviceChunk, 3> & dst_chunks,
                                     const std::array<std::size_t, 3> & dst_offsets,
                                     bool * out_host_hs_hit = nullptr);

    DeviceSlotPoolStats stats() const;

private:
    static constexpr std::size_t missing = SIZE_MAX;
    static constexpr std::size_t ghost_capacity = 128;
    static constexpr std::uint64_t kProbationGraceEpochs = 4;

    struct SlotEntry {
        std::size_t layer = missing;
        std::size_t expert = 0;
        std::uint64_t last_use = 0;
        SlotState state = SlotState::free;
        bool probation = false;
        std::uint32_t pin_count = 0;
        std::uint64_t ready_fence = 0;
        std::uint64_t probation_epoch = 0;
    };

    struct GhostEntry {
        std::size_t layer = missing;
        std::size_t expert = 0;
    };

    struct ClassState {
        std::array<DeviceChunk, 3> chunks{};
        std::vector<SlotEntry> entries;
        std::array<GhostEntry, ghost_capacity> ghost{};
        std::size_t ghost_head = 0;
        std::size_t probation_count = 0;
    };

    struct LayerState {
        std::vector<std::size_t> slots;
        std::vector<std::size_t> prefetch_reading;
        std::vector<std::size_t> demand_reading;
    };

    std::array<std::size_t, 3> slot_offsets_for(std::size_t class_id, std::size_t slot) const noexcept;
    std::size_t select_victim_locked(std::size_t class_id) const;
    std::size_t select_prefetch_victim_locked(std::size_t class_id, bool probation_only) const;
    void record_ghost(ClassState & cls, std::size_t layer, std::size_t expert) noexcept;
    void commit_decode_lease(DecodeLease & lease, std::uint64_t ready_fence) noexcept;
    void rollback_decode_lease(DecodeLease & lease) noexcept;
    void commit_prefetch_lease(PrefetchLease & lease, std::uint64_t ready_fence) noexcept;
    void rollback_prefetch_lease(PrefetchLease & lease) noexcept;

    DeviceSlotPoolPlan plan_;
    std::shared_ptr<DeviceSlotBackend> backend_;
    mutable std::mutex mutex_;
    std::condition_variable ready_cv_;
    std::vector<ClassState> classes_;
    std::vector<LayerState> layers_;
    std::uint64_t clock_ = 0;
    std::uint64_t decode_group_epoch_ = 0;
    DeviceSlotPoolStats stats_{};
};

// Frequency-protected 2Q slot bank state and anti-thrashing policy controls.
struct Freq2qPolicyParams {
    std::uint16_t promo_hysteresis = 2;
    std::uint64_t evict_cooldown_steps = 4;
    std::uint64_t promo_grace_steps = 2;
    std::size_t max_promo_per_layer = 1;
    bool promo_hysteresis_explicit = false;
    bool evict_cooldown_explicit = false;
    bool promo_grace_explicit = false;
    bool max_promo_per_layer_explicit = false;
    bool prefill_protect_decode_hot = false;
    bool l1l2_antipingpong = true;
};

struct Freq2qPromoteCounters {
    std::uint64_t vram_promotions = 0;
    std::uint64_t promo_blocked_cooldown = 0;
    std::uint64_t promo_blocked_hysteresis = 0;
    std::uint64_t grace_overrides = 0;
};

struct Freq2qSlotEntry {
    std::size_t layer = SIZE_MAX;
    std::size_t expert = 0;
    std::uint64_t last_use = 0;
    std::uint64_t grace_until_step = 0;
    std::uint16_t reside_hits = 0;
    bool occupied = false;
    bool protected_hot = false;
};

struct Freq2qBankState {
    std::vector<Freq2qSlotEntry> entries;
    std::size_t slots = 0;
    std::size_t occupied_count = 0;
    std::size_t protected_cap = 0;
    std::size_t protected_count = 0;
    std::size_t weakest_prot_slot = SIZE_MAX;
    std::uint16_t weakest_prot_freq = 0;
    std::uint64_t weakest_prot_step = 0;
    bool weakest_prot_valid = false;
    mutable std::size_t free_scan_cursor = 0;
    std::vector<std::uint32_t> prob_slots;
    std::vector<std::int32_t> slot_prob_pos;

    void invalidate_weakest_prot() noexcept {
        weakest_prot_valid = false;
        weakest_prot_slot = SIZE_MAX;
        weakest_prot_freq = 0;
        weakest_prot_step = 0;
    }
    void add_prob_slot(std::size_t s) {
        if (s < slot_prob_pos.size() && slot_prob_pos[s] < 0) {
            slot_prob_pos[s] = static_cast<std::int32_t>(prob_slots.size());
            prob_slots.push_back(static_cast<std::uint32_t>(s));
        }
    }
    void remove_prob_slot(std::size_t s) noexcept {
        if (s < slot_prob_pos.size()) {
            const std::int32_t pos = slot_prob_pos[s];
            if (pos >= 0) {
                const std::size_t idx = static_cast<std::size_t>(pos);
                const std::uint32_t back = prob_slots.back();
                prob_slots[idx] = back;
                slot_prob_pos[back] = pos;
                prob_slots.pop_back();
                slot_prob_pos[s] = -1;
            }
        }
    }
};

// Compute effective raw frequency margin for freq_2q Protected replacement
// (expert_freq_ accumulates 4 units per token hit).
std::uint32_t freq2q_hysteresis_raw_margin(std::uint16_t promo_hysteresis,
                                           bool explicit_enabled) noexcept;

// Resolve effective prefill_protect_decode_hot state from physical regime facts.
// Automatically enables protection on disk-paged regimes (Q3 / Q4a / Q4b) with
// active paged layers under the freq_2q policy unless explicitly overridden.
bool resolve_auto_prefill_protect_decode_hot(MemoryRegime regime,
                                             std::size_t paged_layers,
                                             bool policy_is_freq_2q,
                                             bool has_explicit_override,
                                             bool explicit_value) noexcept;

// Evaluate and apply freq_2q Probation -> Protected promotion with optional anti-thrashing guards.
bool freq2q_promote_to_protected(Freq2qBankState & cls,
                                 std::size_t slot,
                                 std::size_t il,
                                 std::size_t expert,
                                 const std::vector<std::vector<std::uint16_t>> & expert_freq,
                                 std::vector<std::vector<std::uint64_t>> * cooldown_until_step,
                                 std::uint64_t decode_steps,
                                 const Freq2qPolicyParams & params,
                                 bool is_decode_step,
                                 std::size_t & prot_promos_this_layer,
                                 Freq2qPromoteCounters & counters);

// Select eviction victim from a freq_2q bank respecting Probation/Protected tiers,
// anti-pingpong cold recycling, active-batch pins, and grace windows.
std::size_t freq2q_select_victim(Freq2qBankState & cls,
                                 std::size_t il,
                                 const std::vector<std::uint32_t> & seen_gen,
                                 std::uint32_t current_gen,
                                 const std::vector<std::vector<std::uint16_t>> & expert_freq,
                                 std::uint64_t decode_steps,
                                 bool l1l2_antipingpong_enabled,
                                 bool allow_grace_override,
                                 bool * out_overrode_grace = nullptr,
                                 bool * out_cold_recycled = nullptr);

} // namespace ppr
