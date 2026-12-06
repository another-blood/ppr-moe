#pragma once

#include "ppr/expert_buffer.hpp"
#include "ppr/expert_residency.hpp"
#include "ppr/expert_source.hpp"

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ppr {

enum class SlotState : std::uint8_t {
    free = 0,
    reading = 1,
    ready = 2,
    pinned = 3,
};

// Memory domain tag unifying UMA (CPU/Android single pool) and heterogeneous Type C
// (Host HS staging/SlotPool + Device VRAM CS SlotPool with async completion fence).
enum class SlotMemoryDomain : std::uint8_t {
    unified_uma = 0,
    host_hs = 1,
    device_vram = 2,
};

const char * slot_memory_domain_name(SlotMemoryDomain domain) noexcept;

// Optional async readiness fence callback (e.g. CUDA Event / Vulkan Timeline Semaphore)
// invoked on non-zero ready_fence_value before compute consumes a prefetched slot.
// On UMA/CPU ready_fence_value == 0 and this callback is never invoked (zero overhead).
using SlotFenceWaitFn = bool (*)(std::uint64_t fence_value, void * user_data);

struct BankClassKey {
    ExpertLayout layout = ExpertLayout::split_3role;
    std::array<ggml_type, 3> role_types{GGML_TYPE_COUNT, GGML_TYPE_COUNT, GGML_TYPE_COUNT};
    std::array<std::size_t, 3> role_bytes{};
    std::array<std::array<std::int64_t, 2>, 3> role_shapes{};
    // Per-expert scale rows (0 = absent or per-tensor scalar; 1 = per-expert; n_out = per-channel-per-expert).
    std::array<std::size_t, 3> weight_scale_rows{};
    std::array<std::size_t, 3> input_scale_rows{};

    bool operator==(const BankClassKey & other) const {
        return layout == other.layout &&
               role_types == other.role_types &&
               role_bytes == other.role_bytes &&
               role_shapes == other.role_shapes &&
               weight_scale_rows == other.weight_scale_rows &&
               input_scale_rows == other.input_scale_rows;
    }
};

struct SlotPoolOptions {
    std::optional<bool> enabled;
    std::optional<std::vector<double>> class_weights;
    std::optional<std::string> stats_out;
};

struct SlotPoolConfig {
    ResidencyConfig residency;
    // Optional positive offline heat-baseline weights (one per discovered BankClass).
    // When empty, budget is split proportionally to each class's raw expert weight bytes
    // (L_c * stride_c), yielding equal average slots per layer across all classes.
    std::vector<double> class_weights;
    SlotMemoryDomain domain = SlotMemoryDomain::unified_uma;
};

// Strict CSV parser for positive finite BankClass weights (rejects empty input,
// whitespace, leading/trailing/empty fields, non-finite or non-positive numbers).
std::vector<double> parse_slot_class_weights(std::string_view raw);

struct SlotPoolClassPlan {
    std::size_t class_id = 0;
    BankClassKey key;
    std::vector<std::size_t> layers;
    std::size_t experts_per_layer = 0;
    std::size_t max_top_k = 0;
    std::size_t stride = 0; // sum of 3 role_bytes
    std::size_t slots = 0;
    std::array<std::size_t, 3> role_offsets{};
    std::size_t bytes = 0;  // aligned allocation size for this class's 3 SoA role arrays
    bool fallback_to_bank = false;
    double effective_weight = 0.0;
};

struct SlotPoolLayerPlan {
    std::size_t layer = 0;
    std::size_t class_id = 0;
    std::size_t experts = 0;
    std::size_t top_k = 0;
    std::size_t target = 0;       // soft quota (shared) or fixed quota (fixed)
    std::size_t first_slot = 0;   // used by fixed policy within its class
    std::array<std::size_t, 3> role_bytes{};
};

struct SlotPoolPlan {
    CsPolicy policy = CsPolicy::single;
    SlotMemoryDomain domain = SlotMemoryDomain::unified_uma;
    std::vector<SlotPoolClassPlan> classes;
    std::vector<SlotPoolLayerPlan> layers;
    std::size_t total_slots = 0;
    std::size_t total_bytes = 0;
    std::size_t active_classes = 0;
    std::size_t fallback_classes = 0;
    std::size_t max_active_class_slots = 0;
};

struct BankClassStats {
    std::size_t class_id = 0;
    std::size_t layers = 0;
    std::size_t slots = 0;
    std::size_t stride = 0;
    std::size_t bytes = 0;
    bool fallback_to_bank = false;
    std::uint64_t requests = 0;
    std::uint64_t hits = 0;
    std::uint64_t evictions = 0;
    std::uint64_t miss_bytes = 0;
    std::uint64_t ghost_hits = 0;
    std::uint64_t prefetch_hits = 0;
    std::uint64_t probation_evictions = 0;
};

// Discovers all distinct BankClasses from ExpertSource metadata in deterministic
// first-appearance layer order and plans static SoA sub-pool budgets.
// Under CsPolicy::shared, applies Strategy A: tiny classes whose proportional
// share falls below max_top_k automatically fall back to compact Bank so major
// classes keep full zero-copy capacity without locking scarce slots.
SlotPoolPlan plan_slot_pool(const ExpertSource & source, const SlotPoolConfig & config);

// Formats a human/machine-readable JSON summary of BankClass discovery & plan.
std::string slot_pool_plan_json(const SlotPoolPlan & plan);

// Unified BankClass SoA SlotPool (Stage B1, Scheme 1-A):
// - Zero-copy Decode: ggml_mul_mat_id indexes directly into per-class SoA role arrays
//   using physical slot IDs with ggml/ 0 diff.
// - Whole-expert atomic residency/pin/eviction (free -> reading -> ready <-> pinned).
// - Per-class Ghost LRU ring (~1 KiB/class) tracks marginal hit potential for offline/
//   cross-turn heat calibration.
// - Prefill compatibility: supports copy() / retain() for compact Prefill Bank handoff.
class SlotPool {
public:
    class DecodeLease {
    public:
        DecodeLease() = default;
        ~DecodeLease() noexcept;
        DecodeLease(DecodeLease && other) noexcept;
        DecodeLease & operator=(DecodeLease &&) = delete;
        DecodeLease(const DecodeLease &) = delete;
        DecodeLease & operator=(const DecodeLease &) = delete;

        std::size_t class_id() const { return class_id_; }
        std::size_t class_slots() const { return class_slots_; }
        std::size_t count() const { return count_; }
        const std::array<const void *, 3> & pool_role_ptrs() const { return pool_role_ptrs_; }
        const std::array<unsigned char *, 3> * dest_ptrs() const { return dest_ptrs_.data(); }
        const std::uint8_t * already_ready() const { return already_ready_.data(); }
        std::size_t physical_slot(std::size_t logical_slot) const { return phys_slots_[logical_slot]; }
        std::int32_t expert_id(std::size_t logical_slot) const { return expert_ids_[logical_slot]; }

        // Marks all reading slots as ready & resident in the lookup table, and unpins
        // all slots held by this decode group. Must be called only after all reads are
        // verified and compute on this lease has finished (or before releasing).
        void commit() noexcept;

    private:
        friend class SlotPool;
        SlotPool * owner_ = nullptr;
        std::size_t layer_ = 0;
        std::size_t class_id_ = 0;
        std::size_t class_slots_ = 0;
        std::size_t count_ = 0;
        std::array<const void *, 3> pool_role_ptrs_{};
        std::vector<std::int32_t> expert_ids_;
        std::vector<std::size_t> phys_slots_;
        std::vector<std::array<unsigned char *, 3>> dest_ptrs_;
        std::vector<std::uint8_t> already_ready_;
        std::vector<std::uint8_t> miss_was_ghost_;
        bool active_ = false;
        bool committed_ = false;
    };

    // RAII lease for B2-lite direct P2 speculative prefetch into an evictable SlotPool slot
    // (marked probation=true upon commit to prevent hot CS pollution).
    // On failure/destruction without commit(), automatically rolls back reading -> free
    // and wakes any waiting P0 decode thread without polluting CS.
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
        const std::array<unsigned char *, 3> & dest_ptrs() const noexcept { return dest_ptrs_; }

        void commit(std::uint64_t ready_fence = 0) noexcept;
        void rollback() noexcept;

    private:
        friend class SlotPool;
        SlotPool * owner_ = nullptr;
        std::size_t layer_ = 0;
        std::size_t expert_ = 0;
        std::size_t class_id_ = 0;
        std::size_t phys_slot_ = SIZE_MAX;
        std::array<unsigned char *, 3> dest_ptrs_{};
        bool active_ = false;
        bool committed_ = false;
        bool mark_probation_ = true;
        bool is_demand_retain_ = false;
        bool is_warmer_ = false;
    };

    // Backing contiguous host memory span for one active BankClass (used for bounded
    // pinned-memory registration / direct GPU H2D DMA).
    struct StorageSpan {
        std::size_t class_id = 0;
        void * data = nullptr;
        std::size_t bytes = 0;
    };

    // RAII pin lease protecting a ready Host HS slot from eviction while an async
    // GPU H2D DMA reads directly from its pinned host pointers.
    class ReadPinLease {
    public:
        ReadPinLease() = default;
        ~ReadPinLease() noexcept;
        ReadPinLease(ReadPinLease && other) noexcept;
        ReadPinLease & operator=(ReadPinLease && other) noexcept;
        ReadPinLease(const ReadPinLease &) = delete;
        ReadPinLease & operator=(const ReadPinLease &) = delete;

        bool valid() const noexcept { return active_ && owner_ != nullptr; }
        std::size_t class_id() const noexcept { return class_id_; }
        std::size_t physical_slot() const noexcept { return phys_slot_; }
        void release() noexcept;

    private:
        friend class SlotPool;
        SlotPool * owner_ = nullptr;
        std::size_t class_id_ = 0;
        std::size_t phys_slot_ = SIZE_MAX;
        bool active_ = false;
    };

    using ReadPinFilterFn = bool (*)(const std::array<const unsigned char *, 3> & ptrs,
                                     void * user_data) noexcept;

    SlotPool(SlotPoolPlan plan, const std::shared_ptr<AllocationLedger> & ledger,
             bool pretouch = false);

    bool supports_layer(std::size_t layer) const;
    // Per-layer fair-share slot capacity: fixed target for CsPolicy::fixed, or
    // max(target, class_slots / class_layers) for CsPolicy::shared.
    std::size_t layer_fair_share(std::size_t layer) const noexcept {
        if (layer >= plan_.layers.size()) return 0;
        const auto & lp = plan_.layers[layer];
        if (plan_.policy == CsPolicy::fixed || lp.class_id >= plan_.classes.size()) {
            return lp.target;
        }
        const auto & cp = plan_.classes[lp.class_id];
        if (cp.layers.empty()) return lp.target;
        return std::max<std::size_t>(lp.target, cp.slots / cp.layers.size());
    }
    std::size_t max_active_class_slots() const { return plan_.max_active_class_slots; }
    const SlotPoolPlan & plan() const { return plan_; }
    SlotMemoryDomain domain() const noexcept { return plan_.domain; }
    bool pretouched() const { return pretouched_; }
    void set_fence_wait_callback(SlotFenceWaitFn fn, void * user_data) noexcept;

    // Enables 2Q Cold/Warm protection on demand misses (used for Host HS under Cold-CPU):
    // 1-hit NVMe loads enter Cold (Probation, ~20% cap); repeat/ghost hits promote to Warm
    // (Protected, ~80%) so Warm CPU experts are shielded from 1-hit cold scans.
    void set_demand_cold_warm_tiering(bool enabled) noexcept;

    // Exclusive-leaning tier hints from an upper VRAM CS tier:
    // - hint_demote_to_cold: marks an unpinned ready HS resident as immediately stale Cold
    //   when promoted to VRAM CS, so HS reclaims redundant VRAM copies before Warm CPU experts.
    // - hint_promote_to_warm: promotes/touches an HS resident as Warm when evicted from VRAM CS.
    bool hint_demote_to_cold(std::size_t layer, std::size_t expert) noexcept;
    bool hint_promote_to_warm(std::size_t layer, std::size_t expert) noexcept;

    // Prefill / HS / lookup compatibility with ExpertResidency (thread-safe).
    bool contains(std::size_t layer, std::size_t expert) const;
    bool contains_or_inflight(std::size_t layer, std::size_t expert) const;
    std::size_t cold_budget_slots(std::size_t layer) const noexcept;
    bool copy(std::size_t layer, std::size_t expert, Role role, void * destination, std::size_t bytes);
    void retain(std::size_t layer, std::size_t expert, const std::array<const void *, 3> & blocks);

    // B2-lite thread-safe speculative prefetch slot acquisition into cold/probation slot.
    // Returns invalid lease if layer unsupported, expert already resident/in-flight,
    // or class has no evictable slot within the Probation budget.
    PrefetchLease acquire_prefetch_slot(std::size_t layer, std::size_t expert);

    // Thread-safe demand retain slot acquisition (marks slot ready without probation on commit).
    // Allows callers (e.g. HeteroExperts) to dual-write directly from L2/L3-hot I/O buffers into
    // Host HS without reading back from GPU-mapped pinned staging memory.
    // Demand retain slot acquisition (for Host HS double-write from staging/NVMe).
    // When `prefer_warm` is true (e.g. repeat-hit prefill experts), admits directly to Warm
    // rather than Cold probation so hot prefill experts survive decode cold scans.
    PrefetchLease acquire_retain_slot(std::size_t layer, std::size_t expert,
                                      bool prefer_warm = false);

    // P2 background sequential Host HS warmer slot acquisition:
    // ONLY acquires currently `SlotState::free` slots (strictly 0 evictions ever).
    // Registers in `prefetch_reading` so concurrent P0 demand smoothly waits and adopts
    // the in-flight sequential read with zero duplicate disk I/O.
    PrefetchLease acquire_free_warm_slot(std::size_t layer, std::size_t expert);
    bool has_free_slot_for_layer(std::size_t layer) const noexcept;
    std::vector<StorageSpan> storage_spans() const;

    // Pins a ready slot (ready_fence == 0) for zero-copy async direct H2D DMA from pinned
    // Host HS memory. If `filter` is provided and returns false (e.g., pointers lie outside
    // the bounded pinned region), returns an invalid lease without pinning or modifying stats
    // so the caller can fall back cleanly to copy().
    ReadPinLease try_pin_ready_read(std::size_t layer, std::size_t expert,
                                    std::array<const unsigned char *, 3> & out_ptrs,
                                    ReadPinFilterFn filter = nullptr,
                                    void * filter_data = nullptr);

    // Zero-copy Decode slot reservation & pinning for one layer's active experts.
    // Waits on any overlapping in-flight P2 prefetch read for this layer's experts first,
    // then Pass 1 pins all CS/probation hits (promoting probation -> demand-proven ready),
    // and Pass 2 allocates/evicts cold slots for remaining misses.
    DecodeLease acquire_decode_group(std::size_t layer, const std::int32_t * expert_ids, std::size_t count);

    ResidencyStats stats() const;
    std::uint64_t zerocopy_hits() const;
    std::uint64_t zerocopy_bytes() const;
    std::uint64_t prefetch_direct_admitted() const;
    std::uint64_t prefetch_direct_ready() const;
    std::uint64_t prefetch_zerocopy_hits() const;
    std::uint64_t prefetch_zerocopy_bytes() const;
    std::uint64_t prefetch_inflight_waits() const;
    std::uint64_t prefetch_timely_hits() const;
    std::uint64_t prefetch_late_adopted() const;
    std::vector<BankClassStats> class_stats() const;
    std::string stats_json() const;

private:
    static constexpr std::size_t missing = SIZE_MAX;
    static constexpr std::size_t ghost_capacity = 128;

    struct SlotEntry {
        std::size_t layer = missing;
        std::size_t expert = 0;
        std::uint64_t last_use = 0;
        SlotState state = SlotState::free;
        bool probation = false;
        std::uint32_t pin_count = 0;
        std::uint64_t ready_fence = 0;
        std::uint64_t probation_epoch = 0;
        bool from_prefetch = false;
        bool warmed_unconsumed = false;
    };

    struct GhostEntry {
        std::size_t layer = missing;
        std::size_t expert = 0;
    };

    struct ClassState {
        AllocationLedger::Allocation memory;
        std::vector<SlotEntry> entries;
        std::array<GhostEntry, ghost_capacity> ghost{};
        std::size_t ghost_head = 0;
        std::size_t probation_count = 0;
        std::size_t free_hint = 0;
        BankClassStats stats;
    };

    struct LayerState {
        std::vector<std::size_t> slots;            // ready/pinned expert_id -> physical slot
        std::vector<std::size_t> prefetch_reading; // in-flight P2 expert_id -> physical slot
        std::vector<std::size_t> demand_reading;   // in-flight P0 expert_id -> physical slot
        std::size_t occupied = 0;
    };

    unsigned char * role_ptr(std::size_t class_id, std::size_t slot, Role role) const;
    bool contains_locked(std::size_t layer, std::size_t expert) const;
    std::size_t select_victim_locked(std::size_t class_id, std::size_t layer) const;
    std::size_t select_prefetch_victim_locked(std::size_t class_id, std::size_t layer,
                                              bool probation_only) const;
    void record_ghost(ClassState & cls, std::size_t layer, std::size_t expert) noexcept;
    bool consume_ghost_hit(ClassState & cls, std::size_t layer, std::size_t expert) noexcept;
    void commit_decode_lease(DecodeLease & lease) noexcept;
    void rollback_decode_lease(DecodeLease & lease) noexcept;
    void commit_prefetch_lease(PrefetchLease & lease, std::uint64_t ready_fence) noexcept;
    void rollback_prefetch_lease(PrefetchLease & lease) noexcept;
    void release_read_pin(ReadPinLease & lease) noexcept;

    SlotPoolPlan plan_;
    mutable std::mutex mutex_;
    std::condition_variable ready_cv_;
    std::vector<ClassState> classes_;
    std::vector<LayerState> layers_;
    ResidencyStats stats_;
    std::uint64_t clock_ = 0;
    std::uint64_t decode_group_epoch_ = 0;
    std::uint64_t zerocopy_hits_ = 0;
    std::uint64_t zerocopy_bytes_ = 0;
    std::uint64_t prefetch_direct_admitted_ = 0;
    std::uint64_t prefetch_direct_ready_ = 0;
    std::uint64_t prefetch_zerocopy_hits_ = 0;
    std::uint64_t prefetch_zerocopy_bytes_ = 0;
    std::uint64_t prefetch_probation_evictions_ = 0;
    std::uint64_t prefetch_inflight_waits_ = 0;
    std::uint64_t prefetch_timely_hits_ = 0;
    std::uint64_t prefetch_late_adopted_ = 0;
    SlotFenceWaitFn fence_wait_fn_ = nullptr;
    void * fence_wait_data_ = nullptr;
    bool pretouched_ = false;
    bool demand_cold_warm_tiering_ = false;
};

} // namespace ppr
