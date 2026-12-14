#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ppr {

enum class ElasticKvBorrowMode : std::uint8_t {
    off  = 0,
    auto_select = 1,
    on   = 2,
};

inline const char * elastic_kv_borrow_mode_name(ElasticKvBorrowMode m) noexcept {
    switch (m) {
        case ElasticKvBorrowMode::off:         return "off";
        case ElasticKvBorrowMode::auto_select: return "auto";
        case ElasticKvBorrowMode::on:          return "on";
    }
    return "off";
}

// User-facing percentage configuration; converted ONCE at startup into exact per-tensor
// integer physical-row boundary tables (no floating-point slicing on the hot path).
struct ElasticKvTailConfig {
    ElasticKvBorrowMode mode = ElasticKvBorrowMode::off; // Phase 1 opt-in (default off)
    std::uint32_t floor_pct = 20;            // Minimum KV floor % (clamped to [min_floor_rows, max_floor_rows])
    std::uint32_t step_pct = 5;              // Granularity % for slice boundaries (rounded up to integer rows)
    std::uint32_t headroom_pct = 5;          // Proactive expansion margin % before next decode
    std::uint32_t reclaim_hyst_pct = 15;     // Idle tail % drop required before shrinking KV -> Expert
    std::uint32_t reclaim_hold_ms = 30000;   // Hysteresis hold duration (ms) before shrinking KV -> Expert
    std::uint32_t min_ctx_rows = 16384;      // Explicit mode=on: bypass when n_ctx <= min_ctx_rows
    std::uint32_t min_floor_rows = 8192;     // Floor lower clamp (rows)
    std::uint32_t max_floor_rows = 32768;    // Floor upper clamp (rows)
    std::uint32_t cell_align = 256;          // Minimum row alignment (>= FA n_pad, >= 256 cells)
    // Controlled mode=auto admission gates (stricter than explicit mode=on; fail-closed silent bypass):
    std::uint32_t auto_min_ctx_rows = 32768; // Require -c >= 32768 under mode=auto
    std::uint32_t auto_min_net_slots = 32;   // Require >= 32 net expert slots under mode=auto
    std::uint64_t auto_min_borrow_bytes = 256ULL * 1024ULL * 1024ULL; // Require >= 256 MiB borrowable tail
    std::uint32_t auto_min_l2_vs_l1_pct = 10;// Require L2 net_slots >= 10% of base L1 slots (avoids D2D tax on tiny L2)
};

// Descriptor of a single borrowable contiguous KV storage tensor (e.g. layer.k or layer.v).
// Note: opaque pointers keep this header 100% independent of ggml internals for unit testing.
struct ElasticKvTensorDesc {
    std::uint32_t kv_layer_idx = 0;      // Model layer index
    bool          is_v = false;          // false = K tensor, true = V tensor
    int           device_index = 0;      // Owner GPU device index
    void *        tensor_handle = nullptr; // ggml_tensor* (opaque in unit tests)
    void *        buffer_handle = nullptr; // ggml_backend_buffer_t (opaque in unit tests)
    std::uint64_t row_stride_bytes = 0;  // Bytes per KV cell row (nb[1])
    std::uint32_t n_ctx = 0;             // Total physical rows allocated in this tensor
    std::uint64_t buffer_alignment = 256;// Backend buffer offset alignment (bytes)
};

// Geometry of one complete expert slot (all active roles + optional scales) on the same GPU.
struct ElasticExpertSlotGeom {
    std::size_t   class_id = 0;
    int           device_index = 0;
    std::array<std::size_t, 3> role_bytes{0, 0, 0};
    std::array<std::array<std::size_t, 2>, 3> scale_bytes{{{0, 0}, {0, 0}, {0, 0}}};
    std::size_t   role_align = 256;      // Alignment for sub-slice role offsets inside a slot
    std::size_t   total_slot_bytes = 0;  // Aligned total bytes for 1 complete expert (0 => compute automatically)
};

enum class ElasticSliceState : std::uint8_t {
    borrowed        = 0, // Owned by HeteroExperts L2 VRAM Cache (admitting / readable via D2D)
    yield_pending   = 1, // Marked to return to KV; no new admissions or writes allowed
    kv_owned        = 2, // Owned by llama_kv_cache (writable by KV, off-limits to experts)
    reclaim_pending = 3, // KV prefix tightened; awaiting queue sync before reopening to experts
};

// One immutable integer physical-row slice inside a KV tensor's tail [floor_row, n_ctx).
struct ElasticTensorSlice {
    std::uint32_t     slice_id = 0;         // Global slice ID [0 .. slices.size()-1]
    std::uint32_t     tensor_idx = 0;       // Index into ElasticKvTailManager::tensors()
    std::uint32_t     kv_layer_idx = 0;
    bool              is_v = false;
    int               device_index = 0;
    std::uint32_t     row_begin = 0;        // Inclusive integer physical KV row (rounded UP)
    std::uint32_t     row_end = 0;          // Exclusive integer physical KV row (<= n_ctx)
    std::uint64_t     byte_begin = 0;       // Exact byte offset in KV tensor (aligned to buffer_alignment)
    std::uint64_t     byte_end = 0;         // Exact exclusive byte offset in KV tensor
    std::uint32_t     net_expert_slots = 0; // floor((byte_end - byte_begin) / slot_stride_bytes)
    std::size_t       slot_stride_bytes = 0;// Aligned byte stride per expert slot inside this slice
    std::uint64_t     generation = 1;       // Incremented on every ownership transition to reject stale ops
    ElasticSliceState state = ElasticSliceState::borrowed;
};

struct ElasticTensorPlan {
    ElasticKvTensorDesc desc;
    std::uint32_t align_rows = 256;
    std::uint32_t floor_row = 0;
    std::uint32_t slice_begin_idx = 0; // First index in manager's flat slice table
    std::uint32_t slice_count = 0;     // Number of slices for this tensor
    std::uint32_t total_net_slots = 0;
};

struct ElasticKvTailStats {
    bool          active = false;
    std::string   bypass_reason;
    std::uint32_t n_ctx = 0;
    std::uint32_t floor_row = 0;
    std::uint32_t active_kv_limit = 0;
    std::uint32_t total_tensors = 0;
    std::uint32_t borrowed_tensors = 0;
    std::uint32_t total_slices = 0;
    std::uint32_t borrowed_slices_now = 0;
    std::uint32_t total_net_expert_slots = 0;
    std::uint32_t borrowed_expert_slots_now = 0;
    std::uint64_t total_borrowable_bytes = 0;
    std::uint64_t yield_events = 0;          // Expert -> KV handoff events
    std::uint64_t single_slice_yields = 0;   // Yield events touching <= 1 slice/tensor
    std::uint64_t multi_slice_yields = 0;    // Yield events touching > 1 slice/tensor (e.g. burst prefill)
    std::uint64_t yield_slices_total = 0;
    std::uint64_t reclaim_events = 0;        // KV -> Expert continuous tail shrink events
    std::uint64_t reclaim_slices_total = 0;
    std::uint64_t whole_buffer_reclaims = 0; // clear(true) / full state_read forced reclaims
    std::uint64_t sync_barrier_calls = 0;
    std::uint64_t stale_gen_rejections = 0;
};

// Manages the compiled per-tensor integer physical-row boundary table and deterministic
// batch-boundary ownership handoff between llama_kv_cache and HeteroExperts L2 VRAM Cache.
// Thread safety: all state transitions execute strictly on the context's decode/lifecycle
// thread at batch boundaries; generation queries are safe to validate prior to submission.
class ElasticKvTailManager {
public:
    using SyncQueuesFn      = std::function<void()>;
    using InvalidateSliceFn = std::function<void(std::uint32_t slice_id)>;

    ElasticKvTailManager() = default;

    // Compiles percentage config + KV tensor descriptors + expert slot geometry into
    // immutable per-tensor integer physical-row boundary tables.
    // Returns true if at least one slice with >= 1 net expert slot is active;
    // returns false (fail-closed / clean bypass) with stats().bypass_reason populated otherwise.
    bool init(const ElasticKvTailConfig & cfg,
              const std::vector<ElasticKvTensorDesc> & tensors,
              const ElasticExpertSlotGeom & expert_geom,
              bool v_trans,
              std::uint32_t n_stream,
              bool has_paged_experts,
              bool is_all_resident,
              std::size_t base_l1_slots = 0);

    bool active() const noexcept { return active_; }
    const ElasticKvTailConfig & config() const noexcept { return cfg_; }
    const ElasticKvTailStats & stats() const noexcept { return stats_; }

    // Global monotonic writable KV prefix: strictly <= lowest row_begin of any non-KV_OWNED slice
    // across ALL bound tensors (and always a multiple of cell_align >= FA n_pad).
    std::uint32_t active_kv_limit() const noexcept { return active_kv_limit_; }
    std::uint32_t floor_row() const noexcept { return global_floor_row_; }
    std::uint32_t n_ctx() const noexcept { return global_n_ctx_; }
    std::uint32_t headroom_rows() const noexcept { return headroom_rows_; }

    const std::vector<ElasticTensorPlan> & tensor_plans() const noexcept { return tensor_plans_; }
    const std::vector<ElasticTensorSlice> & slices() const noexcept { return slices_; }

    // Checks whether `slice_id` is currently BORROWED and matches `expected_gen`.
    // Rejects stale/late async operations safely and increments stale_gen_rejections on mismatch.
    bool validate_slice_access(std::uint32_t slice_id, std::uint64_t expected_gen) noexcept;

    // Returns true iff `slice_id` is currently BORROWED (admitting new experts).
    bool is_slice_borrowed(std::uint32_t slice_id) const noexcept;

    // Direction 1 (Expert -> KV) Step 1 — end-of-batch non-blocking pre-marking:
    // Marks any BORROWED slice with row_begin < target_rows as YIELD_PENDING so no new
    // experts are admitted into it while the current batch completes.
    // Returns count of newly marked slices.
    std::uint32_t mark_yield_needed(std::uint32_t target_rows) noexcept;

    // Direction 1 (Expert -> KV) Step 2 + Step 3 — atomic batch-entry commit:
    // Ensures active_kv_limit() >= required_rows (including headroom if requested).
    // Collects all YIELD_PENDING slices plus any BORROWED slice with row_begin < required_rows,
    // bumps generation, invokes sync_all_queues() ONCE, invokes invalidate_slice(id) for each
    // yielded slice, marks them KV_OWNED, and publishes the expanded global active_kv_limit().
    // Returns count of yielded slices (0 if active_kv_limit() was already sufficient and nothing pending).
    std::uint32_t commit_yield_at_batch_entry(std::uint32_t required_rows,
                                              const SyncQueuesFn & sync_all_queues,
                                              const InvalidateSliceFn & invalidate_slice);

    // Direction 2 (KV -> Expert) — hysteresis-gated continuous tail reclaim:
    // Strictly anchors safe_kv_end to max(floor_row, ceil_align(max(used_max_p1, batch_reserved_rows)
    // + headroom_rows, max(cell_align, fa_pad))) so high-row surviving sequences are NEVER touched.
    // Only shrinks after remaining idle by >= reclaim_hyst_pct for >= reclaim_hold_ms.
    // Tightens active_kv_limit() FIRST, invokes sync_all_queues() ONCE, then reopens tail slices to BORROWED.
    // Returns count of reclaimed slices (0 if hysteresis not satisfied or no tail slice eligible).
    std::uint32_t maybe_reclaim_at_batch_entry(std::uint32_t used_max_p1,
                                               std::uint32_t batch_reserved_rows,
                                               std::uint32_t fa_pad,
                                               std::uint64_t now_ms,
                                               const SyncQueuesFn & sync_all_queues);

    // Whole-buffer operation guard (clear(true), full state_read, context teardown):
    // Immediately yields ALL non-KV_OWNED slices, invokes sync_all_queues() ONCE,
    // invokes invalidate_slice(id) for every yielded slice, and sets active_kv_limit = n_ctx.
    // Returns count of yielded slices.
    std::uint32_t reclaim_all_for_whole_buffer_op(const SyncQueuesFn & sync_all_queues,
                                                  const InvalidateSliceFn & invalidate_slice);

    // Optional post-clear rearm: after clear(true) finishes zeroing the buffer (used_max_p1 == 0),
    // re-borrows [floor_row, n_ctx) with fresh bumped generations and resets active_kv_limit = floor_row.
    std::uint32_t rearm_after_clear(const SyncQueuesFn & sync_all_queues);

    // Computes aligned byte offset for (slot_idx, role_idx) inside a slice.
    std::size_t role_offset_in_slot(std::size_t role_idx) const noexcept;
    std::size_t scale_offset_in_slot(std::size_t role_idx, std::size_t scale_kind) const noexcept;
    std::size_t aligned_slot_stride_bytes() const noexcept { return aligned_slot_stride_; }

    // Formats concise human-readable startup boundary table summary for logs.
    std::string format_startup_summary() const;

private:
    void recompute_active_kv_limit() noexcept;
    void refresh_borrowed_counters() noexcept;

    ElasticKvTailConfig cfg_{};
    ElasticExpertSlotGeom expert_geom_{};
    bool active_ = false;
    std::uint32_t global_n_ctx_ = 0;
    std::uint32_t global_floor_row_ = 0;
    std::uint32_t active_kv_limit_ = 0;
    std::uint32_t headroom_rows_ = 0;

    std::size_t aligned_slot_stride_ = 0;
    std::array<std::size_t, 3> role_offsets_{0, 0, 0};
    std::array<std::array<std::size_t, 2>, 3> scale_offsets_{{{0, 0}, {0, 0}, {0, 0}}};

    std::vector<ElasticTensorPlan> tensor_plans_;
    std::vector<ElasticTensorSlice> slices_;
    ElasticKvTailStats stats_{};

    // Hysteresis tracking for KV -> Expert reclaim
    bool          reclaim_timer_running_ = false;
    std::uint64_t reclaim_timer_start_ms_ = 0;
};

} // namespace ppr
