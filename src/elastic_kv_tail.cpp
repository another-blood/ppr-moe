#include "ppr/elastic_kv_tail.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <sstream>

namespace ppr {
namespace {

std::uint64_t align_up_u64(std::uint64_t v, std::uint64_t a) noexcept {
    if (a <= 1ULL) return v;
    const std::uint64_t rem = v % a;
    return rem == 0ULL ? v : (v + (a - rem));
}

std::uint32_t align_up_u32(std::uint32_t v, std::uint32_t a) noexcept {
    if (a <= 1U) return v;
    const std::uint32_t rem = v % a;
    return rem == 0U ? v : (v + (a - rem));
}

std::uint64_t gcd_u64(std::uint64_t a, std::uint64_t b) noexcept {
    while (b != 0ULL) {
        const std::uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a == 0ULL ? 1ULL : a;
}

std::uint64_t lcm_u64(std::uint64_t a, std::uint64_t b) noexcept {
    if (a == 0ULL || b == 0ULL) return 1ULL;
    return (a / gcd_u64(a, b)) * b;
}

// Compute minimum row multiple `align_rows` such that:
//   1) align_rows is a multiple of cell_align (>= 256, covers FA n_pad), AND
//   2) align_rows * row_stride_bytes is a multiple of buffer_alignment.
std::uint32_t compute_tensor_align_rows(std::uint32_t cell_align,
                                        std::uint64_t row_stride_bytes,
                                        std::uint64_t buffer_alignment) noexcept {
    const std::uint64_t ca = std::max<std::uint64_t>(256ULL, cell_align);
    if (row_stride_bytes == 0ULL || buffer_alignment <= 1ULL) {
        return static_cast<std::uint32_t>(ca);
    }
    const std::uint64_t g = gcd_u64(row_stride_bytes, buffer_alignment);
    const std::uint64_t rows_for_buf_align = buffer_alignment / g;
    const std::uint64_t combined = lcm_u64(ca, rows_for_buf_align);
    if (combined > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
        return static_cast<std::uint32_t>(ca);
    }
    return static_cast<std::uint32_t>(combined);
}

} // namespace

bool ElasticKvTailManager::init(const ElasticKvTailConfig & cfg,
                                const std::vector<ElasticKvTensorDesc> & tensors,
                                const ElasticExpertSlotGeom & expert_geom,
                                bool v_trans,
                                std::uint32_t n_stream,
                                bool has_paged_experts,
                                bool is_all_resident,
                                std::size_t base_l1_slots) {
    cfg_ = cfg;
    expert_geom_ = expert_geom;
    active_ = false;
    global_n_ctx_ = 0;
    global_floor_row_ = 0;
    active_kv_limit_ = 0;
    headroom_rows_ = 0;
    aligned_slot_stride_ = 0;
    role_offsets_ = {0, 0, 0};
    scale_offsets_ = {{{0, 0}, {0, 0}, {0, 0}}};
    tensor_plans_.clear();
    slices_.clear();
    stats_ = ElasticKvTailStats{};
    reclaim_timer_running_ = false;
    reclaim_timer_start_ms_ = 0;

    auto fail_bypass = [&](const char * reason) -> bool {
        stats_.active = false;
        stats_.bypass_reason = reason;
        return false;
    };

    if (cfg_.mode == ElasticKvBorrowMode::off) {
        return fail_bypass("mode_off");
    }
    if (!has_paged_experts || is_all_resident) {
        return fail_bypass(is_all_resident ? "all_resident" : "no_paged_experts");
    }
    if (n_stream != 1U) {
        return fail_bypass("multi_stream_non_unified_kv");
    }
    if (v_trans) {
        // Phase 1 fail-closed: transposed V (-fa off) is not row-contiguous along token tail.
        return fail_bypass("v_trans_enabled_require_fa_on");
    }
    if (tensors.empty()) {
        return fail_bypass("no_kv_tensors");
    }

    // Clamp percentage parameters defensively
    cfg_.floor_pct        = std::clamp<std::uint32_t>(cfg_.floor_pct, 5U, 95U);
    cfg_.step_pct         = std::clamp<std::uint32_t>(cfg_.step_pct, 1U, 50U);
    cfg_.headroom_pct     = std::clamp<std::uint32_t>(cfg_.headroom_pct, 0U, 50U);
    cfg_.reclaim_hyst_pct = std::clamp<std::uint32_t>(cfg_.reclaim_hyst_pct, 1U, 80U);
    cfg_.cell_align       = std::max<std::uint32_t>(256U, cfg_.cell_align);

    // Validate uniform n_ctx across all KV tensors on this device and min_ctx_rows / auto gates
    std::uint32_t common_n_ctx = 0;
    for (const auto & td : tensors) {
        if (td.device_index != expert_geom_.device_index) {
            continue;
        }
        if (td.n_ctx == 0 || td.row_stride_bytes == 0) {
            continue;
        }
        if (common_n_ctx == 0) {
            common_n_ctx = td.n_ctx;
        } else if (td.n_ctx != common_n_ctx) {
            return fail_bypass("non_uniform_kv_n_ctx");
        }
    }
    if (common_n_ctx == 0) {
        return fail_bypass("invalid_kv_tensor_geometry");
    }
    global_n_ctx_ = common_n_ctx;
    stats_.n_ctx = global_n_ctx_;
    stats_.total_tensors = static_cast<std::uint32_t>(tensors.size());

    if (cfg_.mode == ElasticKvBorrowMode::auto_select && global_n_ctx_ < cfg_.auto_min_ctx_rows) {
        active_kv_limit_ = global_n_ctx_;
        stats_.active_kv_limit = global_n_ctx_;
        return fail_bypass("auto_ctx_below_threshold");
    }
    if (global_n_ctx_ <= cfg_.min_ctx_rows) {
        active_kv_limit_ = global_n_ctx_;
        stats_.active_kv_limit = global_n_ctx_;
        return fail_bypass("ctx_below_min_threshold");
    }

    // Compute exact aligned layout for 1 complete expert slot (roles + optional scales)
    const std::size_t r_align = std::max<std::size_t>(64U, expert_geom_.role_align);
    std::size_t off = 0;
    for (std::size_t r = 0; r < 3; ++r) {
        role_offsets_[r] = off;
        if (expert_geom_.role_bytes[r] > 0) {
            off = static_cast<std::size_t>(align_up_u64(off + expert_geom_.role_bytes[r], r_align));
        }
    }
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t k = 0; k < 2; ++k) {
            scale_offsets_[r][k] = off;
            if (expert_geom_.scale_bytes[r][k] > 0) {
                off = static_cast<std::size_t>(align_up_u64(off + expert_geom_.scale_bytes[r][k], r_align));
            }
        }
    }
    aligned_slot_stride_ = std::max<std::size_t>(off, expert_geom_.total_slot_bytes);
    if (aligned_slot_stride_ == 0) {
        return fail_bypass("zero_expert_slot_bytes");
    }
    // Ensure slot stride respects buffer alignment so every slot start is cleanly aligned.
    aligned_slot_stride_ = static_cast<std::size_t>(align_up_u64(aligned_slot_stride_, r_align));

    // Convert percentage floor & headroom into integer rows (rounded UP for KV safety!)
    const std::uint64_t raw_floor_u64 =
        (static_cast<std::uint64_t>(global_n_ctx_) * cfg_.floor_pct + 99ULL) / 100ULL;
    const std::uint32_t clamped_floor = std::clamp<std::uint32_t>(
        static_cast<std::uint32_t>(std::min<std::uint64_t>(raw_floor_u64, global_n_ctx_)),
        std::min(cfg_.min_floor_rows, global_n_ctx_),
        std::min(cfg_.max_floor_rows, global_n_ctx_));

    const std::uint64_t raw_headroom_u64 =
        (static_cast<std::uint64_t>(global_n_ctx_) * cfg_.headroom_pct + 99ULL) / 100ULL;
    headroom_rows_ = (cfg_.headroom_pct == 0U)
        ? 0U
        : align_up_u32(static_cast<std::uint32_t>(std::min<std::uint64_t>(raw_headroom_u64, global_n_ctx_)),
                       cfg_.cell_align);

    const std::uint64_t raw_step_u64 =
        (static_cast<std::uint64_t>(global_n_ctx_) * cfg_.step_pct + 99ULL) / 100ULL;

    // Compile per-tensor integer physical-row boundary tables
    std::uint32_t min_floor_across_borrowed = global_n_ctx_;
    for (std::size_t ti = 0; ti < tensors.size(); ++ti) {
        const auto & td = tensors[ti];
        if (td.device_index != expert_geom_.device_index) {
            continue;
        }
        if (td.n_ctx == 0 || td.row_stride_bytes == 0) {
            continue;
        }
        const std::uint32_t align_rows = compute_tensor_align_rows(
            cfg_.cell_align, td.row_stride_bytes, std::max<std::uint64_t>(td.buffer_alignment, r_align));

        // Round KV floor UP to align_rows so KV always gets at least the requested floor + alignment
        const std::uint32_t t_floor = std::min<std::uint32_t>(
            td.n_ctx, align_up_u32(clamped_floor, align_rows));
        if (t_floor >= td.n_ctx) {
            continue;
        }
        // Check if entire tail [t_floor, td.n_ctx) can hold at least 1 complete expert slot
        const std::uint64_t tail_bytes =
            static_cast<std::uint64_t>(td.n_ctx - t_floor) * td.row_stride_bytes;
        if (tail_bytes < aligned_slot_stride_) {
            continue;
        }

        const std::uint32_t step_rows = std::max<std::uint32_t>(
            align_rows,
            align_up_u32(static_cast<std::uint32_t>(std::min<std::uint64_t>(raw_step_u64, td.n_ctx)),
                         align_rows));

        ElasticTensorPlan plan{};
        plan.desc = td;
        plan.align_rows = align_rows;
        plan.floor_row = t_floor;
        plan.slice_begin_idx = static_cast<std::uint32_t>(slices_.size());

        const std::uint32_t plan_idx = static_cast<std::uint32_t>(tensor_plans_.size());

        std::uint32_t cur = t_floor;
        while (cur < td.n_ctx) {
            std::uint32_t nxt = (td.n_ctx - cur > step_rows) ? (cur + step_rows) : td.n_ctx;
            // If slice cannot fit >= 1 complete expert, merge upward with adjacent slices
            while (nxt < td.n_ctx &&
                   static_cast<std::uint64_t>(nxt - cur) * td.row_stride_bytes < aligned_slot_stride_) {
                nxt = (td.n_ctx - nxt > step_rows) ? (nxt + step_rows) : td.n_ctx;
            }
            const std::uint64_t b_begin = static_cast<std::uint64_t>(cur) * td.row_stride_bytes;
            const std::uint64_t b_end   = static_cast<std::uint64_t>(nxt) * td.row_stride_bytes;
            const std::uint32_t net_slots = static_cast<std::uint32_t>((b_end - b_begin) / aligned_slot_stride_);

            if (net_slots == 0U) {
                // Trailing remainder too small for 1 expert: merge into previous slice of this tensor
                if (plan.slice_count > 0U) {
                    auto & prev = slices_.back();
                    prev.row_end = nxt;
                    prev.byte_end = b_end;
                    const std::uint32_t prev_old = prev.net_expert_slots;
                    prev.net_expert_slots =
                        static_cast<std::uint32_t>((prev.byte_end - prev.byte_begin) / aligned_slot_stride_);
                    plan.total_net_slots += (prev.net_expert_slots - prev_old);
                }
            } else {
                ElasticTensorSlice sl{};
                sl.slice_id = static_cast<std::uint32_t>(slices_.size());
                sl.tensor_idx = plan_idx;
                sl.kv_layer_idx = td.kv_layer_idx;
                sl.is_v = td.is_v;
                sl.device_index = td.device_index;
                sl.row_begin = cur;
                sl.row_end = nxt;
                sl.byte_begin = b_begin;
                sl.byte_end = b_end;
                sl.net_expert_slots = net_slots;
                sl.slot_stride_bytes = aligned_slot_stride_;
                sl.generation = 1ULL;
                sl.state = ElasticSliceState::borrowed;
                slices_.push_back(sl);
                ++plan.slice_count;
                plan.total_net_slots += net_slots;
            }
            cur = nxt;
        }

        if (plan.slice_count > 0U && plan.total_net_slots > 0U) {
            min_floor_across_borrowed = std::min(min_floor_across_borrowed, plan.floor_row);
            tensor_plans_.push_back(plan);
        }
    }

    if (slices_.empty() || tensor_plans_.empty()) {
        active_kv_limit_ = global_n_ctx_;
        stats_.active_kv_limit = global_n_ctx_;
        return fail_bypass("zero_net_expert_slots");
    }

    std::uint32_t sum_slots = 0;
    std::uint64_t sum_bytes = 0;
    for (const auto & sl : slices_) {
        sum_slots += sl.net_expert_slots;
        sum_bytes += (sl.byte_end - sl.byte_begin);
    }

    if (cfg_.mode == ElasticKvBorrowMode::auto_select) {
        if (sum_slots < cfg_.auto_min_net_slots) {
            tensor_plans_.clear();
            slices_.clear();
            active_kv_limit_ = global_n_ctx_;
            stats_.active_kv_limit = global_n_ctx_;
            return fail_bypass("auto_net_slots_below_threshold");
        }
        if (sum_bytes < cfg_.auto_min_borrow_bytes) {
            tensor_plans_.clear();
            slices_.clear();
            active_kv_limit_ = global_n_ctx_;
            stats_.active_kv_limit = global_n_ctx_;
            return fail_bypass("auto_borrow_bytes_below_threshold");
        }
        if (base_l1_slots > 0 && cfg_.auto_min_l2_vs_l1_pct > 0 &&
            static_cast<std::uint64_t>(sum_slots) * 100ULL <
                static_cast<std::uint64_t>(base_l1_slots) * static_cast<std::uint64_t>(cfg_.auto_min_l2_vs_l1_pct)) {
            tensor_plans_.clear();
            slices_.clear();
            active_kv_limit_ = global_n_ctx_;
            stats_.active_kv_limit = global_n_ctx_;
            return fail_bypass("auto_l2_ratio_below_threshold");
        }
    }

    active_ = true;
    global_floor_row_ = min_floor_across_borrowed;
    stats_.active = true;
    stats_.floor_row = global_floor_row_;
    stats_.borrowed_tensors = static_cast<std::uint32_t>(tensor_plans_.size());
    stats_.total_slices = static_cast<std::uint32_t>(slices_.size());
    stats_.total_net_expert_slots = sum_slots;
    stats_.total_borrowable_bytes = sum_bytes;

    recompute_active_kv_limit();
    refresh_borrowed_counters();
    return true;
}

bool ElasticKvTailManager::validate_slice_access(std::uint32_t slice_id,
                                                 std::uint64_t expected_gen) noexcept {
    if (!active_ || slice_id >= slices_.size()) {
        ++stats_.stale_gen_rejections;
        return false;
    }
    const auto & sl = slices_[slice_id];
    if (sl.state != ElasticSliceState::borrowed || sl.generation != expected_gen) {
        ++stats_.stale_gen_rejections;
        return false;
    }
    return true;
}

bool ElasticKvTailManager::is_slice_borrowed(std::uint32_t slice_id) const noexcept {
    if (!active_ || slice_id >= slices_.size()) {
        return false;
    }
    return slices_[slice_id].state == ElasticSliceState::borrowed;
}

std::uint32_t ElasticKvTailManager::mark_yield_needed(std::uint32_t target_rows) noexcept {
    if (!active_) return 0;
    std::uint32_t marked = 0;
    for (auto & sl : slices_) {
        if (sl.state == ElasticSliceState::borrowed && sl.row_begin < target_rows) {
            sl.state = ElasticSliceState::yield_pending;
            ++sl.generation;
            ++marked;
        }
    }
    if (marked > 0) {
        // Cancel any pending shrink hysteresis when expanding
        reclaim_timer_running_ = false;
        refresh_borrowed_counters();
    }
    return marked;
}

std::uint32_t ElasticKvTailManager::commit_yield_at_batch_entry(
    std::uint32_t required_rows,
    const SyncQueuesFn & sync_all_queues,
    const InvalidateSliceFn & invalidate_slice) {
    if (!active_) return 0;

    std::vector<std::uint32_t> to_yield;
    to_yield.reserve(tensor_plans_.size() * 2U);
    std::vector<std::uint32_t> per_tensor_cnt(tensor_plans_.size(), 0U);

    for (auto & sl : slices_) {
        if (sl.state == ElasticSliceState::yield_pending) {
            to_yield.push_back(sl.slice_id);
            ++per_tensor_cnt[sl.tensor_idx];
        } else if (sl.state == ElasticSliceState::borrowed && sl.row_begin < required_rows) {
            sl.state = ElasticSliceState::yield_pending;
            ++sl.generation;
            to_yield.push_back(sl.slice_id);
            ++per_tensor_cnt[sl.tensor_idx];
        }
    }

    if (to_yield.empty()) {
        return 0;
    }

    // Cancel any shrink timer on expansion
    reclaim_timer_running_ = false;

    // Step 2: Synchronize ALL relevant GPU queues (compute + async H2D/transfer) ONCE
    if (sync_all_queues) {
        sync_all_queues();
        ++stats_.sync_barrier_calls;
    }

    // Step 3: Batch-invalidate L2 expert mappings & publish expanded KV ownership
    for (const std::uint32_t sid : to_yield) {
        if (invalidate_slice) {
            invalidate_slice(sid);
        }
        auto & sl = slices_[sid];
        sl.state = ElasticSliceState::kv_owned;
        ++sl.generation;
    }

    std::uint32_t max_per_tensor = 0;
    for (const std::uint32_t c : per_tensor_cnt) {
        max_per_tensor = std::max(max_per_tensor, c);
    }
    ++stats_.yield_events;
    if (max_per_tensor > 1U) {
        ++stats_.multi_slice_yields;
    } else {
        ++stats_.single_slice_yields;
    }
    stats_.yield_slices_total += to_yield.size();

    recompute_active_kv_limit();
    refresh_borrowed_counters();
    return static_cast<std::uint32_t>(to_yield.size());
}

std::uint32_t ElasticKvTailManager::maybe_reclaim_at_batch_entry(
    std::uint32_t used_max_p1,
    std::uint32_t batch_reserved_rows,
    std::uint32_t fa_pad,
    std::uint64_t now_ms,
    const SyncQueuesFn & sync_all_queues) {
    if (!active_) return 0;

    // Strictly anchor continuous safe tail to highest live physical KV row (used_max_p1),
    // batch reserved rows, headroom, and FA padding alignment — NEVER reclaim above a live hole!
    const std::uint32_t align = std::max<std::uint32_t>(cfg_.cell_align, std::max<std::uint32_t>(1U, fa_pad));
    const std::uint32_t live_rows = std::max(used_max_p1, batch_reserved_rows);
    const std::uint64_t live_plus_headroom =
        std::min<std::uint64_t>(global_n_ctx_, static_cast<std::uint64_t>(live_rows) + headroom_rows_);
    const std::uint32_t safe_kv_end = std::max<std::uint32_t>(
        global_floor_row_,
        std::min<std::uint32_t>(global_n_ctx_, align_up_u32(static_cast<std::uint32_t>(live_plus_headroom), align)));

    // Check hysteresis drop threshold: active_kv_limit_ - safe_kv_end >= reclaim_hyst_pct% of n_ctx
    if (active_kv_limit_ <= safe_kv_end) {
        reclaim_timer_running_ = false;
        return 0;
    }
    const std::uint64_t reclaimable_rows = active_kv_limit_ - safe_kv_end;
    if (reclaimable_rows * 100ULL < static_cast<std::uint64_t>(global_n_ctx_) * cfg_.reclaim_hyst_pct) {
        reclaim_timer_running_ = false;
        return 0;
    }

    // Collect candidate continuous tail slices (KV_OWNED and row_begin >= safe_kv_end)
    std::vector<std::uint32_t> candidates;
    for (const auto & tp : tensor_plans_) {
        // Scan from the tail backward strictly continuously
        for (std::uint32_t k = tp.slice_count; k > 0; --k) {
            const auto & sl = slices_[tp.slice_begin_idx + (k - 1U)];
            if (sl.row_begin < safe_kv_end) {
                break;
            }
            if (sl.state == ElasticSliceState::kv_owned) {
                candidates.push_back(sl.slice_id);
            } else if (sl.state == ElasticSliceState::yield_pending) {
                // Should not happen at clean shrink point; stop scanning this tensor
                break;
            }
        }
    }
    if (candidates.empty()) {
        reclaim_timer_running_ = false;
        return 0;
    }

    if (!reclaim_timer_running_) {
        reclaim_timer_running_ = true;
        reclaim_timer_start_ms_ = now_ms;
        if (cfg_.reclaim_hold_ms > 0U) {
            return 0;
        }
    } else if (now_ms < reclaim_timer_start_ms_ ||
               (now_ms - reclaim_timer_start_ms_) < cfg_.reclaim_hold_ms) {
        return 0;
    }

    // Hysteresis satisfied!
    // Step 1: Mark candidates RECLAIM_PENDING and tighten active_kv_limit_ FIRST
    // so no KV write can target these tail rows.
    for (const std::uint32_t sid : candidates) {
        auto & sl = slices_[sid];
        sl.state = ElasticSliceState::reclaim_pending;
        ++sl.generation;
    }
    recompute_active_kv_limit();

    // Step 2: Synchronize GPU queues ONCE so any prior KV read/write in the tail has finished.
    if (sync_all_queues) {
        sync_all_queues();
        ++stats_.sync_barrier_calls;
    }

    // Step 3: Reopen tail slices to BORROWED (L2 expert cache can admit into them again).
    for (const std::uint32_t sid : candidates) {
        auto & sl = slices_[sid];
        sl.state = ElasticSliceState::borrowed;
        ++sl.generation;
    }

    reclaim_timer_running_ = false;
    ++stats_.reclaim_events;
    stats_.reclaim_slices_total += candidates.size();
    refresh_borrowed_counters();
    return static_cast<std::uint32_t>(candidates.size());
}

std::uint32_t ElasticKvTailManager::reclaim_all_for_whole_buffer_op(
    const SyncQueuesFn & sync_all_queues,
    const InvalidateSliceFn & invalidate_slice) {
    if (!active_) return 0;

    std::vector<std::uint32_t> to_yield;
    to_yield.reserve(slices_.size());
    for (auto & sl : slices_) {
        if (sl.state != ElasticSliceState::kv_owned) {
            sl.state = ElasticSliceState::yield_pending;
            ++sl.generation;
            to_yield.push_back(sl.slice_id);
        }
    }

    reclaim_timer_running_ = false;
    if (to_yield.empty()) {
        active_kv_limit_ = global_n_ctx_;
        stats_.active_kv_limit = global_n_ctx_;
        return 0;
    }

    if (sync_all_queues) {
        sync_all_queues();
        ++stats_.sync_barrier_calls;
    }
    for (const std::uint32_t sid : to_yield) {
        if (invalidate_slice) {
            invalidate_slice(sid);
        }
        auto & sl = slices_[sid];
        sl.state = ElasticSliceState::kv_owned;
        ++sl.generation;
    }

    ++stats_.whole_buffer_reclaims;
    recompute_active_kv_limit();
    refresh_borrowed_counters();
    return static_cast<std::uint32_t>(to_yield.size());
}

std::uint32_t ElasticKvTailManager::rearm_after_clear(const SyncQueuesFn & sync_all_queues) {
    if (!active_) return 0;

    if (sync_all_queues) {
        sync_all_queues();
        ++stats_.sync_barrier_calls;
    }

    std::uint32_t rearmed = 0;
    for (auto & sl : slices_) {
        if (sl.state == ElasticSliceState::kv_owned) {
            sl.state = ElasticSliceState::borrowed;
            ++sl.generation;
            ++rearmed;
        }
    }
    reclaim_timer_running_ = false;
    recompute_active_kv_limit();
    refresh_borrowed_counters();
    return rearmed;
}

std::size_t ElasticKvTailManager::role_offset_in_slot(std::size_t role_idx) const noexcept {
    return role_idx < 3U ? role_offsets_[role_idx] : 0U;
}

std::size_t ElasticKvTailManager::scale_offset_in_slot(std::size_t role_idx,
                                                       std::size_t scale_kind) const noexcept {
    return (role_idx < 3U && scale_kind < 2U) ? scale_offsets_[role_idx][scale_kind] : 0U;
}

void ElasticKvTailManager::recompute_active_kv_limit() noexcept {
    std::uint32_t prefix = global_n_ctx_;
    for (const auto & tp : tensor_plans_) {
        std::uint32_t tensor_limit = tp.desc.n_ctx;
        for (std::uint32_t i = 0; i < tp.slice_count; ++i) {
            const auto & sl = slices_[tp.slice_begin_idx + i];
            if (sl.state != ElasticSliceState::kv_owned) {
                tensor_limit = sl.row_begin;
                break;
            }
        }
        prefix = std::min(prefix, tensor_limit);
    }
    active_kv_limit_ = prefix;
    stats_.active_kv_limit = active_kv_limit_;
}

void ElasticKvTailManager::refresh_borrowed_counters() noexcept {
    std::uint32_t bs = 0;
    std::uint32_t bslots = 0;
    for (const auto & sl : slices_) {
        if (sl.state == ElasticSliceState::borrowed) {
            ++bs;
            bslots += sl.net_expert_slots;
        }
    }
    stats_.borrowed_slices_now = bs;
    stats_.borrowed_expert_slots_now = bslots;
}

std::string ElasticKvTailManager::format_startup_summary() const {
    std::ostringstream oss;
    if (!active_) {
        oss << "[ppr-elastic-kv] active=0 mode=" << elastic_kv_borrow_mode_name(cfg_.mode)
            << " reason=" << (stats_.bypass_reason.empty() ? "inactive" : stats_.bypass_reason);
        return oss.str();
    }
    const double floor_pct_actual =
        global_n_ctx_ > 0 ? (100.0 * static_cast<double>(global_floor_row_) / static_cast<double>(global_n_ctx_)) : 0.0;
    const double borrow_mib = static_cast<double>(stats_.total_borrowable_bytes) / 1048576.0;
    const double usable_mib =
        static_cast<double>(static_cast<std::uint64_t>(stats_.total_net_expert_slots) * aligned_slot_stride_) / 1048576.0;
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "[ppr-elastic-kv] active=1 mode=%s n_ctx=%u floor=%u (%.1f%%) active_limit=%u headroom=%u "
                  "tensors=%u/%u slices=%u net_slots=%u borrow_mib=%.1f usable_mib=%.1f slot_stride=%zu B",
                  elastic_kv_borrow_mode_name(cfg_.mode),
                  global_n_ctx_, global_floor_row_, floor_pct_actual, active_kv_limit_, headroom_rows_,
                  stats_.borrowed_tensors, stats_.total_tensors, stats_.total_slices,
                  stats_.total_net_expert_slots, borrow_mib, usable_mib, aligned_slot_stride_);
    oss << buf;
    return oss.str();
}

} // namespace ppr
