#include "ppr/kv_paged_pool.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace ppr {
namespace {

thread_local const KvPagedPoolConfig * tls_b2_paged_config = nullptr;

bool mul_overflow_u64(std::uint64_t a, std::uint64_t b, std::uint64_t & out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return false;
    }
    if (a > std::numeric_limits<std::uint64_t>::max() / b) {
        return true;
    }
    out = a * b;
    return false;
}

bool add_overflow_u64(std::uint64_t a, std::uint64_t b, std::uint64_t & out) noexcept {
    if (a > std::numeric_limits<std::uint64_t>::max() - b) {
        return true;
    }
    out = a + b;
    return false;
}

std::uint32_t pad_up_u32(std::uint32_t v, std::uint32_t align) noexcept {
    if (align == 0) {
        return v;
    }
    const std::uint32_t rem = v % align;
    if (rem == 0) {
        return v;
    }
    if (v > std::numeric_limits<std::uint32_t>::max() - (align - rem)) {
        return std::numeric_limits<std::uint32_t>::max();
    }
    return v + (align - rem);
}

bool is_valid_page_tokens(std::uint32_t pt) noexcept {
    return pt == 16 || pt == 32 || pt == 64 || pt == 128 || pt == 256;
}

} // namespace

void compute_key_page_minmax(const float * k_f32,
                             std::uint32_t n_tokens,
                             std::uint32_t n_head_kv,
                             std::uint32_t head_dim,
                             std::vector<float> & k_min_out,
                             std::vector<float> & k_max_out) {
    const std::size_t stride = static_cast<std::size_t>(n_head_kv) * head_dim;
    k_min_out.assign(stride, std::numeric_limits<float>::infinity());
    k_max_out.assign(stride, -std::numeric_limits<float>::infinity());
    if (!k_f32 || n_tokens == 0 || stride == 0) {
        k_min_out.assign(stride, 0.0f);
        k_max_out.assign(stride, 0.0f);
        return;
    }
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
        const float * row = k_f32 + static_cast<std::size_t>(t) * stride;
        for (std::size_t j = 0; j < stride; ++j) {
            const float v = row[j];
            if (v < k_min_out[j]) k_min_out[j] = v;
            if (v > k_max_out[j]) k_max_out[j] = v;
        }
    }
}

B2ScratchPlan compute_b2_scratch_plan(const B2ScratchPlanInput & in) noexcept {
    B2ScratchPlan out;
    if (in.n_kv_selected_padded == 0 || in.n_tokens == 0 || in.n_streams == 0 || in.concurrent_copies == 0) {
        out.feasible = false;
        out.error = "invalid zero dimension in B2ScratchPlanInput";
        return out;
    }

    std::uint64_t rows_total = 0;
    if (mul_overflow_u64(in.n_kv_selected_padded, in.n_streams, rows_total)) {
        out.feasible = false;
        out.error = "overflow computing B2 selected rows";
        return out;
    }

    // I32 row table [n_kv_selected_padded, n_streams]
    if (mul_overflow_u64(rows_total, sizeof(std::int32_t), out.row_table_bytes)) {
        out.feasible = false;
        out.error = "overflow computing B2 row table bytes";
        return out;
    }

    // F16 kq_mask [n_kv_selected_padded, n_tokens, 1, n_streams]
    std::uint64_t mask_elems = 0;
    if (mul_overflow_u64(rows_total, in.n_tokens, mask_elems) ||
        mul_overflow_u64(mask_elems, 2ULL, out.kq_mask_bytes)) {
        out.feasible = false;
        out.error = "overflow computing B2 kq_mask bytes";
        return out;
    }

    if (in.exec_mode == KvB2ExecMode::scratch_gather) {
        // ggml_get_rows outputs F32 [n_embd_gqa, n_kv_selected_padded] per K and V.
        std::uint64_t k_f32_row = 0;
        std::uint64_t v_f32_row = 0;
        std::uint64_t kv_f32_row = 0;
        if (mul_overflow_u64(in.n_embd_k_gqa, sizeof(float), k_f32_row) ||
            mul_overflow_u64(in.n_embd_v_gqa, sizeof(float), v_f32_row) ||
            add_overflow_u64(k_f32_row, v_f32_row, kv_f32_row) ||
            mul_overflow_u64(kv_f32_row, rows_total, out.gather_out_bytes)) {
            out.feasible = false;
            out.error = "overflow computing B2 gather_out bytes";
            return out;
        }
        if (in.needs_cast_to_f16) {
            std::uint64_t kv_cast_row = 0;
            if (add_overflow_u64(in.k_row_bytes, in.v_row_bytes, kv_cast_row) ||
                mul_overflow_u64(kv_cast_row, rows_total, out.cast_out_bytes)) {
                out.feasible = false;
                out.error = "overflow computing B2 cast_out bytes";
                return out;
            }
        }
    }

    // Conservative FlashAttention temporary accumulator workspace:
    // F32 partial output + softmax stats proportional to [n_head_q * head_dim_v * n_tokens].
    std::uint64_t fa_elems = 0;
    const std::uint64_t fa_dim = std::max<std::uint64_t>(128ULL, in.n_embd_v_gqa);
    if (mul_overflow_u64(std::max<std::uint64_t>(1ULL, in.n_head_q), fa_dim, fa_elems) ||
        mul_overflow_u64(fa_elems, in.n_tokens, fa_elems) ||
        mul_overflow_u64(fa_elems, sizeof(float) * 2ULL, out.fa_workspace_bytes)) {
        out.feasible = false;
        out.error = "overflow computing B2 FA workspace bytes";
        return out;
    }

    std::uint64_t single_copy = 0;
    if (add_overflow_u64(out.gather_src_bytes, out.gather_out_bytes, single_copy) ||
        add_overflow_u64(single_copy, out.cast_out_bytes, single_copy) ||
        add_overflow_u64(single_copy, out.kq_mask_bytes, single_copy) ||
        add_overflow_u64(single_copy, out.row_table_bytes, single_copy) ||
        add_overflow_u64(single_copy, out.fa_workspace_bytes, single_copy) ||
        mul_overflow_u64(single_copy, in.concurrent_copies, out.total_scratch_bytes)) {
        out.feasible = false;
        out.error = "overflow computing total B2 scratch bytes";
        return out;
    }

    if (in.scratch_budget_bytes > 0 && out.total_scratch_bytes > in.scratch_budget_bytes) {
        out.feasible = false;
        out.error = "B2 scratch requirement exceeds scratch budget";
        return out;
    }

    return out;
}

std::uint32_t compute_b2_bypass_tokens(std::uint64_t kv_cs_budget_bytes,
                                       std::uint64_t bytes_per_token_all_layers,
                                       std::size_t explicit_override) noexcept {
    if (explicit_override > 0) {
        return static_cast<std::uint32_t>(
            std::min<std::size_t>(explicit_override, static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())));
    }
    constexpr std::uint64_t kMinBypass = 16384ULL;
    constexpr std::uint64_t kMaxBypass = 32768ULL;
    if (bytes_per_token_all_layers == 0) {
        return static_cast<std::uint32_t>(kMinBypass);
    }
    const std::uint64_t fit = kv_cs_budget_bytes / bytes_per_token_all_layers;
    return static_cast<std::uint32_t>(std::clamp<std::uint64_t>(fit, kMinBypass, kMaxBypass));
}

KvPagedPool::KvPagedPool(KvPagedPoolConfig cfg) : cfg_(cfg) {
    if (!is_valid_page_tokens(cfg_.page_tokens)) {
        throw std::invalid_argument("KvPagedPool: page_tokens must be one of 16, 32, 64, 128, 256");
    }
    if (cfg_.kv_size < cfg_.page_tokens || (cfg_.kv_size % cfg_.page_tokens) != 0) {
        throw std::invalid_argument("KvPagedPool: kv_size must be a positive multiple of page_tokens");
    }
    total_pages_ = cfg_.kv_size / cfg_.page_tokens;
    const bool dual_pool = (cfg_.b3_cold_dtype != KvB3ColdDtype::off);
    hot_pages_ = (dual_pool && cfg_.b3_hot_pages > 0)
        ? std::clamp<std::uint32_t>(cfg_.b3_hot_pages, 1u, total_pages_)
        : total_pages_;

    auto init_free_stack = [&](std::vector<std::uint32_t> & stack, std::uint32_t n_slots) {
        stack.clear();
        stack.reserve(n_slots);
        if (cfg_.non_linear_slot_order && n_slots > 1) {
            for (std::uint32_t s = 0; s < n_slots; s += 2) {
                stack.push_back(s);
            }
            for (std::uint32_t s = 1; s < n_slots; s += 2) {
                stack.push_back(s);
            }
        } else {
            for (std::uint32_t s = n_slots; s-- > 0;) {
                stack.push_back(s);
            }
        }
    };

    slot_epochs_.assign(hot_pages_, 1ULL);
    init_free_stack(free_slots_, hot_pages_);
    if (dual_pool) {
        cold_slot_epochs_.assign(total_pages_, 1ULL);
        init_free_stack(cold_free_slots_, total_pages_);
    }

    if (cfg_.b3_warm_pages == 0u) {
        warm_gather_ops_ = make_builtin_kv_warm_gather_ops("warm_none");
    } else if (!cfg_.b3_warm_lag1) {
        warm_gather_ops_ = make_builtin_kv_warm_gather_ops("warm_host_s2a");
    } else if (cfg_.b3_warm_dtype == KvB3WarmDtype::quant_ext) {
        warm_gather_ops_ = make_builtin_kv_warm_gather_ops("warm_gpu_quant_ext_fused");
    } else {
        warm_gather_ops_ = make_builtin_kv_warm_gather_ops("warm_gpu_f16_q8_lag1");
    }
}

bool KvPagedPool::bind_and_freeze_warm_gather_ops(bool quant_ext_active) noexcept {
    if (warm_gather_ops_frozen_) {
        return false;
    }
    if (cfg_.b3_warm_pages == 0u) {
        warm_gather_ops_ = make_builtin_kv_warm_gather_ops("warm_none");
    } else if (!cfg_.b3_warm_lag1) {
        warm_gather_ops_ = make_builtin_kv_warm_gather_ops("warm_host_s2a");
    } else if (quant_ext_active) {
        warm_gather_ops_ = make_builtin_kv_warm_gather_ops("warm_gpu_quant_ext_fused");
    } else {
        warm_gather_ops_ = make_builtin_kv_warm_gather_ops("warm_gpu_f16_q8_lag1");
    }
    warm_gather_ops_frozen_ = true;
    return true;
}

bool KvPagedPool::bind_test_warm_gather_ops(const KvWarmGatherOps & ops, bool freeze) noexcept {
    if (warm_gather_ops_frozen_) {
        return false;
    }
    warm_gather_ops_ = ops;
    if (freeze) {
        warm_gather_ops_frozen_ = true;
    }
    return true;
}

std::optional<std::uint32_t> KvPagedPool::alloc_phys_slot_locked() {
    if (free_slots_.empty()) {
        return std::nullopt;
    }
    const std::uint32_t slot = free_slots_.back();
    free_slots_.pop_back();
    slot_epochs_[slot] += 1ULL;
    return slot;
}

void KvPagedPool::free_phys_slot_locked(std::uint32_t slot) {
    if (slot < hot_pages_) {
        slot_epochs_[slot] += 1ULL;
        free_slots_.push_back(slot);
    }
}

std::optional<std::uint32_t> KvPagedPool::alloc_cold_slot_locked() {
    if (cold_free_slots_.empty()) {
        return std::nullopt;
    }
    const std::uint32_t slot = cold_free_slots_.back();
    cold_free_slots_.pop_back();
    cold_slot_epochs_[slot] += 1ULL;
    // Cancel any stale deferred reclaim record for this physical
    // cold slot before reassigning it to a new page, preventing later seq_rm/seq_keep drains
    // from wiping the newly committed cold slot.
    if (!reclaimed_cold_slots_.empty()) {
        reclaimed_cold_slots_.erase(
            std::remove(reclaimed_cold_slots_.begin(), reclaimed_cold_slots_.end(), slot),
            reclaimed_cold_slots_.end());
    }
    return slot;
}

void KvPagedPool::free_cold_slot_locked(std::uint32_t slot, bool record_reclaim) {
    if (slot < total_pages_ && !cold_slot_epochs_.empty()) {
        cold_slot_epochs_[slot] += 1ULL;
        cold_free_slots_.push_back(slot);
        if (record_reclaim) {
            reclaimed_cold_slots_.push_back(slot);
        }
    }
}

void KvPagedPool::free_page_slot_locked(const KvPageDescriptor & page) {
    if (page.is_cold) {
        free_cold_slot_locked(page.phys_slot);
    } else {
        free_phys_slot_locked(page.phys_slot);
    }
}

void KvPagedPool::try_seal_page_locked(KvPageDescriptor & page) {
    if (!page.sealed && page.n_valid_tokens >= cfg_.page_tokens) {
        page.sealed = true;
        page.role_tags &= ~kKvPageTagTailWritable;
        if (page.n_valid_tokens == cfg_.page_tokens) {
            const bool inserted = seq_pending_summary_ids_[page.seq_id].insert(page.page_id).second;
            if (inserted && active_prepare_undo_ && !active_prepare_undo_->entries.empty()) {
                active_prepare_undo_->entries.back().added_pending_summary_ids.push_back(page.page_id);
            }
        }
    }
}

bool KvPagedPool::peek_allocate_cells(std::int32_t seq_id,
                                      std::size_t n_tokens,
                                      std::vector<std::uint32_t> & out_cells) const {
    out_cells.clear();
    if (n_tokens == 0) {
        return true;
    }
    std::lock_guard<std::mutex> lock(mu_);
    std::uint32_t tail_slot = 0;
    std::uint32_t tail_used = cfg_.page_tokens;
    auto it = seq_pages_.find(seq_id);
    if (it != seq_pages_.end() && !it->second.empty()) {
        const auto & back = it->second.back();
        if (!back.sealed && back.n_valid_tokens < cfg_.page_tokens) {
            tail_slot = back.phys_slot;
            tail_used = back.n_valid_tokens;
        }
    }

    const std::size_t avail_in_tail = cfg_.page_tokens - tail_used;
    const std::size_t rem_after_tail = (n_tokens > avail_in_tail) ? (n_tokens - avail_in_tail) : 0;
    const std::size_t extra_pages_needed = (rem_after_tail + cfg_.page_tokens - 1) / cfg_.page_tokens;
    if (extra_pages_needed > free_slots_.size()) {
        return false;
    }

    out_cells.reserve(n_tokens);
    std::size_t free_idx = free_slots_.size();
    for (std::size_t i = 0; i < n_tokens; ++i) {
        if (tail_used >= cfg_.page_tokens) {
            if (free_idx == 0) {
                return false;
            }
            tail_slot = free_slots_[--free_idx];
            tail_used = 0;
        }
        out_cells.push_back(tail_slot * cfg_.page_tokens + tail_used);
        ++tail_used;
    }
    return true;
}

bool KvPagedPool::allocate_cells(std::int32_t seq_id,
                                 const std::int32_t * positions,
                                 std::size_t n_tokens,
                                 std::vector<std::uint32_t> & out_cells) {
    out_cells.clear();
    if (n_tokens == 0) {
        return true;
    }
    if (!positions) {
        return false;
    }

    std::lock_guard<std::mutex> lock(mu_);
    // Check capacity up front BEFORE touching seq_pages_/seq_epochs_ so failure causes zero mutation.
    auto it_pages = seq_pages_.find(seq_id);
    const bool seq_pages_existed = (it_pages != seq_pages_.end());
    std::size_t avail_in_tail = 0;
    if (seq_pages_existed && !it_pages->second.empty() &&
        !it_pages->second.back().sealed && it_pages->second.back().n_valid_tokens < cfg_.page_tokens) {
        avail_in_tail = cfg_.page_tokens - it_pages->second.back().n_valid_tokens;
    }
    const std::size_t rem_after_tail = (n_tokens > avail_in_tail) ? (n_tokens - avail_in_tail) : 0;
    const std::size_t extra_pages_needed = (rem_after_tail + cfg_.page_tokens - 1) / cfg_.page_tokens;
    if (extra_pages_needed > free_slots_.size()) {
        return false;
    }

    PrepareUndoEntry * undo_entry = nullptr;
    if (active_prepare_undo_) {
        PrepareUndoEntry entry;
        entry.seq_id = seq_id;
        entry.seq_pages_existed = seq_pages_existed;
        auto it_ep = seq_epochs_.find(seq_id);
        entry.seq_epoch_existed = (it_ep != seq_epochs_.end());
        entry.prev_seq_epoch = entry.seq_epoch_existed ? it_ep->second : 0ULL;
        entry.prev_next_page_id = next_page_id_;
        if (seq_pages_existed) {
            const auto & existing = it_pages->second;
            entry.prev_num_pages = existing.size();
            if (!existing.empty() && !existing.back().sealed && existing.back().n_valid_tokens < cfg_.page_tokens) {
                const auto & tail = existing.back();
                entry.had_mutable_tail = true;
                entry.prev_tail_n_valid = tail.n_valid_tokens;
                entry.prev_tail_pos_min = tail.pos_min;
                entry.prev_tail_pos_max = tail.pos_max;
                entry.prev_tail_role_tags = tail.role_tags;
                entry.prev_tail_sealed = tail.sealed;
            }
        }
        entry.alloc_slots.reserve(extra_pages_needed);
        active_prepare_undo_->entries.push_back(std::move(entry));
        undo_entry = &active_prepare_undo_->entries.back();
    }

    auto & pages = seq_pages_existed ? it_pages->second : seq_pages_[seq_id];
    std::uint64_t & seq_ep = seq_epochs_[seq_id];
    if (seq_ep == 0) {
        seq_ep = 1;
    }

    out_cells.reserve(n_tokens);
    for (std::size_t i = 0; i < n_tokens; ++i) {
        if (pages.empty() || pages.back().sealed || pages.back().n_valid_tokens >= cfg_.page_tokens) {
            const auto slot_opt = alloc_phys_slot_locked();
            if (!slot_opt.has_value()) {
                return false; // unreachable due to upfront check
            }
            if (undo_entry) {
                undo_entry->alloc_slots.push_back(*slot_opt);
            }
            KvPageDescriptor desc;
            desc.page_id = next_page_id_++;
            desc.ctx_epoch = ctx_epoch_;
            desc.seq_id = seq_id;
            desc.seq_epoch = seq_ep;
            desc.logical_page_idx = static_cast<std::uint32_t>(pages.size());
            desc.tier = KvPageTier::vram_cs;
            desc.phys_slot = *slot_opt;
            desc.slot_epoch = slot_epochs_[*slot_opt];
            desc.refcount = 1;
            desc.role_tags = kKvPageTagBase | kKvPageTagTailWritable;
            desc.sealed = false;
            desc.storage_dtype = cfg_.storage_dtype;
            desc.cells.reserve(cfg_.page_tokens);
            desc.positions.reserve(cfg_.page_tokens);
            pages.push_back(std::move(desc));
        }

        auto & tail = pages.back();
        const std::uint32_t offset_in_page = tail.n_valid_tokens;
        const std::uint32_t phys_cell = tail.phys_slot * cfg_.page_tokens + offset_in_page;
        const std::int32_t pos = positions[i];
        tail.cells.push_back(static_cast<std::int32_t>(phys_cell));
        tail.positions.push_back(pos);
        tail.n_valid_tokens += 1;
        tail.pos_min = std::min(tail.pos_min, pos);
        tail.pos_max = std::max(tail.pos_max, pos);
        out_cells.push_back(phys_cell);

        try_seal_page_locked(tail);
    }

    return true;
}

bool KvPagedPool::adopt_restored_cells(std::int32_t seq_id,
                                       const std::vector<std::pair<std::uint32_t, std::int32_t>> & cell_pos_pairs) {
    std::lock_guard<std::mutex> lock(mu_);
    // Rebuild page descriptors for seq_id from restored physical cells.
    // Remove old pages of seq_id first.
    auto it_old = seq_pages_.find(seq_id);
    if (it_old != seq_pages_.end()) {
        for (const auto & p : it_old->second) {
            page_summaries_.erase(p.page_id);
            free_page_slot_locked(p);
        }
        seq_pages_.erase(it_old);
    }
    seq_pending_summary_ids_.erase(seq_id);
    if (cell_pos_pairs.empty()) {
        return true;
    }

    // Group restored cells by physical page slot, ordered by minimum position.
    std::map<std::uint32_t, std::vector<std::pair<std::uint32_t, std::int32_t>>> by_slot;
    for (const auto & [cell, pos] : cell_pos_pairs) {
        const std::uint32_t slot = cell / cfg_.page_tokens;
        if (slot >= total_pages_) {
            return false;
        }
        by_slot[slot].emplace_back(cell, pos);
    }

    // Mark used physical slots removed from free_slots_.
    std::unordered_set<std::uint32_t> used_slots;
    for (const auto & [slot, _] : by_slot) {
        used_slots.insert(slot);
    }
    free_slots_.erase(
        std::remove_if(free_slots_.begin(), free_slots_.end(),
                       [&](std::uint32_t s) { return used_slots.count(s) != 0; }),
        free_slots_.end());

    // Sort groups by earliest position so logical_page_idx matches chronological order.
    struct Group {
        std::uint32_t slot;
        std::int32_t min_pos;
        std::vector<std::pair<std::uint32_t, std::int32_t>> items;
    };
    std::vector<Group> groups;
    groups.reserve(by_slot.size());
    for (auto & [slot, items] : by_slot) {
        std::sort(items.begin(), items.end(),
                  [](const auto & a, const auto & b) { return a.second < b.second; });
        groups.push_back(Group{slot, items.front().second, std::move(items)});
    }
    std::sort(groups.begin(), groups.end(),
              [](const Group & a, const Group & b) { return a.min_pos < b.min_pos; });

    auto & pages = seq_pages_[seq_id];
    std::uint64_t & seq_ep = seq_epochs_[seq_id];
    seq_ep += 1;

    for (std::size_t gi = 0; gi < groups.size(); ++gi) {
        const auto & g = groups[gi];
        KvPageDescriptor desc;
        desc.page_id = next_page_id_++;
        desc.ctx_epoch = ctx_epoch_;
        desc.seq_id = seq_id;
        desc.seq_epoch = seq_ep;
        desc.logical_page_idx = static_cast<std::uint32_t>(gi);
        desc.tier = KvPageTier::vram_cs;
        desc.phys_slot = g.slot;
        slot_epochs_[g.slot] += 1ULL;
        desc.slot_epoch = slot_epochs_[g.slot];
        desc.refcount = 1;
        desc.storage_dtype = cfg_.storage_dtype;
        desc.cells.reserve(g.items.size());
        desc.positions.reserve(g.items.size());
        for (const auto & [cell, pos] : g.items) {
            desc.cells.push_back(static_cast<std::int32_t>(cell));
            desc.positions.push_back(pos);
            desc.pos_min = std::min(desc.pos_min, pos);
            desc.pos_max = std::max(desc.pos_max, pos);
            desc.n_valid_tokens += 1;
        }
        const bool is_last = (gi + 1 == groups.size());
        bool is_contiguous_prefix = true;
        for (std::size_t k = 0; k < desc.cells.size(); ++k) {
            if (desc.cells[k] != static_cast<std::int32_t>(g.slot * cfg_.page_tokens + k)) {
                is_contiguous_prefix = false;
                break;
            }
        }
        if (!is_last || desc.n_valid_tokens >= cfg_.page_tokens || !is_contiguous_prefix) {
            desc.sealed = true;
            desc.role_tags = kKvPageTagBase;
            if (desc.n_valid_tokens == cfg_.page_tokens) {
                seq_pending_summary_ids_[seq_id].insert(desc.page_id);
            }
        } else {
            desc.sealed = false;
            desc.role_tags = kKvPageTagBase | kKvPageTagTailWritable;
        }
        pages.push_back(std::move(desc));
    }
    return true;
}

bool KvPagedPool::seq_rm(std::int32_t seq_id, std::int32_t p0, std::int32_t p1) {
    std::lock_guard<std::mutex> lock(mu_);
    const std::int32_t lo = (p0 < 0) ? 0 : p0;
    const std::int32_t hi = (p1 < 0) ? std::numeric_limits<std::int32_t>::max() : p1;

    auto process_seq = [&](std::int32_t sid) {
        auto it = seq_pages_.find(sid);
        if (it == seq_pages_.end()) {
            return;
        }
        auto & pages = it->second;
        std::vector<KvPageDescriptor> kept;
        kept.reserve(pages.size());
        for (auto & p : pages) {
            std::vector<std::int32_t> new_cells;
            std::vector<std::int32_t> new_pos;
            std::int32_t new_min = std::numeric_limits<std::int32_t>::max();
            std::int32_t new_max = -1;
            for (std::size_t k = 0; k < p.cells.size(); ++k) {
                const std::int32_t pos = p.positions[k];
                if (pos >= lo && pos < hi) {
                    continue;
                }
                new_cells.push_back(p.cells[k]);
                new_pos.push_back(pos);
                new_min = std::min(new_min, pos);
                new_max = std::max(new_max, pos);
            }
            if (new_cells.empty()) {
                retire_base_page_locked(std::move(p));
            } else {
                const bool shrunk = (new_cells.size() != p.cells.size());
                p.cells = std::move(new_cells);
                p.positions = std::move(new_pos);
                p.n_valid_tokens = static_cast<std::uint32_t>(p.cells.size());
                p.pos_min = new_min;
                p.pos_max = new_max;
                if (shrunk) {
                    page_summaries_.erase(p.page_id);
                    if (auto psit = seq_pending_summary_ids_.find(sid); psit != seq_pending_summary_ids_.end()) {
                        psit->second.erase(p.page_id);
                        if (psit->second.empty()) {
                            seq_pending_summary_ids_.erase(psit);
                        }
                    }
                    const std::uint32_t extra_tags = p.role_tags & ~(kKvPageTagBase | kKvPageTagTailWritable);
                    bool is_contiguous_prefix = true;
                    for (std::size_t k = 0; k < p.cells.size(); ++k) {
                        if (p.cells[k] != static_cast<std::int32_t>(p.phys_slot * cfg_.page_tokens + k)) {
                            is_contiguous_prefix = false;
                            break;
                        }
                    }
                    if (!p.is_cold && is_contiguous_prefix && p.n_valid_tokens < cfg_.page_tokens) {
                        p.sealed = false;
                        p.role_tags = extra_tags | kKvPageTagBase | kKvPageTagTailWritable;
                    } else {
                        p.sealed = true;
                        p.role_tags = extra_tags | kKvPageTagBase;
                    }
                    p.summary.valid = false;
                    p.repr_version += 1;
                }
                p.logical_page_idx = static_cast<std::uint32_t>(kept.size());
                kept.push_back(std::move(p));
            }
        }
        if (kept.empty()) {
            seq_pages_.erase(it);
            seq_pending_summary_ids_.erase(sid);
            seq_entered_sparse_.erase(sid);
            entered_sparse_ = !seq_entered_sparse_.empty();
        } else {
            // Only the final page may remain writable tail; seal any earlier partial pages.
            for (std::size_t pi = 0; pi + 1 < kept.size(); ++pi) {
                if (!kept[pi].sealed) {
                    kept[pi].sealed = true;
                    kept[pi].role_tags &= ~kKvPageTagTailWritable;
                }
            }
            pages = std::move(kept);
        }
    };

    if (seq_id < 0) {
        std::vector<std::int32_t> all_ids;
        for (const auto & [sid, _] : seq_pages_) {
            all_ids.push_back(sid);
        }
        for (std::int32_t sid : all_ids) {
            process_seq(sid);
        }
    } else {
        process_seq(seq_id);
    }
    return true;
}

void KvPagedPool::seq_keep(std::int32_t seq_id) {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto it = seq_pages_.begin(); it != seq_pages_.end();) {
        if (it->first != seq_id) {
            for (auto & p : it->second) {
                retire_base_page_locked(std::move(p));
            }
            seq_pending_summary_ids_.erase(it->first);
            seq_entered_sparse_.erase(it->first);
            it = seq_pages_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto sit = seq_entered_sparse_.begin(); sit != seq_entered_sparse_.end();) {
        if (*sit != seq_id) {
            sit = seq_entered_sparse_.erase(sit);
        } else {
            ++sit;
        }
    }
    entered_sparse_ = !seq_entered_sparse_.empty();
}

void KvPagedPool::clear() {
    std::lock_guard<std::mutex> lock(mu_);
    seq_pages_.clear();
    seq_epochs_.clear();
    page_summaries_.clear();
    seq_pending_summary_ids_.clear();
    deferred_reclaim_.clear();
    reclaimed_cold_slots_.clear();
    ctx_epoch_ += 1;
    last_step_sparse_ = false;
    entered_sparse_ = false;
    seq_entered_sparse_.clear();
    last_selected_pages_ = 0;
    last_selected_rows_ = 0;
    last_padded_rows_ = 0;
    free_slots_.clear();
    free_slots_.reserve(hot_pages_);
    for (std::uint32_t s = 0; s < hot_pages_; ++s) {
        slot_epochs_[s] += 1ULL;
    }
    if (cfg_.non_linear_slot_order && hot_pages_ > 1) {
        for (std::uint32_t s = 0; s < hot_pages_; s += 2) {
            free_slots_.push_back(s);
        }
        for (std::uint32_t s = 1; s < hot_pages_; s += 2) {
            free_slots_.push_back(s);
        }
    } else {
        for (std::uint32_t s = hot_pages_; s-- > 0;) {
            free_slots_.push_back(s);
        }
    }
    if (cfg_.b3_cold_dtype != KvB3ColdDtype::off) {
        cold_free_slots_.clear();
        cold_free_slots_.reserve(total_pages_);
        for (std::uint32_t s = 0; s < total_pages_; ++s) {
            cold_slot_epochs_[s] += 1ULL;
        }
        if (cfg_.non_linear_slot_order && total_pages_ > 1) {
            for (std::uint32_t s = 0; s < total_pages_; s += 2) {
                cold_free_slots_.push_back(s);
            }
            for (std::uint32_t s = 1; s < total_pages_; s += 2) {
                cold_free_slots_.push_back(s);
            }
        } else {
            for (std::uint32_t s = total_pages_; s-- > 0;) {
                cold_free_slots_.push_back(s);
            }
        }
    }
}

std::int32_t KvPagedPool::seq_pos_min(std::int32_t seq_id) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = seq_pages_.find(seq_id);
    if (it == seq_pages_.end() || it->second.empty()) {
        return -1;
    }
    std::int32_t m = std::numeric_limits<std::int32_t>::max();
    for (const auto & p : it->second) {
        if (p.n_valid_tokens > 0) {
            m = std::min(m, p.pos_min);
        }
    }
    return (m == std::numeric_limits<std::int32_t>::max()) ? -1 : m;
}

std::int32_t KvPagedPool::seq_pos_max(std::int32_t seq_id) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = seq_pages_.find(seq_id);
    if (it == seq_pages_.end() || it->second.empty()) {
        return -1;
    }
    std::int32_t m = -1;
    for (const auto & p : it->second) {
        if (p.n_valid_tokens > 0) {
            m = std::max(m, p.pos_max);
        }
    }
    return m;
}

std::uint32_t KvPagedPool::seq_n_cells(std::int32_t seq_id) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = seq_pages_.find(seq_id);
    if (it == seq_pages_.end()) {
        return 0;
    }
    std::uint32_t total = 0;
    for (const auto & p : it->second) {
        total += p.n_valid_tokens;
    }
    return total;
}

std::vector<std::int32_t> KvPagedPool::active_seq_ids() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::int32_t> out;
    out.reserve(seq_pages_.size());
    for (const auto & [sid, pages] : seq_pages_) {
        if (!pages.empty()) {
            out.push_back(sid);
        }
    }
    return out;
}

std::vector<std::uint32_t> KvPagedPool::take_reclaimed_cold_slots() {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::uint32_t> out;
    out.swap(reclaimed_cold_slots_);
    return out;
}

std::uint32_t KvPagedPool::padded_selected_rows(std::int32_t seq_id, std::uint32_t extra_tokens) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    std::uint32_t n_cells = extra_tokens;
    auto it = seq_pages_.find(seq_id);
    if (it != seq_pages_.end()) {
        for (const auto & p : it->second) {
            n_cells += p.n_valid_tokens;
        }
    }
    const std::uint32_t padded = std::max<std::uint32_t>(256u, pad_up_u32(n_cells, 256u));
    return std::min<std::uint32_t>(padded, cfg_.kv_size);
}

namespace {

struct SparsePartitionCounts {
    std::uint32_t total_cells = 0;
    std::uint32_t pinned_hot_tokens = 0;
    std::uint32_t pinned_cold_tokens = 0;
    std::uint32_t middle_hot_tokens = 0;
    std::size_t   middle_total_pages = 0;
    std::size_t   middle_cold_pages = 0;
};

// P1-2: Zero-allocation two-pass scan matching partition_pages_for_sparse() identically.
SparsePartitionCounts count_pages_for_sparse(const std::vector<KvPageDescriptor> & pages,
                                             std::uint32_t page_tokens,
                                             std::uint32_t sink_pages,
                                             std::uint32_t recent_pages) noexcept {
    SparsePartitionCounts out{};
    std::size_t n_full = 0;
    for (const auto & p : pages) {
        if (p.n_valid_tokens == 0) {
            continue;
        }
        out.total_cells += p.n_valid_tokens;
        if (p.sealed && p.n_valid_tokens == page_tokens) {
            ++n_full;
        }
    }
    const std::size_t n_sink = std::min<std::size_t>(sink_pages, n_full);
    const std::size_t n_recent = std::min<std::size_t>(recent_pages, n_full - n_sink);
    const std::size_t mid_end = n_full - n_recent;

    std::size_t full_idx = 0;
    for (const auto & p : pages) {
        if (p.n_valid_tokens == 0) {
            continue;
        }
        if (p.sealed && p.n_valid_tokens == page_tokens) {
            const bool is_mid = (full_idx >= n_sink && full_idx < mid_end);
            ++full_idx;
            if (is_mid) {
                ++out.middle_total_pages;
                if (p.is_cold) {
                    ++out.middle_cold_pages;
                } else {
                    out.middle_hot_tokens += p.n_valid_tokens;
                }
                continue;
            }
        }
        if (p.is_cold) {
            out.pinned_cold_tokens += p.n_valid_tokens;
        } else {
            out.pinned_hot_tokens += p.n_valid_tokens;
        }
    }
    return out;
}

void partition_pages_for_sparse(const std::vector<KvPageDescriptor> & pages,
                                std::uint32_t page_tokens,
                                std::uint32_t sink_pages,
                                std::uint32_t recent_pages,
                                std::vector<std::size_t> & pinned_indices,
                                std::vector<std::size_t> & middle_cand_indices) {
    pinned_indices.clear();
    middle_cand_indices.clear();

    std::size_t n_full = 0;
    for (const auto & p : pages) {
        if (p.n_valid_tokens > 0 && p.sealed && p.n_valid_tokens == page_tokens) {
            ++n_full;
        }
    }
    const std::size_t n_sink = std::min<std::size_t>(sink_pages, n_full);
    const std::size_t n_recent = std::min<std::size_t>(recent_pages, n_full - n_sink);
    const std::size_t mid_end = n_full - n_recent;

    std::size_t full_idx = 0;
    for (std::size_t i = 0; i < pages.size(); ++i) {
        const auto & p = pages[i];
        if (p.n_valid_tokens == 0) {
            continue;
        }
        if (p.sealed && p.n_valid_tokens == page_tokens) {
            if (full_idx >= n_sink && full_idx < mid_end) {
                middle_cand_indices.push_back(i);
            } else {
                pinned_indices.push_back(i);
            }
            ++full_idx;
        } else {
            // Writable tail or partial-hole sealed page: always pinned so all middle candidates
            // have identical size == page_tokens.
            pinned_indices.push_back(i);
        }
    }
}

struct CellEpochDeduper {
    std::vector<std::uint16_t> & epoch;
    std::uint16_t & stamp;
    std::unordered_set<std::int32_t> & overflow;
    std::uint32_t max_fast_cell = 0;

    void reset(std::uint32_t max_cell_hint) {
        max_fast_cell = std::min<std::uint32_t>(max_cell_hint, 1u << 20); // cap epoch array <= 2 MiB
        if (epoch.size() < max_fast_cell) {
            epoch.assign(max_fast_cell, 0u);
            stamp = 0u;
        }
        if (++stamp == 0u) {
            std::fill(epoch.begin(), epoch.end(), 0u);
            stamp = 1u;
        }
        overflow.clear();
    }

    bool insert(std::int32_t cell) {
        if (cell >= 0 && static_cast<std::uint32_t>(cell) < epoch.size()) {
            auto & e = epoch[static_cast<std::size_t>(cell)];
            if (e == stamp) {
                return false;
            }
            e = stamp;
            return true;
        }
        return overflow.insert(cell).second;
    }
};

} // namespace

bool KvPagedPool::should_use_sparse_decode(std::int32_t seq_id, std::uint32_t ubatch_n_tokens) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    if (!cfg_.sparse_enabled || ubatch_n_tokens != 1) {
        return false;
    }
    auto it = seq_pages_.find(seq_id);
    if (it == seq_pages_.end()) {
        return false;
    }
    const auto cnt = count_pages_for_sparse(it->second, cfg_.page_tokens, cfg_.sink_pages, cfg_.recent_pages);
    if (cnt.total_cells <= cfg_.bypass_tokens) {
        return false;
    }
    if (cfg_.b3_cold_dtype != KvB3ColdDtype::off) {
        return cnt.middle_cold_pages > cfg_.topk_pages;
    }
    return cnt.middle_total_pages > cfg_.topk_pages;
}

std::uint32_t KvPagedPool::sparse_selected_valid_rows(std::int32_t seq_id) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = seq_pages_.find(seq_id);
    if (it == seq_pages_.end()) {
        return 0;
    }
    const auto cnt = count_pages_for_sparse(it->second, cfg_.page_tokens, cfg_.sink_pages, cfg_.recent_pages);
    std::uint32_t total = cnt.pinned_hot_tokens + cnt.pinned_cold_tokens;
    if (cfg_.b3_cold_dtype != KvB3ColdDtype::off) {
        // Un-demoted hot middle pages stay pinned in the hot pool until demoted.
        total += cnt.middle_hot_tokens;
        const std::size_t k_mid = std::min<std::size_t>(cnt.middle_cold_pages, cfg_.topk_pages);
        total += static_cast<std::uint32_t>(k_mid * cfg_.page_tokens);
    } else {
        const std::size_t k_mid = std::min<std::size_t>(cnt.middle_total_pages, cfg_.topk_pages);
        total += static_cast<std::uint32_t>(k_mid * cfg_.page_tokens);
    }
    return std::min<std::uint32_t>(total, cfg_.kv_size);
}

std::uint32_t KvPagedPool::padded_selected_rows_for_ubatch(std::int32_t seq_id,
                                                           std::uint32_t ubatch_n_tokens) const noexcept {
    if (cfg_.b3_cold_dtype != KvB3ColdDtype::off) {
        std::uint32_t n_cold = 0, n_hot = 0, n_cold_pinned = 0;
        padded_mixed_rows_for_ubatch(seq_id, ubatch_n_tokens, n_cold, n_hot, n_cold_pinned);
        return std::min<std::uint32_t>(std::max<std::uint32_t>(256u, n_cold + n_hot), cfg_.kv_size);
    }
    if (should_use_sparse_decode(seq_id, ubatch_n_tokens)) {
        const std::uint32_t n_valid = sparse_selected_valid_rows(seq_id);
        const std::uint32_t padded = std::max<std::uint32_t>(256u, pad_up_u32(n_valid, 256u));
        return std::min<std::uint32_t>(padded, cfg_.kv_size);
    }
    return padded_selected_rows(seq_id);
}

bool KvPagedPool::has_pending_summary_pages(std::int32_t seq_id) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = seq_pending_summary_ids_.find(seq_id);
    return it != seq_pending_summary_ids_.end() && !it->second.empty();
}

std::vector<std::uint64_t> KvPagedPool::pending_summary_page_ids(std::int32_t seq_id) const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::uint64_t> out;
    auto it = seq_pending_summary_ids_.find(seq_id);
    if (it == seq_pending_summary_ids_.end() || it->second.empty()) {
        return out;
    }
    out.reserve(it->second.size());
    for (std::uint64_t pid : it->second) {
        out.push_back(pid);
    }
    return out;
}

void KvPagedPool::mark_summary_pages_complete(std::int32_t seq_id, const std::vector<std::uint64_t> & page_ids) {
    if (page_ids.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(mu_);
    auto it = seq_pending_summary_ids_.find(seq_id);
    if (it == seq_pending_summary_ids_.end()) {
        return;
    }
    for (std::uint64_t pid : page_ids) {
        it->second.erase(pid);
    }
    if (it->second.empty()) {
        seq_pending_summary_ids_.erase(it);
    }
}

std::vector<KvPendingSummaryPage> KvPagedPool::pending_summary_pages(std::int32_t seq_id, std::int32_t il) const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<KvPendingSummaryPage> out;
    auto psit = seq_pending_summary_ids_.find(seq_id);
    if (psit == seq_pending_summary_ids_.end() || psit->second.empty()) {
        return out;
    }
    const auto & pending_ids = psit->second;
    auto it = seq_pages_.find(seq_id);
    if (it == seq_pages_.end()) {
        return out;
    }
    const auto & pages = it->second;
    out.reserve(pending_ids.size());
    std::size_t found = 0;
    // Scan backward from tail: newly sealed pages are normally at the back, keeping decode O(1).
    for (auto rit = pages.rbegin(); rit != pages.rend() && found < pending_ids.size(); ++rit) {
        const auto & p = *rit;
        if (pending_ids.count(p.page_id) == 0) {
            continue;
        }
        ++found;
        if (!p.sealed || p.n_valid_tokens != cfg_.page_tokens) {
            continue;
        }
        bool ready = false;
        auto pit = page_summaries_.find(p.page_id);
        if (pit != page_summaries_.end()) {
            auto lit = pit->second.find(il);
            if (lit != pit->second.end() &&
                lit->second.valid &&
                lit->second.slot_epoch == p.slot_epoch &&
                lit->second.repr_version == p.repr_version) {
                ready = true;
            }
        }
        if (!ready) {
            out.push_back(KvPendingSummaryPage{
                p.page_id, p.phys_slot, p.slot_epoch, p.repr_version, p.n_valid_tokens, p.is_cold
            });
        }
    }
    std::reverse(out.begin(), out.end());
    return out;
}

bool KvPagedPool::update_page_layer_summary(std::int32_t seq_id,
                                            std::uint64_t page_id,
                                            std::uint64_t slot_epoch,
                                            std::uint32_t repr_version,
                                            std::int32_t il,
                                            std::uint32_t n_head_kv,
                                            std::uint32_t head_dim,
                                            std::vector<float> k_min,
                                            std::vector<float> k_max) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = seq_pages_.find(seq_id);
    if (it == seq_pages_.end()) {
        return false;
    }
    const KvPageDescriptor * target = nullptr;
    for (const auto & p : it->second) {
        if (p.page_id == page_id) {
            target = &p;
            break;
        }
    }
    if (!target || !target->sealed || target->slot_epoch != slot_epoch || target->repr_version != repr_version) {
        return false;
    }
    const std::size_t expected = static_cast<std::size_t>(n_head_kv) * head_dim;
    if (expected == 0 || k_min.size() != expected || k_max.size() != expected) {
        return false;
    }
    KvPageSummary sum;
    sum.valid = true;
    sum.slot_epoch = slot_epoch;
    sum.repr_version = repr_version;
    sum.n_head_kv = n_head_kv;
    sum.head_dim = head_dim;
    sum.k_min = std::move(k_min);
    sum.k_max = std::move(k_max);
    page_summaries_[page_id][il] = std::move(sum);
    summaries_built_total_ += 1;
    return true;
}

std::uint32_t KvPagedPool::select_sparse_rows_for_layer(std::int32_t seq_id,
                                                        std::int32_t il,
                                                        const float * q_f32,
                                                        std::uint32_t n_head_q,
                                                        std::uint32_t head_dim,
                                                        float kq_scale,
                                                        std::int32_t * out_rows,
                                                        std::uint32_t n_rows_padded,
                                                        bool sanitize_neg_to_safe) const {
    std::lock_guard<std::mutex> lock(mu_);
    if (!out_rows || n_rows_padded == 0) {
        return 0;
    }
    auto it = seq_pages_.find(seq_id);
    if (it == seq_pages_.end() || it->second.empty()) {
        const std::int32_t pad_val = sanitize_neg_to_safe ? 0 : -1;
        for (std::uint32_t i = 0; i < n_rows_padded; ++i) {
            out_rows[i] = pad_val;
        }
        return 0;
    }

    const auto & pages = it->second;
    std::vector<std::size_t> pinned, middle;
    partition_pages_for_sparse(pages, cfg_.page_tokens, cfg_.sink_pages, cfg_.recent_pages, pinned, middle);

    const std::size_t k_mid = std::min<std::size_t>(middle.size(), cfg_.topk_pages);
    std::vector<std::size_t> chosen_middle;
    chosen_middle.reserve(k_mid);

    if (middle.size() <= k_mid) {
        chosen_middle = middle;
    } else if (!q_f32 || n_head_q == 0 || head_dim == 0) {
        // Fallback deterministic recency if query is unavailable
        for (std::size_t i = middle.size() - k_mid; i < middle.size(); ++i) {
            chosen_middle.push_back(middle[i]);
        }
    } else {
        // Scale-invariant GQA interval upper-bound scoring across all query heads:
        //   u(q_h, p) = sum_d max(Q[q_h, d] * K_min[il, p, h_kv, d], Q[q_h, d] * K_max[il, p, h_kv, d])
        //   m(q_h)    = max_p (u(q_h, p) * kq_scale)
        //   score(p)  = sum_{q_h} exp(u(q_h, p) * kq_scale - m(q_h))
        const std::size_t n_cand = middle.size();
        const float eff_scale = (kq_scale > 0.0f && std::isfinite(kq_scale)) ? kq_scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));

        // Lookup summaries once for all candidates
        std::vector<const KvPageSummary *> cand_sums(n_cand, nullptr);
        std::uint32_t n_head_kv = 0;
        for (std::size_t c = 0; c < n_cand; ++c) {
            const auto & p = pages[middle[c]];
            auto pit = page_summaries_.find(p.page_id);
            if (pit != page_summaries_.end()) {
                auto lit = pit->second.find(il);
                if (lit != pit->second.end() &&
                    lit->second.valid &&
                    lit->second.slot_epoch == p.slot_epoch &&
                    lit->second.repr_version == p.repr_version &&
                    lit->second.head_dim == head_dim &&
                    lit->second.n_head_kv > 0) {
                    cand_sums[c] = &lit->second;
                    n_head_kv = lit->second.n_head_kv;
                }
            }
        }

        std::vector<double> page_scores(n_cand, 0.0);
        if (n_head_kv > 0 && (n_head_q % n_head_kv) == 0) {
            const std::uint32_t gqa = n_head_q / n_head_kv;
            std::vector<float> head_logits(n_cand, -std::numeric_limits<float>::infinity());
            for (std::uint32_t hq = 0; hq < n_head_q; ++hq) {
                const std::uint32_t hkv = hq / gqa;
                const float * q_vec = q_f32 + static_cast<std::size_t>(hq) * head_dim;
                float max_l = -std::numeric_limits<float>::infinity();
                for (std::size_t c = 0; c < n_cand; ++c) {
                    const KvPageSummary * sum = cand_sums[c];
                    if (!sum) {
                        head_logits[c] = -std::numeric_limits<float>::infinity();
                        continue;
                    }
                    const float * kmin = sum->k_min.data() + static_cast<std::size_t>(hkv) * head_dim;
                    const float * kmax = sum->k_max.data() + static_cast<std::size_t>(hkv) * head_dim;
                    float acc = 0.0f;
                    for (std::uint32_t d = 0; d < head_dim; ++d) {
                        const float qv = q_vec[d];
                        const float a = qv * kmin[d];
                        const float b = qv * kmax[d];
                        acc += (a > b) ? a : b;
                    }
                    const float logit = acc * eff_scale;
                    head_logits[c] = logit;
                    if (logit > max_l) {
                        max_l = logit;
                    }
                }
                if (std::isfinite(max_l)) {
                    for (std::size_t c = 0; c < n_cand; ++c) {
                        if (std::isfinite(head_logits[c])) {
                            const float diff = head_logits[c] - max_l;
                            if (diff > -40.0f) {
                                page_scores[c] += std::exp(static_cast<double>(diff));
                            }
                        }
                    }
                }
            }
        } else {
            // Summary unavailable fallback: bias toward more recent middle pages
            for (std::size_t c = 0; c < n_cand; ++c) {
                page_scores[c] = static_cast<double>(c + 1);
            }
        }

        std::vector<std::size_t> order(n_cand);
        for (std::size_t c = 0; c < n_cand; ++c) {
            order[c] = c;
        }
        std::partial_sort(order.begin(), order.begin() + k_mid, order.end(),
                          [&](std::size_t a, std::size_t b) {
                              if (page_scores[a] != page_scores[b]) {
                                  return page_scores[a] > page_scores[b];
                              }
                              return pages[middle[a]].logical_page_idx < pages[middle[b]].logical_page_idx;
                          });
        for (std::size_t i = 0; i < k_mid; ++i) {
            chosen_middle.push_back(middle[order[i]]);
        }
    }

    // Collect all selected pages' (pos, cell) pairs and sort chronologically
    std::vector<std::pair<std::int32_t, std::int32_t>> pos_cell;
    pos_cell.reserve(n_rows_padded);
    auto append_page = [&](std::size_t idx) {
        const auto & p = pages[idx];
        for (std::size_t k = 0; k < p.cells.size(); ++k) {
            pos_cell.emplace_back(p.positions[k], p.cells[k]);
        }
    };
    for (std::size_t idx : pinned) {
        append_page(idx);
    }
    for (std::size_t idx : chosen_middle) {
        append_page(idx);
    }

    std::sort(pos_cell.begin(), pos_cell.end(),
              [](const auto & a, const auto & b) {
                  return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
              });

    std::unordered_set<std::int32_t> seen;
    seen.reserve(pos_cell.size() + 1);
    std::uint32_t written = 0;
    for (const auto & [pos, cell] : pos_cell) {
        (void) pos;
        if (written >= n_rows_padded) {
            break;
        }
        if (!seen.insert(cell).second) {
            continue;
        }
        out_rows[written++] = cell;
    }

    const std::int32_t pad_val = sanitize_neg_to_safe ? ((written > 0) ? out_rows[0] : 0) : -1;
    for (std::uint32_t i = written; i < n_rows_padded; ++i) {
        out_rows[i] = pad_val;
    }

    last_selected_pages_ = static_cast<std::uint32_t>(pinned.size() + chosen_middle.size());
    last_selected_rows_ = written;
    last_padded_rows_ = n_rows_padded;
    return written;
}

std::uint32_t KvPagedPool::build_gpu_sparse_inputs(std::int32_t seq_id,
                                                   float * slot_mask_out,
                                                   std::uint32_t total_pages_cap,
                                                   std::int32_t * fixed_pad_rows_out,
                                                   std::uint32_t n_nonmid_rows,
                                                   bool sanitize_neg_to_safe) const {
    std::lock_guard<std::mutex> lock(mu_);
    constexpr float kMaskedScore = -1.0e9f;
    if (slot_mask_out && total_pages_cap > 0) {
        std::fill(slot_mask_out, slot_mask_out + total_pages_cap, kMaskedScore);
    }
    auto it = seq_pages_.find(seq_id);
    if (it == seq_pages_.end() || it->second.empty()) {
        if (fixed_pad_rows_out && n_nonmid_rows > 0) {
            const std::int32_t pad_val = sanitize_neg_to_safe ? 0 : -1;
            std::fill(fixed_pad_rows_out, fixed_pad_rows_out + n_nonmid_rows, pad_val);
        }
        return 0;
    }

    const auto & pages = it->second;
    std::vector<std::size_t> pinned, middle;
    partition_pages_for_sparse(pages, cfg_.page_tokens, cfg_.sink_pages, cfg_.recent_pages, pinned, middle);

    if (slot_mask_out && total_pages_cap > 0) {
        for (std::size_t idx : middle) {
            const std::uint32_t slot = pages[idx].phys_slot;
            if (slot < total_pages_cap) {
                slot_mask_out[slot] = 0.0f;
            }
        }
    }

    std::vector<std::pair<std::int32_t, std::int32_t>> pos_cell;
    pos_cell.reserve(n_nonmid_rows);
    for (std::size_t idx : pinned) {
        const auto & p = pages[idx];
        for (std::size_t k = 0; k < p.cells.size(); ++k) {
            pos_cell.emplace_back(p.positions[k], p.cells[k]);
        }
    }
    std::sort(pos_cell.begin(), pos_cell.end(),
              [](const auto & a, const auto & b) {
                  return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
              });

    std::unordered_set<std::int32_t> seen;
    seen.reserve(pos_cell.size() + 1);
    std::uint32_t n_pinned_written = 0;
    for (const auto & [pos, cell] : pos_cell) {
        (void) pos;
        if (!seen.insert(cell).second) {
            continue;
        }
        if (fixed_pad_rows_out && n_pinned_written < n_nonmid_rows) {
            fixed_pad_rows_out[n_pinned_written] = cell;
        }
        ++n_pinned_written;
    }

    const std::uint32_t k_mid = static_cast<std::uint32_t>(std::min<std::size_t>(middle.size(), cfg_.topk_pages));
    const std::uint32_t n_mid_rows = k_mid * cfg_.page_tokens;
    const std::uint32_t n_valid = std::min<std::uint32_t>(n_mid_rows + n_pinned_written, cfg_.kv_size);

    if (fixed_pad_rows_out && n_nonmid_rows > 0) {
        std::int32_t safe_row = 0;
        if (n_pinned_written > 0) {
            safe_row = fixed_pad_rows_out[0];
        } else if (!middle.empty() && !pages[middle[0]].cells.empty()) {
            safe_row = pages[middle[0]].cells[0];
        }
        const std::int32_t pad_val = sanitize_neg_to_safe ? safe_row : -1;
        for (std::uint32_t i = n_pinned_written; i < n_nonmid_rows; ++i) {
            fixed_pad_rows_out[i] = pad_val;
        }
    }

    last_selected_pages_ = static_cast<std::uint32_t>(pinned.size() + k_mid);
    last_selected_rows_ = n_valid;
    last_padded_rows_ = n_mid_rows + n_nonmid_rows;
    return n_valid;
}

bool KvPagedPool::has_pending_cold_demotions(std::int32_t seq_id) const noexcept {
    if (cfg_.b3_cold_dtype == KvB3ColdDtype::off) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    auto it = seq_pages_.find(seq_id);
    if (it == seq_pages_.end()) {
        return false;
    }
    std::vector<std::size_t> pinned, middle;
    partition_pages_for_sparse(it->second, cfg_.page_tokens, cfg_.sink_pages, cfg_.recent_pages, pinned, middle);
    for (std::size_t idx : middle) {
        const auto & p = it->second[idx];
        if (!p.is_cold && p.sealed && p.n_valid_tokens == cfg_.page_tokens &&
            p.role_tags == kKvPageTagBase && p.in_flight_refs == 0) {
            return true;
        }
    }
    return false;
}

std::vector<KvPendingColdDemotion> KvPagedPool::begin_cold_demotions(std::int32_t seq_id) {
    std::vector<KvPendingColdDemotion> out;
    if (cfg_.b3_cold_dtype == KvB3ColdDtype::off) {
        return out;
    }
    std::lock_guard<std::mutex> lock(mu_);
    auto it = seq_pages_.find(seq_id);
    if (it == seq_pages_.end()) {
        return out;
    }
    std::vector<std::size_t> pinned, middle;
    partition_pages_for_sparse(it->second, cfg_.page_tokens, cfg_.sink_pages, cfg_.recent_pages, pinned, middle);
    for (std::size_t idx : middle) {
        const auto & p = it->second[idx];
        if (p.is_cold || !p.sealed || p.n_valid_tokens != cfg_.page_tokens ||
            p.role_tags != kKvPageTagBase || p.in_flight_refs != 0) {
            continue;
        }
        auto cold_opt = alloc_cold_slot_locked();
        if (!cold_opt.has_value()) {
            break;
        }
        KvPendingColdDemotion dem;
        dem.page_id = p.page_id;
        dem.hot_slot = p.phys_slot;
        dem.hot_slot_epoch = p.slot_epoch;
        dem.cold_slot = *cold_opt;
        dem.cold_slot_epoch = cold_slot_epochs_[*cold_opt];
        dem.repr_version = p.repr_version;
        dem.n_valid_tokens = p.n_valid_tokens;
        out.push_back(dem);
    }
    return out;
}

bool KvPagedPool::commit_cold_demotion(std::int32_t seq_id,
                                       const KvPendingColdDemotion & dem,
                                       std::uint32_t cold_storage_dtype,
                                       std::uint32_t & freed_hot_slot_out) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = seq_pages_.find(seq_id);
    if (it == seq_pages_.end()) {
        free_cold_slot_locked(dem.cold_slot, /*record_reclaim=*/false);
        return false;
    }
    for (auto & p : it->second) {
        if (p.page_id == dem.page_id) {
            if (p.is_cold || p.phys_slot != dem.hot_slot || p.slot_epoch != dem.hot_slot_epoch ||
                p.repr_version != dem.repr_version || !p.sealed) {
                free_cold_slot_locked(dem.cold_slot, /*record_reclaim=*/false);
                return false;
            }
            p.is_cold = true;
            p.phys_slot = dem.cold_slot;
            p.slot_epoch = dem.cold_slot_epoch;
            p.storage_dtype = cold_storage_dtype;
            for (std::size_t k = 0; k < p.cells.size(); ++k) {
                p.cells[k] = static_cast<std::int32_t>(dem.cold_slot * cfg_.page_tokens + k);
            }
            auto sit = page_summaries_.find(p.page_id);
            if (sit != page_summaries_.end()) {
                for (auto & [_, sum] : sit->second) {
                    sum.slot_epoch = dem.cold_slot_epoch;
                }
            }
            free_phys_slot_locked(dem.hot_slot);
            freed_hot_slot_out = dem.hot_slot;
            cold_demotions_total_ += 1;
            return true;
        }
    }
    free_cold_slot_locked(dem.cold_slot, /*record_reclaim=*/false);
    return false;
}

void KvPagedPool::abort_cold_demotion(const KvPendingColdDemotion & dem) {
    std::lock_guard<std::mutex> lock(mu_);
    free_cold_slot_locked(dem.cold_slot, /*record_reclaim=*/false);
}

void KvPagedPool::padded_mixed_rows_for_ubatch(std::int32_t seq_id,
                                               std::uint32_t ubatch_n_tokens,
                                               std::uint32_t & out_cold_rows,
                                               std::uint32_t & out_hot_rows,
                                               std::uint32_t & out_cold_pinned_rows) const noexcept {
    out_cold_rows = 0;
    out_hot_rows = 256u;
    out_cold_pinned_rows = 0;

    std::lock_guard<std::mutex> lock(mu_);
    auto it = seq_pages_.find(seq_id);
    if (it == seq_pages_.end()) {
        return;
    }
    const auto & pages = it->second;

    // Check sparse mode inline while holding mu_ (P1-2: zero heap allocations)
    if (cfg_.sparse_enabled && ubatch_n_tokens == 1) {
        const auto cnt = count_pages_for_sparse(pages, cfg_.page_tokens, cfg_.sink_pages, cfg_.recent_pages);
        if (cnt.total_cells > cfg_.bypass_tokens && cnt.middle_cold_pages > cfg_.topk_pages) {
            const std::uint32_t n_cold_pinned = cnt.pinned_cold_tokens;
            const std::uint32_t n_hot_pinned  = cnt.pinned_hot_tokens + cnt.middle_hot_tokens;
            const std::uint32_t n_mid_rows = cfg_.topk_pages * cfg_.page_tokens;
            out_cold_pinned_rows = n_cold_pinned;
            out_cold_rows = n_mid_rows + n_cold_pinned;
            const std::uint32_t n_valid = out_cold_rows + n_hot_pinned;
            const std::uint32_t n_total = std::min<std::uint32_t>(
                std::max<std::uint32_t>(256u, pad_up_u32(n_valid, 256u)), cfg_.kv_size);
            out_hot_rows = (n_total > out_cold_rows) ? (n_total - out_cold_rows) : 0u;
            return;
        }
    }

    // Dense / Bypass mixed Hot + Cold layout
    std::uint32_t n_cold = 0;
    std::uint32_t n_hot = 0;
    for (const auto & p : pages) {
        if (p.is_cold) {
            n_cold += p.n_valid_tokens;
        } else {
            n_hot += p.n_valid_tokens;
        }
    }
    // Cap cold row padding so it never encroaches on hot rows near kv_size (P1-2 review fix).
    const std::uint32_t max_cold_for_hot = (cfg_.kv_size > n_hot) ? (cfg_.kv_size - n_hot) : 0u;
    const std::uint32_t cold_cap = std::min<std::uint32_t>(cfg_.kv_size, std::max<std::uint32_t>(n_cold, max_cold_for_hot));
    out_cold_rows = (n_cold == 0) ? 0u : std::min<std::uint32_t>(pad_up_u32(n_cold, 256u), cold_cap);
    const std::uint32_t n_total = std::min<std::uint32_t>(
        std::max<std::uint32_t>(256u, pad_up_u32(out_cold_rows + n_hot, 256u)), cfg_.kv_size);
    out_hot_rows = (n_total > out_cold_rows) ? (n_total - out_cold_rows) : 0u;
}

void KvPagedPool::build_mixed_dense_tables(std::int32_t seq_id,
                                           std::int32_t * cold_rows_out,
                                           std::int32_t * cold_pos_out,
                                           std::uint32_t n_cold_padded,
                                           std::uint32_t & n_cold_valid_out,
                                           std::int32_t * hot_rows_out,
                                           std::int32_t * hot_pos_out,
                                           std::uint32_t n_hot_padded,
                                           std::uint32_t & n_hot_valid_out) const {
    std::lock_guard<std::mutex> lock(mu_);
    n_cold_valid_out = 0;
    n_hot_valid_out = 0;

    auto & cold_pc = scratch_pc_a_;
    auto & hot_pc  = scratch_pc_b_;
    cold_pc.clear();
    hot_pc.clear();
    std::uint32_t sel_pages = 0;

    auto it = seq_pages_.find(seq_id);
    if (it != seq_pages_.end()) {
        for (const auto & p : it->second) {
            if (p.n_valid_tokens == 0) {
                continue;
            }
            ++sel_pages;
            auto & dst_vec = p.is_cold ? cold_pc : hot_pc;
            for (std::size_t k = 0; k < p.cells.size(); ++k) {
                dst_vec.emplace_back(p.positions[k], p.cells[k]);
            }
        }
    }

    CellEpochDeduper dedup{scratch_cell_epoch_, scratch_cell_stamp_, scratch_cell_overflow_seen_};
    auto emit_sorted = [&](std::vector<std::pair<std::int32_t, std::int32_t>> & pc,
                           std::int32_t * rows_out,
                           std::int32_t * pos_out,
                           std::uint32_t n_padded,
                           std::uint32_t & n_valid_out) {
        std::sort(pc.begin(), pc.end(),
                  [](const auto & a, const auto & b) {
                      return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
                  });
        dedup.reset(cfg_.kv_size);
        std::uint32_t w = 0;
        for (const auto & [pos, cell] : pc) {
            if (w >= n_padded) {
                break;
            }
            if (!dedup.insert(cell)) {
                continue;
            }
            if (rows_out) rows_out[w] = cell;
            if (pos_out)  pos_out[w] = pos;
            ++w;
        }
        const std::int32_t safe_row = (w > 0 && rows_out) ? rows_out[0] : 0;
        for (std::uint32_t i = w; i < n_padded; ++i) {
            if (rows_out) rows_out[i] = safe_row;
            if (pos_out)  pos_out[i] = -1;
        }
        n_valid_out = w;
    };

    emit_sorted(cold_pc, cold_rows_out, cold_pos_out, n_cold_padded, n_cold_valid_out);
    emit_sorted(hot_pc, hot_rows_out, hot_pos_out, n_hot_padded, n_hot_valid_out);

    last_selected_pages_ = sel_pages;
    last_selected_rows_ = n_cold_valid_out + n_hot_valid_out;
    last_padded_rows_ = n_cold_padded + n_hot_padded;
}

std::uint32_t KvPagedPool::build_gpu_sparse_inputs_mixed(std::int32_t seq_id,
                                                         float * slot_mask_out,
                                                         std::uint32_t total_pages_cap,
                                                         std::int32_t * cold_pinned_rows_out,
                                                         std::uint32_t n_cold_pinned_cap,
                                                         std::int32_t * hot_fixed_pad_rows_out,
                                                         std::uint32_t n_hot_rows) const {
    std::lock_guard<std::mutex> lock(mu_);
    constexpr float kMaskedScore = -1.0e9f;
    if (slot_mask_out && total_pages_cap > 0) {
        std::fill(slot_mask_out, slot_mask_out + total_pages_cap, kMaskedScore);
    }
    auto it = seq_pages_.find(seq_id);
    if (it == seq_pages_.end() || it->second.empty()) {
        if (cold_pinned_rows_out && n_cold_pinned_cap > 0) {
            std::fill(cold_pinned_rows_out, cold_pinned_rows_out + n_cold_pinned_cap, 0);
        }
        if (hot_fixed_pad_rows_out && n_hot_rows > 0) {
            std::fill(hot_fixed_pad_rows_out, hot_fixed_pad_rows_out + n_hot_rows, 0);
        }
        return 0;
    }

    const auto & pages = it->second;
    auto & pinned = scratch_pinned_;
    auto & middle = scratch_middle_;
    partition_pages_for_sparse(pages, cfg_.page_tokens, cfg_.sink_pages, cfg_.recent_pages, pinned, middle);

    auto & cold_pinned_pc = scratch_pc_a_;
    auto & hot_pinned_pc  = scratch_pc_b_;
    cold_pinned_pc.clear();
    hot_pinned_pc.clear();
    std::size_t n_cold_middle = 0;

    for (std::size_t idx : middle) {
        const auto & p = pages[idx];
        if (p.is_cold) {
            if (slot_mask_out && p.phys_slot < total_pages_cap) {
                slot_mask_out[p.phys_slot] = 0.0f;
            }
            ++n_cold_middle;
        } else {
            for (std::size_t k = 0; k < p.cells.size(); ++k) {
                hot_pinned_pc.emplace_back(p.positions[k], p.cells[k]);
            }
        }
    }
    for (std::size_t idx : pinned) {
        const auto & p = pages[idx];
        auto & dst_vec = p.is_cold ? cold_pinned_pc : hot_pinned_pc;
        for (std::size_t k = 0; k < p.cells.size(); ++k) {
            dst_vec.emplace_back(p.positions[k], p.cells[k]);
        }
    }

    CellEpochDeduper dedup{scratch_cell_epoch_, scratch_cell_stamp_, scratch_cell_overflow_seen_};
    auto emit_cells = [&](std::vector<std::pair<std::int32_t, std::int32_t>> & pc,
                          std::int32_t * out,
                          std::uint32_t cap) -> std::uint32_t {
        std::sort(pc.begin(), pc.end(),
                  [](const auto & a, const auto & b) {
                      return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
                  });
        dedup.reset(cfg_.kv_size);
        std::uint32_t w = 0;
        for (const auto & [pos, cell] : pc) {
            (void) pos;
            if (!dedup.insert(cell)) continue;
            if (out && w < cap) out[w] = cell;
            ++w;
        }
        const std::int32_t safe_row = (w > 0 && out && cap > 0) ? out[0] : 0;
        if (out) {
            for (std::uint32_t i = w; i < cap; ++i) out[i] = safe_row;
        }
        return w;
    };

    const std::uint32_t n_cold_pinned = emit_cells(cold_pinned_pc, cold_pinned_rows_out, n_cold_pinned_cap);
    const std::uint32_t n_hot_pinned  = emit_cells(hot_pinned_pc, hot_fixed_pad_rows_out, n_hot_rows);
    const std::uint32_t k_mid = static_cast<std::uint32_t>(std::min<std::size_t>(n_cold_middle, cfg_.topk_pages));
    const std::uint32_t n_mid_rows = k_mid * cfg_.page_tokens;
    const std::uint32_t n_valid = std::min<std::uint32_t>(n_mid_rows + n_cold_pinned + n_hot_pinned, cfg_.kv_size);

    last_selected_pages_ = static_cast<std::uint32_t>(pinned.size() + k_mid);
    last_selected_rows_ = n_valid;
    last_padded_rows_ = n_mid_rows + n_cold_pinned_cap + n_hot_rows;
    return n_valid;
}

KvPagedPool::LayerSelectorCtx * KvPagedPool::layer_selector_ctx(std::int32_t il,
                                                                std::int32_t seq_id,
                                                                float kq_scale,
                                                                bool sanitize_neg_to_safe) {
    std::lock_guard<std::mutex> lock(mu_);
    auto & ptr = selector_ctxs_[il];
    if (!ptr) {
        ptr = std::make_unique<LayerSelectorCtx>();
    }
    ptr->pool = this;
    ptr->il = il;
    ptr->seq_id = seq_id;
    ptr->kq_scale = kq_scale;
    ptr->sanitize_neg_to_safe = sanitize_neg_to_safe;
    return ptr.get();
}

void KvPagedPool::record_step_mode(bool sparse_step) noexcept {
    record_step_mode(0, sparse_step);
}

void KvPagedPool::record_step_mode(std::int32_t seq_id, bool sparse_step) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    last_step_sparse_ = sparse_step;
    if (sparse_step) {
        seq_entered_sparse_.insert(seq_id);
        entered_sparse_ = true;
        sparse_decode_steps_ += 1;
    }
}

std::uint32_t KvPagedPool::build_compact_row_table(std::int32_t seq_id,
                                                   std::int32_t * out_rows,
                                                   std::uint32_t n_rows_padded) const {
    std::lock_guard<std::mutex> lock(mu_);
    if (!out_rows || n_rows_padded == 0) {
        return 0;
    }
    auto & pos_cell = scratch_pc_a_; // (pos, phys_cell)
    pos_cell.clear();
    std::uint32_t sel_pages = 0;
    auto it = seq_pages_.find(seq_id);
    if (it != seq_pages_.end()) {
        for (const auto & p : it->second) {
            if (p.n_valid_tokens == 0) {
                continue;
            }
            ++sel_pages;
            for (std::size_t k = 0; k < p.cells.size(); ++k) {
                pos_cell.emplace_back(p.positions[k], p.cells[k]);
            }
        }
    }
    std::sort(pos_cell.begin(), pos_cell.end(),
              [](const auto & a, const auto & b) {
                  return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
              });

    CellEpochDeduper dedup{scratch_cell_epoch_, scratch_cell_stamp_, scratch_cell_overflow_seen_};
    dedup.reset(cfg_.kv_size);
    std::uint32_t written = 0;
    for (const auto & [pos, cell] : pos_cell) {
        (void) pos;
        if (written >= n_rows_padded) {
            break;
        }
        if (!dedup.insert(cell)) {
            continue;
        }
        out_rows[written++] = cell;
    }
    for (std::uint32_t i = written; i < n_rows_padded; ++i) {
        out_rows[i] = -1;
    }

    last_selected_pages_ = sel_pages;
    last_selected_rows_ = written;
    last_padded_rows_ = n_rows_padded;
    return written;
}

void KvPagedPool::retire_base_page_locked(KvPageDescriptor && p) {
    page_summaries_.erase(p.page_id);
    if (auto psit = seq_pending_summary_ids_.find(p.seq_id); psit != seq_pending_summary_ids_.end()) {
        psit->second.erase(p.page_id);
        if (psit->second.empty()) {
            seq_pending_summary_ids_.erase(psit);
        }
    }
    if ((p.role_tags & kKvPageTagBase) != 0u) {
        p.role_tags &= ~kKvPageTagBase;
        if (p.refcount > 0) {
            p.refcount -= 1;
        }
    }
    p.role_tags &= ~kKvPageTagTailWritable;
    if (p.role_tags == kKvPageTagNone && p.refcount == 0 && p.in_flight_refs == 0) {
        free_page_slot_locked(p);
    } else {
        const std::uint64_t pid = p.page_id;
        deferred_reclaim_.insert_or_assign(pid, std::move(p));
    }
}

KvPageDescriptor * KvPagedPool::find_page_locked(std::int32_t seq_id,
                                                 std::uint64_t page_id,
                                                 bool & in_deferred) {
    in_deferred = false;
    auto sit = seq_pages_.find(seq_id);
    if (sit != seq_pages_.end()) {
        for (auto & p : sit->second) {
            if (p.page_id == page_id) {
                return &p;
            }
        }
    }
    auto dit = deferred_reclaim_.find(page_id);
    if (dit != deferred_reclaim_.end() && (seq_id < 0 || dit->second.seq_id == seq_id)) {
        in_deferred = true;
        return &dit->second;
    }
    return nullptr;
}

bool KvPagedPool::attach_role_tag(std::int32_t seq_id, std::uint64_t page_id, KvPageRoleTag tag) {
    if (tag == kKvPageTagNone || tag == kKvPageTagTailWritable) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    bool in_deferred = false;
    KvPageDescriptor * p = find_page_locked(seq_id, page_id, in_deferred);
    if (!p) {
        return false;
    }
    if ((p->role_tags & static_cast<std::uint32_t>(tag)) == 0u) {
        p->role_tags |= static_cast<std::uint32_t>(tag);
        p->refcount += 1;
    }
    return true;
}

bool KvPagedPool::detach_role_tag(std::int32_t seq_id, std::uint64_t page_id, KvPageRoleTag tag) {
    if (tag == kKvPageTagNone) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    bool in_deferred = false;
    KvPageDescriptor * p = find_page_locked(seq_id, page_id, in_deferred);
    if (!p) {
        return false;
    }
    if ((p->role_tags & static_cast<std::uint32_t>(tag)) != 0u) {
        p->role_tags &= ~static_cast<std::uint32_t>(tag);
        if (tag != kKvPageTagTailWritable && p->refcount > 0) {
            p->refcount -= 1;
        }
    }
    if (in_deferred && p->role_tags == kKvPageTagNone && p->refcount == 0 && p->in_flight_refs == 0) {
        const KvPageDescriptor copy_meta = *p;
        deferred_reclaim_.erase(page_id);
        free_page_slot_locked(copy_meta);
    }
    return true;
}

bool KvPagedPool::acquire_in_flight(std::int32_t seq_id, std::uint64_t page_id) {
    std::lock_guard<std::mutex> lock(mu_);
    bool in_deferred = false;
    KvPageDescriptor * p = find_page_locked(seq_id, page_id, in_deferred);
    if (!p) {
        return false;
    }
    p->in_flight_refs += 1;
    return true;
}

void KvPagedPool::release_in_flight(std::int32_t seq_id, std::uint64_t page_id) {
    std::lock_guard<std::mutex> lock(mu_);
    bool in_deferred = false;
    KvPageDescriptor * p = find_page_locked(seq_id, page_id, in_deferred);
    if (!p) {
        return;
    }
    if (p->in_flight_refs > 0) {
        p->in_flight_refs -= 1;
    }
    if (in_deferred && p->role_tags == kKvPageTagNone && p->refcount == 0 && p->in_flight_refs == 0) {
        const KvPageDescriptor copy_meta = *p;
        deferred_reclaim_.erase(page_id);
        free_page_slot_locked(copy_meta);
    }
}

std::size_t KvPagedPool::deferred_reclaim_count() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return deferred_reclaim_.size();
}

std::size_t KvPagedPool::free_page_count() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return free_slots_.size();
}

bool KvPagedPool::has_entered_sparse() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return entered_sparse_;
}

bool KvPagedPool::has_seq_entered_sparse(std::int32_t seq_id) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return seq_entered_sparse_.count(seq_id) != 0;
}

void KvPagedPool::mark_entered_sparse() noexcept {
    mark_seq_entered_sparse(0);
}

void KvPagedPool::mark_seq_entered_sparse(std::int32_t seq_id) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    seq_entered_sparse_.insert(seq_id);
    entered_sparse_ = true;
}

bool KvPagedPool::rebuild_seq_from_snapshot(std::int32_t seq_id,
                                            const std::vector<std::int32_t> & sorted_positions,
                                            std::uint32_t cold_storage_dtype,
                                            std::vector<KvPageDescriptor> & out_pages) {
    std::lock_guard<std::mutex> lock(mu_);
    out_pages.clear();
    if (seq_id < 0 || static_cast<std::uint32_t>(seq_id) >= cfg_.n_seq_max) {
        return false;
    }
    const std::size_t n_tokens = sorted_positions.size();
    const std::size_t max_tokens = static_cast<std::size_t>(total_pages_) * cfg_.page_tokens;
    if (n_tokens > max_tokens) {
        return false;
    }
    // Retire existing pages of seq_id first so its own slots are available for rebuild.
    if (auto it = seq_pages_.find(seq_id); it != seq_pages_.end()) {
        for (auto & p : it->second) {
            retire_base_page_locked(std::move(p));
        }
        seq_pages_.erase(it);
    }
    seq_pending_summary_ids_.erase(seq_id);
    seq_entered_sparse_.erase(seq_id);
    entered_sparse_ = !seq_entered_sparse_.empty();

    if (n_tokens == 0) {
        return true;
    }

    const std::uint32_t pt = cfg_.page_tokens;
    const std::uint32_t n_pages = static_cast<std::uint32_t>((n_tokens + pt - 1u) / pt);
    const bool cold_enabled = (cfg_.b3_cold_dtype != KvB3ColdDtype::off);

    std::vector<bool> page_is_cold(n_pages, false);
    if (cold_enabled) {
        // Keep sink + recent/tail pages hot; place full middle pages in cold pool.
        const std::uint32_t sink = cfg_.sink_pages;
        const std::uint32_t tail_keep = cfg_.recent_pages + 1u;
        for (std::uint32_t pi = 0; pi < n_pages; ++pi) {
            const std::size_t beg = static_cast<std::size_t>(pi) * pt;
            const std::size_t len = std::min<std::size_t>(pt, n_tokens - beg);
            const bool is_full = (len == pt);
            const bool is_sink = (pi < sink);
            const bool is_recent = (pi + tail_keep >= n_pages);
            if (is_full && !is_sink && !is_recent) {
                page_is_cold[pi] = true;
            }
        }
        // If hot slots are tight (e.g. concurrent seqs), demote additional full pages
        // (preserving at least the partial tail page if any) so snapshot restore succeeds.
        auto count_hot = [&]() -> std::size_t {
            std::size_t h = 0;
            for (bool c : page_is_cold) if (!c) ++h;
            return h;
        };
        if (count_hot() > free_slots_.size()) {
            for (std::uint32_t pi = n_pages; pi-- > 0 && count_hot() > free_slots_.size();) {
                if (page_is_cold[pi]) continue;
                const std::size_t beg = static_cast<std::size_t>(pi) * pt;
                const std::size_t len = std::min<std::size_t>(pt, n_tokens - beg);
                if (len == pt) {
                    page_is_cold[pi] = true;
                }
            }
        }
    }

    std::size_t need_hot = 0;
    std::size_t need_cold = 0;
    for (bool c : page_is_cold) {
        if (c) ++need_cold; else ++need_hot;
    }
    if (need_hot > free_slots_.size() || need_cold > cold_free_slots_.size()) {
        return false;
    }

    std::vector<KvPageDescriptor> built;
    built.reserve(n_pages);
    for (std::uint32_t pi = 0; pi < n_pages; ++pi) {
        const std::size_t beg = static_cast<std::size_t>(pi) * pt;
        const std::size_t len = std::min<std::size_t>(pt, n_tokens - beg);
        const bool is_cold = page_is_cold[pi];
        const auto slot_opt = is_cold ? alloc_cold_slot_locked() : alloc_phys_slot_locked();
        if (!slot_opt.has_value()) {
            for (auto & bp : built) {
                retire_base_page_locked(std::move(bp));
            }
            return false;
        }
        const std::uint32_t slot = *slot_opt;
        KvPageDescriptor p;
        p.page_id = next_page_id_++;
        p.seq_id = seq_id;
        p.logical_page_idx = pi;
        p.phys_slot = slot;
        p.slot_epoch = is_cold ? cold_slot_epochs_[slot] : slot_epochs_[slot];
        p.is_cold = is_cold;
        p.sealed = is_cold || (pi + 1u < n_pages) || (len == pt);
        p.storage_dtype = is_cold ? cold_storage_dtype : cfg_.storage_dtype;
        p.role_tags = kKvPageTagBase | ((!is_cold && !p.sealed) ? kKvPageTagTailWritable : 0u);
        p.n_valid_tokens = static_cast<std::uint32_t>(len);
        p.cells.resize(len);
        p.positions.resize(len);
        p.pos_min = sorted_positions[beg];
        p.pos_max = sorted_positions[beg];
        for (std::size_t k = 0; k < len; ++k) {
            p.cells[k] = static_cast<std::int32_t>(slot * pt + k);
            const std::int32_t pos = sorted_positions[beg + k];
            p.positions[k] = pos;
            if (pos < p.pos_min) p.pos_min = pos;
            if (pos > p.pos_max) p.pos_max = pos;
        }
        if (p.sealed && p.n_valid_tokens == pt) {
            seq_pending_summary_ids_[seq_id].insert(p.page_id);
        }
        built.push_back(std::move(p));
    }

    seq_epochs_[seq_id] = ctx_epoch_;
    out_pages = built;
    seq_pages_[seq_id] = std::move(built);
    return true;
}

std::vector<KvPageDescriptor> KvPagedPool::snapshot_pages(std::int32_t seq_id) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = seq_pages_.find(seq_id);
    if (it == seq_pages_.end()) {
        return {};
    }
    return it->second;
}

KvPagedPool::StateSnapshot KvPagedPool::snapshot_state() const {
    std::lock_guard<std::mutex> lock(mu_);
    StateSnapshot snap;
    snap.ctx_epoch = ctx_epoch_;
    snap.next_page_id = next_page_id_;
    snap.slot_epochs = slot_epochs_;
    snap.free_slots = free_slots_;
    snap.cold_slot_epochs = cold_slot_epochs_;
    snap.cold_free_slots = cold_free_slots_;
    snap.seq_pages = seq_pages_;
    snap.seq_epochs = seq_epochs_;
    snap.seq_pending_summary_ids = seq_pending_summary_ids_;
    snap.entered_sparse = entered_sparse_;
    snap.seq_entered_sparse = seq_entered_sparse_;
    return snap;
}

void KvPagedPool::restore_state(const StateSnapshot & snap) {
    std::lock_guard<std::mutex> lock(mu_);
    ctx_epoch_ = snap.ctx_epoch;
    next_page_id_ = snap.next_page_id;
    slot_epochs_ = snap.slot_epochs;
    free_slots_ = snap.free_slots;
    cold_slot_epochs_ = snap.cold_slot_epochs;
    cold_free_slots_ = snap.cold_free_slots;
    seq_pages_ = snap.seq_pages;
    seq_epochs_ = snap.seq_epochs;
    seq_pending_summary_ids_ = snap.seq_pending_summary_ids;
    entered_sparse_ = snap.entered_sparse;
    seq_entered_sparse_ = snap.seq_entered_sparse;
    deferred_reclaim_.clear();
}

void KvPagedPool::begin_prepare_undo(PrepareUndoLog & log) {
    std::lock_guard<std::mutex> lock(mu_);
    log.entries.clear();
    log.active = true;
    active_prepare_undo_ = &log;
}

void KvPagedPool::rollback_prepare_undo(PrepareUndoLog & log) {
    std::lock_guard<std::mutex> lock(mu_);
    if (active_prepare_undo_ == &log) {
        active_prepare_undo_ = nullptr;
    }
    if (!log.active) {
        return;
    }
    for (auto eit = log.entries.rbegin(); eit != log.entries.rend(); ++eit) {
        const auto & e = *eit;
        if (!e.added_pending_summary_ids.empty()) {
            if (auto psit = seq_pending_summary_ids_.find(e.seq_id); psit != seq_pending_summary_ids_.end()) {
                for (std::uint64_t pid : e.added_pending_summary_ids) {
                    psit->second.erase(pid);
                }
                if (psit->second.empty()) {
                    seq_pending_summary_ids_.erase(psit);
                }
            }
        }
        if (!e.seq_pages_existed) {
            seq_pages_.erase(e.seq_id);
        } else if (auto pit = seq_pages_.find(e.seq_id); pit != seq_pages_.end()) {
            auto & pages = pit->second;
            pages.resize(e.prev_num_pages);
            if (e.had_mutable_tail && !pages.empty()) {
                auto & tail = pages.back();
                tail.cells.resize(e.prev_tail_n_valid);
                tail.positions.resize(e.prev_tail_n_valid);
                tail.n_valid_tokens = e.prev_tail_n_valid;
                tail.pos_min = e.prev_tail_pos_min;
                tail.pos_max = e.prev_tail_pos_max;
                tail.role_tags = e.prev_tail_role_tags;
                tail.sealed = e.prev_tail_sealed;
            }
        }
        for (auto sit = e.alloc_slots.rbegin(); sit != e.alloc_slots.rend(); ++sit) {
            const std::uint32_t slot = *sit;
            if (slot < slot_epochs_.size()) {
                slot_epochs_[slot] -= 1ULL;
                free_slots_.push_back(slot);
            }
        }
        if (!e.seq_epoch_existed) {
            seq_epochs_.erase(e.seq_id);
        } else {
            seq_epochs_[e.seq_id] = e.prev_seq_epoch;
        }
        next_page_id_ = e.prev_next_page_id;
    }
    log.entries.clear();
    log.active = false;
}

KvPagedPoolStats KvPagedPool::stats() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    KvPagedPoolStats st;
    st.page_tokens = cfg_.page_tokens;
    st.total_pages = total_pages_;
    st.b3_cold_dtype = cfg_.b3_cold_dtype;
    st.hot_pages_capacity = hot_pages_;
    for (const auto & [_, pages] : seq_pages_) {
        for (const auto & p : pages) {
            ++st.active_pages;
            if (p.sealed) {
                ++st.sealed_pages;
            } else {
                ++st.writable_tail_pages;
            }
            if (p.is_cold) {
                ++st.cold_pages_active;
            } else {
                ++st.hot_pages_active;
            }
        }
    }
    st.selected_pages_last = last_selected_pages_;
    st.selected_rows_last = last_selected_rows_;
    st.padded_rows_last = last_padded_rows_;
    st.scratch_est_bytes = cfg_.scratch_est_bytes;
    st.bypass_tokens = cfg_.bypass_tokens;
    st.in_bypass_mode = !last_step_sparse_;
    st.entered_sparse = entered_sparse_;
    st.exec_mode = cfg_.exec_mode;
    st.sparse_enabled = cfg_.sparse_enabled;
    st.topk_pages = cfg_.topk_pages;
    st.sink_pages = cfg_.sink_pages;
    st.recent_pages = cfg_.recent_pages;
    st.sparse_decode_steps = sparse_decode_steps_;
    st.summaries_built_total = summaries_built_total_;
    st.cold_demotions_total = cold_demotions_total_;
    return st;
}

void KvPagedPool::set_resolved_exec_mode(KvB2ExecMode mode) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    cfg_.exec_mode = mode;
}

ScopedB2PagedConfig::ScopedB2PagedConfig(const KvPagedPoolConfig * cfg) noexcept
    : previous_(tls_b2_paged_config) {
    tls_b2_paged_config = cfg;
}

ScopedB2PagedConfig::~ScopedB2PagedConfig() noexcept {
    tls_b2_paged_config = previous_;
}

const KvPagedPoolConfig * active_b2_paged_config() noexcept {
    return tls_b2_paged_config;
}

} // namespace ppr
