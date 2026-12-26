// HeteroExperts Elastic KV tail L2 expert cache and dynamic yield/reclaim lifecycle.
#include "llama_hetero_internal.hpp"

namespace ppr {
using namespace hetero_detail;

int HeteroExperts::find_device_index_for_ggml_device(ggml_backend_dev_t dev) const noexcept {
    if (!dev) {
        return -1;
    }
    for (const auto & ds : devices_) {
        if (ds.gpu_backend && ggml_backend_get_device(ds.gpu_backend) == dev) {
            return ds.device_index;
        }
    }
    return -1;
}

bool HeteroExperts::attach_elastic_kv_tail(const std::vector<ElasticKvTensorDesc> & tensors,
                                           bool v_trans,
                                           std::uint32_t n_stream) {
    detach_elastic_kv_tail();
    if (!finalized_ || !source_ || config_.elastic_kv.mode == ElasticKvBorrowMode::off) {
        return false;
    }
    const std::size_t n_phys = source_->layers();
    l2_layer_slots_.assign(n_phys, {});
    for (std::size_t il = 0; il < n_phys; ++il) {
        if (source_->is_moe_layer(il)) {
            l2_layer_slots_[il].assign(source_->layer_experts(il), kMissing);
        }
    }

    elastic_kv_any_active_ = false;
    elastic_kv_global_n_ctx_ = 0;

    for (auto & ds : devices_) {
        const bool has_paged = !ds.paged_layers.empty();
        // v0.6.5 Step 2: Allow paged low-memory UMA GPUs (e.g. 16 GiB Apple M2 running 30B MoE)
        // to lend idle KV tail rows as L2 expert cache; all-resident UMA/dGPUs (e.g. 128 GiB 8060S)
        // still bypass cleanly via !has_paged.
        const bool is_all_resident = !has_paged;

        // Compute component-wise max expert slot geometry across ALL paged classes on this device
        // so every paged class (e.g. Q6_K + Q4_K mixed down_proj classes on Qwen3-30B) shares the L2 pool!
        ElasticExpertSlotGeom geom{};
        geom.device_index = ds.device_index;
        geom.role_align = 256;
        std::size_t zero_cid = kMissing;
        std::size_t zero_role = 0;
        std::size_t zero_max_bytes = 0;
        bool has_any_valid_class = false;
        for (std::size_t cid = 0; cid < ds.classes.size(); ++cid) {
            const auto & cls = ds.classes[cid];
            if (cls.slots == 0 || cls.stride == 0) {
                continue;
            }
            bool used_by_paged = false;
            for (const std::size_t il : ds.paged_layers) {
                if (il < ds.pool_plan.layers.size() && ds.pool_plan.layers[il].class_id == cid) {
                    used_by_paged = true;
                    break;
                }
            }
            if (!used_by_paged) {
                continue;
            }
            has_any_valid_class = true;
            for (std::size_t r = 0; r < 3; ++r) {
                geom.role_bytes[r] = std::max(geom.role_bytes[r], cls.role_bytes[r]);
                if (cls.banks[r] && cls.role_bytes[r] > zero_max_bytes) {
                    zero_max_bytes = cls.role_bytes[r];
                    zero_cid = cid;
                    zero_role = r;
                }
                for (std::size_t k = 0; k < 2; ++k) {
                    if (cls.scale_banks[r][k]) {
                        geom.scale_bytes[r][k] = std::max(
                            geom.scale_bytes[r][k], cls.scale_rows[r][k] * sizeof(float));
                    }
                }
            }
        }

        const bool ok = ds.elastic_kv.init(
            config_.elastic_kv, tensors, geom, v_trans, n_stream,
            has_paged && has_any_valid_class, is_all_resident, ds.base_vram_slots);
        if (ok) {
            ds.elastic_l2_zero_class_id = zero_cid;
            ds.elastic_l2_zero_role_idx = zero_role;
            const auto & slices = ds.elastic_kv.slices();
            const auto & tplans = ds.elastic_kv.tensor_plans();
            const bool allow_metal_shared = ds.is_metal_uma &&
                (!scattered_overrides_.metal_direct_shared.is_unset()
                     ? metal_direct_shared_enabled_
                     : !env_flag_disabled("PPR_METAL_DIRECT_SHARED"));
            ds.l2_tensor_shared_ptrs.assign(tplans.size(), nullptr);
            if (allow_metal_shared) {
                for (std::size_t ti = 0; ti < tplans.size(); ++ti) {
                    auto * kv_t = static_cast<ggml_tensor *>(tplans[ti].desc.tensor_handle);
                    const std::uint64_t total_b =
                        static_cast<std::uint64_t>(tplans[ti].desc.n_ctx) * tplans[ti].desc.row_stride_bytes;
                    if (kv_t && total_b > 0) {
                        ds.l2_tensor_shared_ptrs[ti] = ggml_ext::TransferBridge::probe_metal_shared_tensor(
                            kv_t, static_cast<std::size_t>(total_b), ds.is_metal_uma, true);
                    }
                }
            }
            ds.l2_slice_slot_range.resize(slices.size(), {0U, 0U});
            ds.l2_slice_dirty.assign(slices.size(), 0U);
            ds.l2_entries.clear();
            ds.l2_entries.reserve(ds.elastic_kv.stats().total_net_expert_slots);
            for (std::size_t si = 0; si < slices.size(); ++si) {
                const auto & sl = slices[si];
                const auto begin_idx = static_cast<std::uint32_t>(ds.l2_entries.size());
                auto * kv_t = static_cast<ggml_tensor *>(tplans[sl.tensor_idx].desc.tensor_handle);
                unsigned char * kv_sptr = (sl.tensor_idx < ds.l2_tensor_shared_ptrs.size())
                    ? ds.l2_tensor_shared_ptrs[sl.tensor_idx] : nullptr;
                for (std::uint32_t local_s = 0; local_s < sl.net_expert_slots; ++local_s) {
                    L2SlotEntry e{};
                    e.slice_id = sl.slice_id;
                    e.local_slot = local_s;
                    e.kv_tensor = kv_t;
                    e.kv_shared_ptr = kv_sptr;
                    e.byte_offset = sl.byte_begin + static_cast<std::uint64_t>(local_s) * sl.slot_stride_bytes;
                    e.slice_gen = sl.generation;
                    e.layer = kMissing;
                    e.occupied = false;
                    ds.l2_entries.push_back(e);
                }
                const auto end_idx = static_cast<std::uint32_t>(ds.l2_entries.size());
                ds.l2_slice_slot_range[si] = {begin_idx, end_idx};
            }
            ds.l2_occupied_count = 0;
            ds.l2_cursor = 0;
            elastic_kv_any_active_ = true;
            elastic_kv_global_n_ctx_ = (elastic_kv_global_n_ctx_ == 0)
                ? ds.elastic_kv.n_ctx()
                : std::min(elastic_kv_global_n_ctx_, ds.elastic_kv.n_ctx());
            std::fprintf(stderr, "%s dev=%d classes=all_paged\n",
                         ds.elastic_kv.format_startup_summary().c_str(),
                         ds.device_index);
        } else {
            ds.elastic_l2_zero_class_id = kMissing;
            ds.elastic_l2_zero_role_idx = 0;
            ds.l2_entries.clear();
            ds.l2_tensor_shared_ptrs.clear();
            ds.l2_slice_slot_range.clear();
            ds.l2_slice_dirty.clear();
            ds.l2_occupied_count = 0;
            ds.l2_cursor = 0;
            std::fprintf(stderr, "%s dev=%d\n",
                         ds.elastic_kv.format_startup_summary().c_str(),
                         ds.device_index);
        }
    }

    if (!elastic_kv_any_active_) {
        l2_layer_slots_.clear();
    }
    for (auto & ds : devices_) {
        update_device_effective_cold_cpu(ds);
    }
    recompute_agg_cold_cpu_active();
    if (elastic_kv_any_active_ && total_model_experts_ > 0) {
        std::uint64_t eff_vram_slots = stats_.vram_slots;
        for (const auto & ds : devices_) {
            if (ds.elastic_kv.active()) {
                eff_vram_slots += ds.elastic_kv.stats().borrowed_expert_slots_now;
            }
        }
        spec_adaptive_draft_.update_residency(
            std::min(1.0, static_cast<double>(eff_vram_slots) / static_cast<double>(total_model_experts_)));
    }
    if (hotspot_profile_loaded_) {
        prefill_hotspot_vram_if_configured();
    }
    return elastic_kv_any_active_;
}

void HeteroExperts::update_device_effective_cold_cpu(DeviceState & ds) noexcept {
    const std::size_t l2_slots = ds.elastic_kv.active()
        ? static_cast<std::size_t>(ds.elastic_kv.stats().borrowed_expert_slots_now)
        : 0U;
    const std::size_t eff_slots = ds.owned_expert_count > 0
        ? std::min(ds.owned_expert_count, capacity_add(ds.base_vram_slots, l2_slots))
        : ds.base_vram_slots;
    ds.effective_vram_residency_ratio = ds.owned_expert_count > 0
        ? static_cast<double>(eff_slots) / static_cast<double>(ds.owned_expert_count)
        : 1.0;
    ds.dev_stats.effective_vram_residency_ratio = ds.effective_vram_residency_ratio;

    if (config_.cold_cpu_mode == HeteroColdCpuMode::auto_select) {
        // Dynamically toggle auto Cold-CPU at batch boundaries using real-time effective VRAM
        // residency (Resident + L1 + currently borrowed L2 slots). Requires cold_executor_
        // allocated at finalize_allocation() so switching is 0-alloc & 0-thread-churn.
        const bool next_active = ds.cold_cpu_capable && (cold_executor_ != nullptr) &&
                                 (env_class_ == EnvClass::type_c) &&
                                 (ds.effective_vram_residency_ratio < ds.cold_auto_threshold);
        ds.cold_cpu_active = next_active;
        ds.dev_stats.cold_cpu_active = next_active;
    }
}

void HeteroExperts::recompute_agg_cold_cpu_active() noexcept {
    bool any = false;
    std::uint64_t mask = 0;
    for (std::size_t d = 0; d < devices_.size(); ++d) {
        if (devices_[d].cold_cpu_active) {
            any = true;
            if (d < 64U) {
                mask |= (std::uint64_t{1} << d);
            }
        }
    }
    if (mask != cold_cpu_device_mask_) {
        cold_cpu_device_mask_ = mask;
        ++cold_cpu_topology_epoch_;
    }
    cold_cpu_active_ = any;
    stats_.cold_cpu_active = any;
}

void HeteroExperts::detach_elastic_kv_tail() noexcept {
    // Pure host metadata teardown: NEVER dereference ds.gpu_backend here (~llama_context may have freed it).
    elastic_kv_any_active_ = false;
    elastic_kv_global_n_ctx_ = 0;
    for (auto & ds : devices_) {
        ds.elastic_kv = ElasticKvTailManager{};
        ds.elastic_l2_zero_class_id = kMissing;
        ds.elastic_l2_zero_role_idx = 0;
        ds.l2_entries.clear();
        ds.l2_tensor_shared_ptrs.clear();
        ds.l2_slice_slot_range.clear();
        ds.l2_slice_dirty.clear();
        ds.l2_occupied_count = 0;
        ds.l2_cursor = 0;
        update_device_effective_cold_cpu(ds);
    }
    recompute_agg_cold_cpu_active();
    l2_layer_slots_.clear();
    pinned_l2_this_layer_.clear();
}

std::uint32_t HeteroExperts::elastic_kv_active_limit() const noexcept {
    if (!elastic_kv_any_active_) {
        return 0;
    }
    std::uint32_t lim = UINT32_MAX;
    for (const auto & ds : devices_) {
        if (ds.elastic_kv.active()) {
            lim = std::min(lim, ds.elastic_kv.active_kv_limit());
        }
    }
    return lim == UINT32_MAX ? 0 : lim;
}

bool HeteroExperts::invalidate_device_l2_slice(DeviceState & dev, std::uint32_t slice_id) noexcept {
    if (slice_id >= dev.l2_slice_slot_range.size()) {
        return false;
    }
    const auto [beg, end] = dev.l2_slice_slot_range[slice_id];
    for (std::uint32_t idx = beg; idx < end && idx < dev.l2_entries.size(); ++idx) {
        auto & ent = dev.l2_entries[idx];
        if (ent.occupied) {
            if (ent.layer < l2_layer_slots_.size() && ent.expert < l2_layer_slots_[ent.layer].size() &&
                l2_layer_slots_[ent.layer][ent.expert] == idx) {
                l2_layer_slots_[ent.layer][ent.expert] = kMissing;
            }
            ent.occupied = false;
            ent.layer = kMissing;
            ent.slice_gen = 0;
            if (dev.l2_occupied_count > 0) {
                --dev.l2_occupied_count;
            }
            ++stats_.elastic_l2_invalidated_entries;
        }
    }
    // CRITICAL SAFETY: Zero dirty yielded KV slices on GPU via same-GPU D2D from the permanently
    // zeroed L1 guard_slot before handing ownership back to llama_kv_cache!
    // Prevents stale quantized expert bytes (which can encode FP16 NaN/Inf/-0.0) in FlashAttention
    // padded tail rows [used_max_p1, GGML_PAD(used_max_p1, 256)) from ever corrupting attention!
    bool zeroed_async = false;
    if (slice_id < dev.l2_slice_dirty.size() && dev.l2_slice_dirty[slice_id] != 0U) {
        dev.l2_slice_dirty[slice_id] = 0U;
        if (slice_id < dev.elastic_kv.slices().size()) {
            const auto & sl = dev.elastic_kv.slices()[slice_id];
            if (sl.tensor_idx < dev.l2_tensor_shared_ptrs.size() &&
                dev.l2_tensor_shared_ptrs[sl.tensor_idx] != nullptr &&
                sl.byte_end > sl.byte_begin) {
                // GPU queues were already synchronized by ElasticKvTailManager before invalidate;
                // direct shared-memory memset zeroes the yielded slice synchronously with 0 blit tax.
                std::memset(dev.l2_tensor_shared_ptrs[sl.tensor_idx] + sl.byte_begin,
                            0, static_cast<std::size_t>(sl.byte_end - sl.byte_begin));
                return false;
            }
        }
        if (dev.gpu_backend &&
            dev.elastic_l2_zero_class_id < dev.classes.size() &&
            slice_id < dev.elastic_kv.slices().size()) {
            const auto & sl = dev.elastic_kv.slices()[slice_id];
            const auto & tp = dev.elastic_kv.tensor_plans()[sl.tensor_idx];
            auto * kv_t = static_cast<ggml_tensor *>(tp.desc.tensor_handle);
            const auto & zcls = dev.classes[dev.elastic_l2_zero_class_id];
            ggml_tensor * zbank = zcls.banks[dev.elastic_l2_zero_role_idx];
            const std::size_t zchunk = zcls.role_bytes[dev.elastic_l2_zero_role_idx];
            if (kv_t && zbank && zchunk > 0 && sl.byte_end > sl.byte_begin) {
                const std::size_t zsrc_off = zcls.guard_slot * zchunk;
                std::uint64_t off = sl.byte_begin;
                while (off < sl.byte_end) {
                    const std::size_t n = static_cast<std::size_t>(
                        std::min<std::uint64_t>(zchunk, sl.byte_end - off));
                    ggml_tensor src_v = make_device_byte_slice_view(zbank, zsrc_off, n);
                    ggml_tensor dst_v = make_device_byte_slice_view(kv_t, static_cast<std::size_t>(off), n);
                    ggml_backend_tensor_copy_async(dev.gpu_backend, dev.gpu_backend, &src_v, &dst_v);
                    off += n;
                }
                ggml_ext::TransferBridge::d2d_barrier(dev.gpu_backend);
                zeroed_async = true;
            }
        }
    }
    return zeroed_async;
}

std::size_t HeteroExperts::lookup_valid_l2_slot(DeviceState & dev,
                                                std::size_t il,
                                                std::size_t expert) noexcept {
    if (il >= l2_layer_slots_.size() || expert >= l2_layer_slots_[il].size()) {
        return kMissing;
    }
    const std::size_t idx = l2_layer_slots_[il][expert];
    if (idx == kMissing || idx >= dev.l2_entries.size()) {
        return kMissing;
    }
    auto & ent = dev.l2_entries[idx];
    if (!ent.occupied || ent.layer != il || ent.expert != expert) {
        l2_layer_slots_[il][expert] = kMissing;
        return kMissing;
    }
    if (!dev.elastic_kv.validate_slice_access(ent.slice_id, ent.slice_gen)) {
        // Stale or non-borrowed slice: fail-closed and clear index.
        l2_layer_slots_[il][expert] = kMissing;
        ent.occupied = false;
        ent.layer = kMissing;
        if (dev.l2_occupied_count > 0) {
            --dev.l2_occupied_count;
        }
        return kMissing;
    }
    return idx;
}

std::size_t HeteroExperts::select_writable_l2_slot(DeviceState & dev,
                                                   std::uint16_t incoming_freq,
                                                   bool * out_skipped_cold) noexcept {
    if (out_skipped_cold) {
        *out_skipped_cold = false;
    }
    const std::size_t n = dev.l2_entries.size();
    if (n == 0 || dev.elastic_kv.stats().borrowed_expert_slots_now == 0) {
        return kMissing;
    }
    // Pass 1: O(1)-amortized scan for an empty slot in any BORROWED slice.
    const std::size_t start = dev.l2_cursor % n;
    for (std::size_t off = 0; off < n; ++off) {
        const std::size_t idx = (start + off) % n;
        const auto & ent = dev.l2_entries[idx];
        if (!ent.occupied && !ent.pinned_this_layer &&
            dev.elastic_kv.is_slice_borrowed(ent.slice_id)) {
            dev.l2_cursor = (idx + 1) % n;
            return idx;
        }
    }
    // Pass 2: Victim among occupied, unpinned slots in BORROWED slices.
    // When l1l2_antipingpong_enabled_, select lowest (freq, last_use) and skip useless
    // cold L1->L2 D2D demotes when every L2 slot is already strictly hotter than incoming_freq!
    std::size_t best_idx = kMissing;
    std::uint16_t best_freq = UINT16_MAX;
    std::uint64_t best_use = UINT64_MAX;
    for (std::size_t idx = 0; idx < n; ++idx) {
        const auto & ent = dev.l2_entries[idx];
        if (!ent.occupied || ent.pinned_this_layer ||
            !dev.elastic_kv.is_slice_borrowed(ent.slice_id)) {
            continue;
        }
        if (l1l2_antipingpong_enabled_) {
            const std::uint16_t ef =
                (ent.layer < expert_freq_.size() && ent.expert < expert_freq_[ent.layer].size())
                    ? expert_freq_[ent.layer][ent.expert]
                    : 0U;
            if (ef < best_freq || (ef == best_freq && ent.last_use < best_use)) {
                best_freq = ef;
                best_use = ent.last_use;
                best_idx = idx;
            }
        } else if (ent.last_use < best_use) {
            best_use = ent.last_use;
            best_idx = idx;
        }
    }
    if (l1l2_antipingpong_enabled_ && best_idx != kMissing && best_freq > incoming_freq) {
        if (out_skipped_cold) {
            *out_skipped_cold = true;
        }
        return kMissing;
    }
    return best_idx;
}

bool HeteroExperts::d2d_copy_expert_l1_to_l2(ggml_backend_t backend,
                                             const DeviceState & dev,
                                             const ClassStorage & cls,
                                             std::size_t l1_slot,
                                             const L2SlotEntry & l2_ent) noexcept {
    if (!backend || !l2_ent.kv_tensor) {
        return false;
    }
    const std::uint64_t t0 = stage_trace_enabled_ ? steady_now_ns() : 0;
    std::uint64_t copied = 0;

    bool has_scales = false;
    for (std::size_t r = 0; r < 3; ++r) {
        if (cls.scale_banks[r][0] || cls.scale_banks[r][1]) {
            has_scales = true;
            break;
        }
    }
    if (cls.metal_direct_shared && l2_ent.kv_shared_ptr != nullptr && !has_scales) {
        bool ptrs_ok = true;
        for (std::size_t r = 0; r < 3; ++r) {
            if (cls.role_bytes[r] > 0 && cls.metal_role_ptrs[r] == nullptr) {
                ptrs_ok = false;
                break;
            }
        }
        if (ptrs_ok) {
            for (std::size_t r = 0; r < 3; ++r) {
                const std::size_t rb = cls.role_bytes[r];
                if (rb == 0) continue;
                const std::size_t src_off = l1_slot * rb;
                const std::size_t dst_off =
                    static_cast<std::size_t>(l2_ent.byte_offset) + dev.elastic_kv.role_offset_in_slot(r);
                std::memcpy(l2_ent.kv_shared_ptr + dst_off, cls.metal_role_ptrs[r] + src_off, rb);
                copied += rb;
            }
            stats_.elastic_l2_d2d_bytes += copied;
            stats_.elastic_l2_demote_bytes += copied;
            if (stage_trace_enabled_) {
                const std::uint64_t t1 = steady_now_ns();
                stats_.elastic_l2_d2d_ns += (t1 >= t0) ? (t1 - t0) : 0;
            }
            return false;
        }
    }

    for (std::size_t r = 0; r < 3; ++r) {
        const std::size_t rb = cls.role_bytes[r];
        if (rb == 0 || !cls.banks[r]) {
            continue;
        }
        const std::size_t src_off = l1_slot * rb;
        const std::size_t dst_off =
            static_cast<std::size_t>(l2_ent.byte_offset) + dev.elastic_kv.role_offset_in_slot(r);
        ggml_tensor src_v = make_device_byte_slice_view(cls.banks[r], src_off, rb);
        ggml_tensor dst_v = make_device_byte_slice_view(l2_ent.kv_tensor, dst_off, rb);
        ggml_backend_tensor_copy_async(backend, backend, &src_v, &dst_v);
        copied += rb;
        for (std::size_t k = 0; k < 2; ++k) {
            if (!cls.scale_banks[r][k]) {
                continue;
            }
            const std::size_t sb = cls.scale_rows[r][k] * sizeof(float);
            if (sb == 0) {
                continue;
            }
            const std::size_t s_src_off = l1_slot * sb;
            const std::size_t s_dst_off =
                static_cast<std::size_t>(l2_ent.byte_offset) + dev.elastic_kv.scale_offset_in_slot(r, k);
            ggml_tensor s_src_v = make_device_byte_slice_view(cls.scale_banks[r][k], s_src_off, sb);
            ggml_tensor s_dst_v = make_device_byte_slice_view(l2_ent.kv_tensor, s_dst_off, sb);
            ggml_backend_tensor_copy_async(backend, backend, &s_src_v, &s_dst_v);
            copied += sb;
        }
    }
    stats_.elastic_l2_d2d_bytes += copied;
    stats_.elastic_l2_demote_bytes += copied;
    if (stage_trace_enabled_) {
        const std::uint64_t t1 = steady_now_ns();
        stats_.elastic_l2_d2d_ns += (t1 >= t0) ? (t1 - t0) : 0;
    }
    return copied > 0;
}

bool HeteroExperts::d2d_copy_expert_l2_to_l1(ggml_backend_t backend,
                                             const DeviceState & dev,
                                             const ClassStorage & cls,
                                             const L2SlotEntry & l2_ent,
                                             std::size_t l1_slot) noexcept {
    if (!backend || !l2_ent.kv_tensor) {
        return false;
    }
    const std::uint64_t t0 = stage_trace_enabled_ ? steady_now_ns() : 0;
    std::uint64_t copied = 0;

    bool has_scales = false;
    for (std::size_t r = 0; r < 3; ++r) {
        if (cls.scale_banks[r][0] || cls.scale_banks[r][1]) {
            has_scales = true;
            break;
        }
    }
    if (cls.metal_direct_shared && l2_ent.kv_shared_ptr != nullptr && !has_scales) {
        bool ptrs_ok = true;
        for (std::size_t r = 0; r < 3; ++r) {
            if (cls.role_bytes[r] > 0 && cls.metal_role_ptrs[r] == nullptr) {
                ptrs_ok = false;
                break;
            }
        }
        if (ptrs_ok) {
            for (std::size_t r = 0; r < 3; ++r) {
                const std::size_t rb = cls.role_bytes[r];
                if (rb == 0) continue;
                const std::size_t src_off =
                    static_cast<std::size_t>(l2_ent.byte_offset) + dev.elastic_kv.role_offset_in_slot(r);
                const std::size_t dst_off = l1_slot * rb;
                std::memcpy(cls.metal_role_ptrs[r] + dst_off, l2_ent.kv_shared_ptr + src_off, rb);
                copied += rb;
            }
            stats_.elastic_l2_d2d_bytes += copied;
            stats_.elastic_l2_promote_bytes += copied;
            if (stage_trace_enabled_) {
                const std::uint64_t t1 = steady_now_ns();
                stats_.elastic_l2_d2d_ns += (t1 >= t0) ? (t1 - t0) : 0;
            }
            return false;
        }
    }

    for (std::size_t r = 0; r < 3; ++r) {
        const std::size_t rb = cls.role_bytes[r];
        if (rb == 0 || !cls.banks[r]) {
            continue;
        }
        const std::size_t src_off =
            static_cast<std::size_t>(l2_ent.byte_offset) + dev.elastic_kv.role_offset_in_slot(r);
        const std::size_t dst_off = l1_slot * rb;
        ggml_tensor src_v = make_device_byte_slice_view(l2_ent.kv_tensor, src_off, rb);
        ggml_tensor dst_v = make_device_byte_slice_view(cls.banks[r], dst_off, rb);
        ggml_backend_tensor_copy_async(backend, backend, &src_v, &dst_v);
        copied += rb;
        for (std::size_t k = 0; k < 2; ++k) {
            if (!cls.scale_banks[r][k]) {
                continue;
            }
            const std::size_t sb = cls.scale_rows[r][k] * sizeof(float);
            if (sb == 0) {
                continue;
            }
            const std::size_t s_src_off =
                static_cast<std::size_t>(l2_ent.byte_offset) + dev.elastic_kv.scale_offset_in_slot(r, k);
            const std::size_t s_dst_off = l1_slot * sb;
            ggml_tensor s_src_v = make_device_byte_slice_view(l2_ent.kv_tensor, s_src_off, sb);
            ggml_tensor s_dst_v = make_device_byte_slice_view(cls.scale_banks[r][k], s_dst_off, sb);
            ggml_backend_tensor_copy_async(backend, backend, &s_src_v, &s_dst_v);
            copied += sb;
        }
    }
    stats_.elastic_l2_d2d_bytes += copied;
    stats_.elastic_l2_promote_bytes += copied;
    if (stage_trace_enabled_) {
        const std::uint64_t t1 = steady_now_ns();
        stats_.elastic_l2_d2d_ns += (t1 >= t0) ? (t1 - t0) : 0;
    }
    return copied > 0;
}

void HeteroExperts::elastic_kv_prepare_batch(std::uint32_t used_max_p1,
                                             std::uint32_t batch_tokens,
                                             std::uint32_t fa_pad) {
    if (!elastic_kv_any_active_) {
        return;
    }
    const std::uint64_t now_ms = steady_now_ns() / 1000000ULL;
    for (auto & ds : devices_) {
        if (!ds.elastic_kv.active()) {
            continue;
        }
        const std::uint32_t batch_end_bound = std::min<std::uint32_t>(
            ds.elastic_kv.n_ctx(),
            sat_add_u32(used_max_p1, batch_tokens));
        const std::uint32_t required_with_headroom = std::min<std::uint32_t>(
            ds.elastic_kv.n_ctx(),
            sat_add_u32(batch_end_bound, ds.elastic_kv.headroom_rows()));

        auto sync_fn = [&ds]() {
            if (ds.gpu_backend) {
                ggml_ext::TransferBridge::sync_backend(ds.gpu_backend);
            }
        };
        auto inv_fn = [this, &ds](std::uint32_t slice_id) {
            (void) invalidate_device_l2_slice(ds, slice_id);
        };

        const std::uint64_t prev_single = ds.elastic_kv.stats().single_slice_yields;
        const std::uint64_t prev_multi  = ds.elastic_kv.stats().multi_slice_yields;
        const std::uint64_t t0 = steady_now_ns();
        const std::uint32_t yielded =
            ds.elastic_kv.commit_yield_at_batch_entry(required_with_headroom, sync_fn, inv_fn);
        if (yielded > 0) {
            const std::uint64_t dt_ns = steady_now_ns() - t0;
            const double dt_ms = static_cast<double>(dt_ns) / 1.0e6;
            if (ds.elastic_kv.stats().multi_slice_yields > prev_multi) {
                stats_.elastic_multi_yield_ns_max = std::max(stats_.elastic_multi_yield_ns_max, dt_ns);
                if (elastic_multi_yield_ms_samples_.size() < 4096) {
                    elastic_multi_yield_ms_samples_.push_back(dt_ms);
                }
            } else if (ds.elastic_kv.stats().single_slice_yields > prev_single) {
                stats_.elastic_single_yield_ns_max = std::max(stats_.elastic_single_yield_ns_max, dt_ns);
                if (elastic_single_yield_ms_samples_.size() < 4096) {
                    elastic_single_yield_ms_samples_.push_back(dt_ms);
                }
            }
        } else {
            // Pass the absolute upper bound `batch_end_bound = used_max_p1 + batch_tokens`
            // (not incremental `batch_tokens`) so reclaim never shrinks below what the
            // incoming batch needs and avoids same-batch shrink-then-expand thrashing (v0.6.0 P2-1).
            (void) ds.elastic_kv.maybe_reclaim_at_batch_entry(
                used_max_p1, batch_end_bound, fa_pad, now_ms, sync_fn);
        }
        update_device_effective_cold_cpu(ds);
    }
    recompute_agg_cold_cpu_active();
}

bool HeteroExperts::elastic_kv_expand_on_oom(std::uint32_t target_rows) {
    if (!elastic_kv_any_active_) {
        return false;
    }
    const std::uint32_t before_lim = elastic_kv_active_limit();
    for (auto & ds : devices_) {
        if (!ds.elastic_kv.active()) {
            continue;
        }
        const std::uint32_t req = std::min<std::uint32_t>(ds.elastic_kv.n_ctx(), target_rows);
        if (req <= ds.elastic_kv.active_kv_limit()) {
            continue;
        }
        auto sync_fn = [&ds]() {
            if (ds.gpu_backend) {
                ggml_ext::TransferBridge::sync_backend(ds.gpu_backend);
            }
        };
        auto inv_fn = [this, &ds](std::uint32_t slice_id) {
            invalidate_device_l2_slice(ds, slice_id);
        };
        (void) ds.elastic_kv.commit_yield_at_batch_entry(req, sync_fn, inv_fn);
        update_device_effective_cold_cpu(ds);
    }
    recompute_agg_cold_cpu_active();
    return elastic_kv_active_limit() > before_lim;
}

void HeteroExperts::elastic_kv_post_batch(std::uint32_t used_max_p1) noexcept {
    if (!elastic_kv_any_active_) {
        return;
    }
    for (auto & ds : devices_) {
        if (!ds.elastic_kv.active()) {
            continue;
        }
        const std::uint32_t target = std::min<std::uint32_t>(
            ds.elastic_kv.n_ctx(),
            sat_add_u32(used_max_p1, ds.elastic_kv.headroom_rows()));
        (void) ds.elastic_kv.mark_yield_needed(target);
    }
}

void HeteroExperts::elastic_kv_before_whole_buffer_op() {
    if (!elastic_kv_any_active_) {
        return;
    }
    for (auto & ds : devices_) {
        if (!ds.elastic_kv.active()) {
            continue;
        }
        auto sync_fn = [&ds]() {
            if (ds.gpu_backend) {
                ggml_ext::TransferBridge::sync_backend(ds.gpu_backend);
            }
        };
        bool any_dirty_zeroed = false;
        auto inv_fn = [this, &ds, &any_dirty_zeroed](std::uint32_t slice_id) {
            if (invalidate_device_l2_slice(ds, slice_id)) {
                any_dirty_zeroed = true;
            }
        };
        (void) ds.elastic_kv.reclaim_all_for_whole_buffer_op(sync_fn, inv_fn);
        // v0.6.0 P1-1: Whole-buffer restore (state_read via ggml_backend_tensor_set on
        // cudaStreamPerThread / host transfer stream) does NOT share compute_stream with
        // our async D2D zeroing. Wait once per device if any dirty slice queued async D2D
        // zeroing so a late zero can NEVER race with or overwrite restored KV rows!
        if (any_dirty_zeroed && ds.gpu_backend) {
            ggml_ext::TransferBridge::sync_backend(ds.gpu_backend);
        }
        update_device_effective_cold_cpu(ds);
    }
    recompute_agg_cold_cpu_active();
}

void HeteroExperts::elastic_kv_after_clear() {
    if (!elastic_kv_any_active_) {
        return;
    }
    for (auto & ds : devices_) {
        if (!ds.elastic_kv.active()) {
            continue;
        }
        auto sync_fn = [&ds]() {
            if (ds.gpu_backend) {
                ggml_ext::TransferBridge::sync_backend(ds.gpu_backend);
            }
        };
        (void) ds.elastic_kv.rearm_after_clear(sync_fn);
        update_device_effective_cold_cpu(ds);
    }
    recompute_agg_cold_cpu_active();
}


void HeteroExperts::load_hotspot_profile_if_configured() noexcept {
    if (hotspot_profile_path_.empty() || !source_) {
        return;
    }
    try {
        std::error_code ec;
        if (!std::filesystem::exists(hotspot_profile_path_, ec) || ec) {
            return; // Cold start: profile will be created on clean shutdown.
        }
        const std::size_t n_layers = source_->layers();
        std::vector<std::size_t> expected_exp(n_layers, 0U);
        for (std::size_t il = 0; il < n_layers; ++il) {
            if (source_->is_moe_layer(il)) {
                expected_exp[il] = source_->layer_experts(il);
            }
        }
        std::string err;
        HotspotProfile loaded;
        if (!load_hotspot_profile(hotspot_profile_path_, model_fingerprint_, expected_exp, loaded, &err)) {
            std::fprintf(stderr, "[ppr-hotspot] ignored invalid/mismatched profile path=%s reason=%s\n",
                         hotspot_profile_path_.c_str(), err.c_str());
            return;
        }
        hotspot_profile_ = std::move(loaded);
        hotspot_profile_loaded_ = true;
        stats_.hotspot_profile_loaded_entries = hotspot_profile_.total_entries();
        // Gently seed expert_freq_ on paged layers (4..12) so historical hot experts get immediate
        // protection against 1-hit cold churn while live frequencies still adapt smoothly.
        for (std::size_t il = 0; il < n_layers && il < hotspot_profile_.layers.size(); ++il) {
            if (il >= expert_freq_.size() || expert_freq_[il].empty()) {
                continue;
            }
            const auto & lv = hotspot_profile_.layers[il];
            const std::size_t n_e = lv.size();
            for (std::size_t rank = 0; rank < n_e; ++rank) {
                const std::size_t e = static_cast<std::size_t>(lv[rank].expert_id);
                if (e < expert_freq_[il].size()) {
                    const std::uint16_t prior = (rank < 8U) ? 12U : ((rank < 24U) ? 8U : 4U);
                    if (expert_freq_[il][e] < prior) {
                        expert_freq_[il][e] = prior;
                    }
                }
            }
        }
        std::fprintf(stderr, "[ppr-hotspot] loaded path=%s layers=%u entries=%zu\n",
                     hotspot_profile_path_.c_str(),
                     hotspot_profile_.n_layers,
                     hotspot_profile_.total_entries());
    } catch (...) {
        hotspot_profile_loaded_ = false;
    }
}

void HeteroExperts::save_hotspot_profile_if_configured() noexcept {
    if (hotspot_profile_path_.empty() || !source_ || stats_.requests == 0 || expert_freq_.empty()) {
        return;
    }
    try {
        HotspotProfile cur = build_hotspot_profile_from_freq(model_fingerprint_, expert_freq_, 64U);
        HotspotProfile out = hotspot_profile_loaded_
            ? merge_hotspot_profiles(hotspot_profile_, cur, /*decay_shift=*/1U, 64U)
            : std::move(cur);
        std::string err;
        if (save_hotspot_profile(hotspot_profile_path_, out, &err)) {
            std::fprintf(stderr, "[ppr-hotspot] saved path=%s layers=%u entries=%zu\n",
                         hotspot_profile_path_.c_str(), out.n_layers, out.total_entries());
        } else {
            std::fprintf(stderr, "[ppr-hotspot] save failed path=%s reason=%s\n",
                         hotspot_profile_path_.c_str(), err.c_str());
        }
    } catch (...) {
    }
}

void HeteroExperts::prefill_hotspot_vram_if_configured() noexcept {
    if (!finalized_ || !hotspot_profile_loaded_ || !hotspot_prefill_vram_enabled_ ||
        hotspot_vram_prefilled_ || !source_ || all_strong_uma_) {
        return;
    }
    hotspot_vram_prefilled_ = true;
    try {
        const std::uint64_t t0_ns = steady_now_ns();
        const bool use_direct = use_direct_io_for_phase(HeteroBatchPhase::prefill);
        std::vector<unsigned char> scratch;
        std::uint64_t l1_loaded = 0;
        std::uint64_t l2_loaded = 0;

        for (auto & ds : devices_) {
            if (ds.paged_layers.empty() || !ds.gpu_backend) {
                continue;
            }
            const std::size_t n_layers = source_->layers();
            std::vector<std::size_t> cursor(n_layers, 0U);

            // Compute per-class L1 prefill ceiling (75% of free L1 slots, leaving 25% headroom).
            std::vector<std::size_t> cls_l1_rem(ds.classes.size(), 0U);
            for (std::size_t cid = 0; cid < ds.classes.size(); ++cid) {
                const auto & cls = ds.classes[cid];
                const std::size_t free_s = cls.slots > cls.occupied_count ? (cls.slots - cls.occupied_count) : 0U;
                cls_l1_rem[cid] = (free_s * 3U) / 4U;
            }

            // Phase 1: Round-robin top hotspots into L1 across all paged layers on this device.
            bool any_l1 = true;
            while (any_l1) {
                any_l1 = false;
                for (const std::size_t il : ds.paged_layers) {
                    if (il >= hotspot_profile_.layers.size() || il >= ds.pool_plan.layers.size()) {
                        continue;
                    }
                    const std::size_t cid = ds.pool_plan.layers[il].class_id;
                    if (cid >= ds.classes.size() || cls_l1_rem[cid] == 0U) {
                        continue;
                    }
                    auto & cls = ds.classes[cid];
                    const auto & hvec = hotspot_profile_.layers[il];
                    while (cursor[il] < hvec.size()) {
                        const std::size_t e = static_cast<std::size_t>(hvec[cursor[il]++].expert_id);
                        if (e >= layer_slots_[il].size() || layer_slots_[il][e] != kMissing) {
                            continue;
                        }
                        std::size_t free_slot = kMissing;
                        for (std::size_t s = 0; s < cls.slots; ++s) {
                            if (!cls.entries[s].occupied) {
                                free_slot = s;
                                break;
                            }
                        }
                        if (free_slot == kMissing) {
                            cls_l1_rem[cid] = 0U;
                            break;
                        }
                        bool ok_roles = true;
                        for (std::size_t r = 0; r < 3; ++r) {
                            const std::size_t rb = cls.role_bytes[r];
                            if (rb == 0 || !cls.banks[r]) {
                                continue;
                            }
                            if (scratch.size() < rb) {
                                scratch.resize(rb);
                            }
                            if (!source_->read_contiguous(il, e, 1, roles[r], scratch.data(), rb,
                                                          /*verify_block_identity=*/true,
                                                          /*use_direct=*/use_direct)) {
                                ok_roles = false;
                                break;
                            }
                            ggml_backend_tensor_set(cls.banks[r], scratch.data(), free_slot * rb, rb);
                            for (std::size_t k = 0; k < 2; ++k) {
                                if (!cls.scale_banks[r][k]) continue;
                                const std::size_t sb = cls.scale_rows[r][k] * sizeof(float);
                                const float * sptr = source_->expert_scale_ptr(
                                    il, e, roles[r], static_cast<ScaleKind>(k));
                                if (sptr && sb > 0) {
                                    ggml_backend_tensor_set(cls.scale_banks[r][k], sptr, free_slot * sb, sb);
                                }
                            }
                        }
                        if (!ok_roles) {
                            break;
                        }
                        auto & ent = cls.entries[free_slot];
                        ent.layer = il;
                        ent.expert = e;
                        ent.last_use = ++clock_;
                        ent.grace_until_step = 0;
                        ent.reside_hits = 2U;
                        ent.occupied = true;
                        ent.protected_hot = false;
                        cls.add_prob_slot(free_slot);
                        ++cls.occupied_count;
                        layer_slots_[il][e] = free_slot;
                        phys_slot_maps_[il][e] = static_cast<std::int32_t>(free_slot);
                        maybe_promote_to_protected(ds, cls, free_slot, il, e);
                        --cls_l1_rem[cid];
                        ++l1_loaded;
                        any_l1 = true;
                        break; // 1 expert per layer per round-robin wave
                    }
                }
            }

            // Phase 2: If Elastic KV L2 is active, prefill next-ranked hotspots into FREE borrowed L2 slots.
            if (ds.elastic_kv.active() && !ds.l2_entries.empty()) {
                const std::size_t borrowed_now =
                    static_cast<std::size_t>(ds.elastic_kv.stats().borrowed_expert_slots_now);
                std::size_t l2_rem = std::min<std::size_t>(
                    (borrowed_now * 3U) / 4U, ds.paged_layers.size() * 24U);
                bool any_l2 = (l2_rem > 0U);
                while (any_l2 && l2_rem > 0U) {
                    any_l2 = false;
                    for (const std::size_t il : ds.paged_layers) {
                        if (l2_rem == 0U) break;
                        if (il >= hotspot_profile_.layers.size() || il >= ds.pool_plan.layers.size() ||
                            il >= l2_layer_slots_.size()) {
                            continue;
                        }
                        const std::size_t cid = ds.pool_plan.layers[il].class_id;
                        if (cid >= ds.classes.size()) {
                            continue;
                        }
                        const auto & cls = ds.classes[cid];
                        const auto & hvec = hotspot_profile_.layers[il];
                        while (cursor[il] < hvec.size()) {
                            const std::size_t e = static_cast<std::size_t>(hvec[cursor[il]++].expert_id);
                            if (e >= layer_slots_[il].size() || layer_slots_[il][e] != kMissing ||
                                e >= l2_layer_slots_[il].size() || l2_layer_slots_[il][e] != kMissing) {
                                continue;
                            }
                            const std::size_t l2_idx = select_writable_l2_slot(ds);
                            if (l2_idx == kMissing || ds.l2_entries[l2_idx].occupied) {
                                l2_rem = 0U; // Strictly fill FREE L2 slots only.
                                break;
                            }
                            auto & dst_ent = ds.l2_entries[l2_idx];
                            if (!dst_ent.kv_tensor ||
                                dst_ent.slice_id >= ds.elastic_kv.slices().size()) {
                                l2_rem = 0U;
                                break;
                            }
                            // P1-3: Read & validate all roles into host buffers BEFORE touching the
                            // borrowed KV tensor, then mark the slice dirty BEFORE the very first
                            // device write so any mid-write exception still forces zeroing on yield.
                            std::array<std::vector<unsigned char>, 3> role_bufs;
                            bool ok_roles = true;
                            for (std::size_t r = 0; r < 3; ++r) {
                                const std::size_t rb = cls.role_bytes[r];
                                if (rb == 0 || !cls.banks[r]) {
                                    continue;
                                }
                                role_bufs[r].resize(rb);
                                if (!source_->read_contiguous(il, e, 1, roles[r], role_bufs[r].data(), rb,
                                                              /*verify_block_identity=*/true,
                                                              /*use_direct=*/use_direct)) {
                                    ok_roles = false;
                                    break;
                                }
                            }
                            if (!ok_roles) {
                                break;
                            }
                            if (dst_ent.slice_id < ds.l2_slice_dirty.size()) {
                                ds.l2_slice_dirty[dst_ent.slice_id] = 1U;
                            }
                            for (std::size_t r = 0; r < 3; ++r) {
                                const std::size_t rb = cls.role_bytes[r];
                                if (rb == 0 || !cls.banks[r]) {
                                    continue;
                                }
                                const std::size_t dst_off =
                                    static_cast<std::size_t>(dst_ent.byte_offset) +
                                    ds.elastic_kv.role_offset_in_slot(r);
                                ggml_backend_tensor_set(dst_ent.kv_tensor, role_bufs[r].data(), dst_off, rb);
                                for (std::size_t k = 0; k < 2; ++k) {
                                    if (!cls.scale_banks[r][k]) continue;
                                    const std::size_t sb = cls.scale_rows[r][k] * sizeof(float);
                                    const float * sptr = source_->expert_scale_ptr(
                                        il, e, roles[r], static_cast<ScaleKind>(k));
                                    if (sptr && sb > 0) {
                                        const std::size_t s_dst_off =
                                            static_cast<std::size_t>(dst_ent.byte_offset) +
                                            ds.elastic_kv.scale_offset_in_slot(r, k);
                                        ggml_backend_tensor_set(dst_ent.kv_tensor, sptr, s_dst_off, sb);
                                    }
                                }
                            }
                            const auto & sl = ds.elastic_kv.slices()[dst_ent.slice_id];
                            dst_ent.slice_gen = sl.generation;
                            dst_ent.layer = il;
                            dst_ent.expert = e;
                            dst_ent.last_use = ++clock_;
                            dst_ent.occupied = true;
                            ++ds.l2_occupied_count;
                            l2_layer_slots_[il][e] = l2_idx;
                            --l2_rem;
                            ++l2_loaded;
                            any_l2 = true;
                            break;
                        }
                    }
                }
            }

            if (l1_loaded > 0 || l2_loaded > 0) {
                ggml_ext::TransferBridge::sync_backend(ds.gpu_backend);
            }
        }

        stats_.hotspot_prefill_l1_experts = l1_loaded;
        stats_.hotspot_prefill_l2_experts = l2_loaded;
        const std::uint64_t t1_ns = steady_now_ns();
        const double ms = (t1_ns >= t0_ns) ? (static_cast<double>(t1_ns - t0_ns) / 1.0e6) : 0.0;
        if (l1_loaded > 0 || l2_loaded > 0) {
            std::fprintf(stderr, "[ppr-hotspot] prefill l1_experts=%llu l2_experts=%llu elapsed_ms=%.1f\n",
                         static_cast<unsigned long long>(l1_loaded),
                         static_cast<unsigned long long>(l2_loaded),
                         ms);
        }
    } catch (...) {
    }
}

} // namespace ppr
