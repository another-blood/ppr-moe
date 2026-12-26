// HeteroExperts on-demand GPU dispatch, miss uploads and VRAM cache eviction policy.
#include "llama_hetero_internal.hpp"

namespace ppr {
using namespace hetero_detail;

AsyncOverlapMode HeteroExperts::resolve_async_dual_branch_mode(
    const std::optional<AsyncOverlapMode> & override_mode) noexcept {
    if (override_mode.has_value()) {
        return *override_mode;
    }
    const char * v = std::getenv("PPR_ASYNC_DUAL_BRANCH");
    if (v == nullptr || v[0] == '\0') {
        return AsyncOverlapMode::auto_select;
    }
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 ||
        std::strcmp(v, "false") == 0 || std::strcmp(v, "OFF") == 0 ||
        std::strcmp(v, "FALSE") == 0) {
        return AsyncOverlapMode::off;
    }
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 ||
        std::strcmp(v, "true") == 0 || std::strcmp(v, "ON") == 0 ||
        std::strcmp(v, "TRUE") == 0) {
        return AsyncOverlapMode::on;
    }
    return AsyncOverlapMode::auto_select;
}

void HeteroExperts::decay_frequencies() noexcept {
    for (auto & layer_f : expert_freq_) {
        for (auto & f : layer_f) {
            f >>= 1;
        }
    }
    for (auto & dev : devices_) {
        for (auto & cls : dev.classes) {
            cls.invalidate_weakest_prot();
        }
    }
}

void HeteroExperts::normalize_prefill_frequencies_for_decode() noexcept {
    // Normalize per layer so a single concentrated router-sink layer cannot crush balanced
    // middle layers below the Protected promotion threshold.
    bool any_shifted = false;
    for (auto & layer_f : expert_freq_) {
        std::uint16_t max_f = 0;
        for (const std::uint16_t f : layer_f) {
            if (f > max_f) {
                max_f = f;
            }
        }
        if (max_f <= 64U) {
            continue;
        }
        unsigned shift = 0;
        while ((static_cast<std::uint32_t>(max_f) >> shift) > 64U) {
            ++shift;
        }
        for (auto & f : layer_f) {
            f >>= shift;
        }
        any_shifted = true;
    }
    if (any_shifted) {
        for (auto & dev : devices_) {
            for (auto & cls : dev.classes) {
                cls.invalidate_weakest_prot();
            }
        }
    }
}

namespace {

void hetero_evict_promote_noop(void * /*owner*/,
                               std::size_t /*dev_idx*/,
                               std::size_t /*class_idx*/,
                               std::size_t /*slot*/,
                               std::size_t /*il*/,
                               std::size_t /*expert*/) noexcept {}

} // namespace

void HeteroExperts::bind_and_freeze_instance_ops() noexcept {
    if (dispatch_ops_frozen_) {
        return;
    }

    auto promote_freq2q_trampoline = [](void * owner,
                                        std::size_t dev_idx,
                                        std::size_t class_idx,
                                        std::size_t slot,
                                        std::size_t il,
                                        std::size_t expert) {
        auto * self = static_cast<HeteroExperts *>(owner);
        self->promote_to_protected_freq2q(
            self->devices_[dev_idx], self->devices_[dev_idx].classes[class_idx], slot, il, expert);
    };
    auto victim_cold_cpu_trampoline = [](void * owner,
                                         std::size_t dev_idx,
                                         std::size_t class_idx,
                                         std::size_t il,
                                         bool allow_grace_override,
                                         bool * out_overrode_grace,
                                         bool * out_cold_recycled) -> std::size_t {
        auto * self = static_cast<HeteroExperts *>(owner);
        return self->select_vram_victim_cold_cpu(
            self->devices_[dev_idx], self->devices_[dev_idx].classes[class_idx], il,
            allow_grace_override, out_overrode_grace, out_cold_recycled);
    };
    auto victim_lru_trampoline = [](void * owner,
                                    std::size_t dev_idx,
                                    std::size_t class_idx,
                                    std::size_t il,
                                    bool allow_grace_override,
                                    bool * out_overrode_grace,
                                    bool * out_cold_recycled) -> std::size_t {
        auto * self = static_cast<HeteroExperts *>(owner);
        return self->select_vram_victim_lru(
            self->devices_[dev_idx], self->devices_[dev_idx].classes[class_idx], il,
            allow_grace_override, out_overrode_grace, out_cold_recycled);
    };
    auto victim_freq2q_trampoline = [](void * owner,
                                       std::size_t dev_idx,
                                       std::size_t class_idx,
                                       std::size_t il,
                                       bool allow_grace_override,
                                       bool * out_overrode_grace,
                                       bool * out_cold_recycled) -> std::size_t {
        auto * self = static_cast<HeteroExperts *>(owner);
        return self->select_vram_victim_freq2q(
            self->devices_[dev_idx], self->devices_[dev_idx].classes[class_idx], il,
            allow_grace_override, out_overrode_grace, out_cold_recycled);
    };
    auto prefill_decode_noop = [](void * /*owner*/) noexcept {};
    auto prefill_decode_norm = [](void * owner) noexcept {
        static_cast<HeteroExperts *>(owner)->normalize_prefill_frequencies_for_decode();
    };

    for (auto & ds : devices_) {
        if (!ds.evict_ops_frozen && ds.evict_ops.on_hit_promote == nullptr &&
            ds.evict_ops.select_victim == nullptr) {
            MoeEvictOps ops{};
            const bool has_paged_slots = (ds.dev_stats.paged_slots > 0u && !ds.dev_stats.paged_layer_ids.empty());
            if (!has_paged_slots) {
                ops.strategy_id          = "none";
                ops.on_hit_promote       = &hetero_evict_promote_noop;
                ops.select_victim        = victim_lru_trampoline;
                ops.on_prefill_to_decode = prefill_decode_noop;
            } else if (ds.effective_vram_policy == HeteroVramPolicy::freq_2q) {
                ops.strategy_id          = "freq_2q";
                ops.on_hit_promote       = promote_freq2q_trampoline;
                ops.select_victim        = ds.cold_cpu_active ? victim_cold_cpu_trampoline : victim_freq2q_trampoline;
                ops.on_prefill_to_decode = prefill_decode_norm;
            } else {
                ops.strategy_id          = "lru";
                ops.on_hit_promote       = &hetero_evict_promote_noop;
                ops.select_victim        = ds.cold_cpu_active ? victim_cold_cpu_trampoline : victim_lru_trampoline;
                ops.on_prefill_to_decode = prefill_decode_noop;
            }
            ds.evict_ops = ops;
        }
        ds.evict_ops_frozen = true;
    }

    if (!stats_.async_h2d_active) {
        transfer_ops_ = make_builtin_moe_transfer_ops("sync_ordinary");
    } else if (!async_h2d_dual_branch_enabled()) {
        transfer_ops_ = make_builtin_moe_transfer_ops("single_stream_async_h2d");
    } else if (ggml_ext::SchedBridge::has_conditional_skip_node()) {
        transfer_ops_ = make_builtin_moe_transfer_ops("dual_branch_sched_skip");
    } else {
        transfer_ops_ = make_builtin_moe_transfer_ops("dual_branch_ordinary_add");
    }
    dispatch_ops_frozen_ = true;
}

void HeteroExperts::maybe_promote_to_protected(const DeviceState & dev, ClassStorage & cls,
                                               std::size_t slot, std::size_t il, std::size_t expert) {
    if (dev.evict_ops_frozen && dev.evict_ops.on_hit_promote != nullptr &&
        !devices_.empty() &&
        &dev >= devices_.data() && &dev < devices_.data() + devices_.size() &&
        !dev.classes.empty() &&
        &cls >= dev.classes.data() && &cls < dev.classes.data() + dev.classes.size()) {
        const std::size_t dev_idx = static_cast<std::size_t>(&dev - devices_.data());
        const std::size_t class_idx = static_cast<std::size_t>(&cls - dev.classes.data());
        dev.evict_ops.on_hit_promote(this, dev_idx, class_idx, slot, il, expert);
        return;
    }
    promote_to_protected_freq2q(dev, cls, slot, il, expert);
}

void HeteroExperts::promote_to_protected_freq2q(const DeviceState & dev, ClassStorage & cls,
                                                std::size_t slot, std::size_t il, std::size_t expert) {
    if (dev.effective_vram_policy != HeteroVramPolicy::freq_2q || cls.protected_cap == 0) {
        return;
    }
    Freq2qPolicyParams params{};
    params.promo_hysteresis = config_.vram_promo_hysteresis;
    params.evict_cooldown_steps = config_.vram_evict_cooldown_steps;
    params.promo_grace_steps = config_.vram_promo_grace_steps;
    params.max_promo_per_layer = config_.max_promotions_per_layer;
    params.promo_hysteresis_explicit = freq2q_promo_hysteresis_explicit_;
    params.evict_cooldown_explicit = freq2q_evict_cooldown_explicit_;
    params.promo_grace_explicit = freq2q_promo_grace_explicit_;
    params.max_promo_per_layer_explicit = freq2q_max_promo_per_layer_explicit_;
    params.prefill_protect_decode_hot = dev.effective_prefill_protect_decode_hot;
    params.l1l2_antipingpong = l1l2_antipingpong_enabled_;

    Freq2qPromoteCounters counters{};
    (void) freq2q_promote_to_protected(
        cls, slot, il, expert, expert_freq_, &cs_cooldown_until_step_, decode_steps_,
        params, current_step_is_decode_, freq2q_prot_promos_this_layer_, counters);
    stats_.vram_promotions += counters.vram_promotions;
    stats_.vram_promo_blocked_cooldown += counters.promo_blocked_cooldown;
    stats_.vram_promo_blocked_hysteresis += counters.promo_blocked_hysteresis;
    stats_.vram_grace_overrides += counters.grace_overrides;
}

std::uint16_t HeteroExperts::coldest_vram_freq(const ClassStorage & cls, std::size_t il,
                                               bool respect_grace) const noexcept {
    std::uint16_t min_f = UINT16_MAX;
    for (std::size_t s = 0; s < cls.slots; ++s) {
        const auto & ent = cls.entries[s];
        if (!ent.occupied) {
            return 0;
        }
        if (ent.layer == il && seen_gen_[ent.expert] == current_gen_) {
            continue;
        }
        if (respect_grace && ent.grace_until_step > decode_steps_) {
            continue;
        }
        const std::uint16_t f = expert_freq_[ent.layer][ent.expert];
        if (f < min_f) {
            min_f = f;
        }
    }
    return min_f;
}

std::size_t HeteroExperts::select_vram_victim(const DeviceState & dev, ClassStorage & cls,
                                              std::size_t il,
                                              bool allow_grace_override,
                                              bool * out_overrode_grace,
                                              bool * out_cold_recycled) const {
    if (dev.evict_ops_frozen && dev.evict_ops.select_victim != nullptr &&
        !devices_.empty() &&
        &dev >= devices_.data() && &dev < devices_.data() + devices_.size() &&
        !dev.classes.empty() &&
        &cls >= dev.classes.data() && &cls < dev.classes.data() + dev.classes.size()) {
        const std::size_t dev_idx = static_cast<std::size_t>(&dev - devices_.data());
        const std::size_t class_idx = static_cast<std::size_t>(&cls - dev.classes.data());
        return dev.evict_ops.select_victim(
            const_cast<HeteroExperts *>(this), dev_idx, class_idx, il,
            allow_grace_override, out_overrode_grace, out_cold_recycled);
    }
    if (dev.cold_cpu_active) {
        return select_vram_victim_cold_cpu(dev, cls, il, allow_grace_override, out_overrode_grace, out_cold_recycled);
    }
    if (dev.effective_vram_policy == HeteroVramPolicy::lru || cls.protected_cap == 0) {
        return select_vram_victim_lru(dev, cls, il, allow_grace_override, out_overrode_grace, out_cold_recycled);
    }
    return select_vram_victim_freq2q(dev, cls, il, allow_grace_override, out_overrode_grace, out_cold_recycled);
}

std::size_t HeteroExperts::select_vram_victim_cold_cpu(const DeviceState & /*dev*/, ClassStorage & cls,
                                                       std::size_t il,
                                                       bool allow_grace_override,
                                                       bool * out_overrode_grace,
                                                       bool * out_cold_recycled) const {
    if (out_overrode_grace) {
        *out_overrode_grace = false;
    }
    if (out_cold_recycled) {
        *out_cold_recycled = false;
    }

    std::size_t grace_victim = kMissing;
    std::uint16_t grace_min_freq = UINT16_MAX;
    std::uint64_t grace_oldest = UINT64_MAX;
    auto consider_grace = [&](std::size_t s, const SlotEntry & ent) {
        const std::uint16_t cf = expert_freq_[ent.layer][ent.expert];
        if (cf < grace_min_freq || (cf == grace_min_freq && ent.last_use < grace_oldest)) {
            grace_min_freq = cf;
            grace_oldest = ent.last_use;
            grace_victim = s;
        }
    };

    std::size_t victim = kMissing;
    std::uint16_t min_freq = UINT16_MAX;
    std::uint64_t oldest = UINT64_MAX;
    for (std::size_t s = 0; s < cls.slots; ++s) {
        const auto & ent = cls.entries[s];
        if (!ent.occupied) {
            return s;
        }
        if (ent.layer == il && seen_gen_[ent.expert] == current_gen_) {
            continue;
        }
        if (ent.grace_until_step > decode_steps_) {
            consider_grace(s, ent);
            continue;
        }
        const std::uint16_t cf = expert_freq_[ent.layer][ent.expert];
        if (cf < min_freq || (cf == min_freq && ent.last_use < oldest)) {
            min_freq = cf;
            oldest = ent.last_use;
            victim = s;
        }
    }
    if (victim != kMissing) {
        return victim;
    }
    if (allow_grace_override && grace_victim != kMissing) {
        if (out_overrode_grace) {
            *out_overrode_grace = true;
        }
        return grace_victim;
    }
    return kMissing;
}

std::size_t HeteroExperts::select_vram_victim_lru(const DeviceState & /*dev*/, ClassStorage & cls,
                                                  std::size_t il,
                                                  bool allow_grace_override,
                                                  bool * out_overrode_grace,
                                                  bool * out_cold_recycled) const {
    if (out_overrode_grace) {
        *out_overrode_grace = false;
    }
    if (out_cold_recycled) {
        *out_cold_recycled = false;
    }

    std::size_t grace_victim = kMissing;
    std::uint16_t grace_min_freq = UINT16_MAX;
    std::uint64_t grace_oldest = UINT64_MAX;
    auto consider_grace = [&](std::size_t s, const SlotEntry & ent) {
        const std::uint16_t cf = expert_freq_[ent.layer][ent.expert];
        if (cf < grace_min_freq || (cf == grace_min_freq && ent.last_use < grace_oldest)) {
            grace_min_freq = cf;
            grace_oldest = ent.last_use;
            grace_victim = s;
        }
    };

    std::size_t victim = kMissing;
    std::uint64_t oldest = UINT64_MAX;
    for (std::size_t s = 0; s < cls.slots; ++s) {
        const auto & ent = cls.entries[s];
        if (!ent.occupied) {
            return s;
        }
        if (ent.layer == il && seen_gen_[ent.expert] == current_gen_) {
            continue;
        }
        if (ent.grace_until_step > decode_steps_) {
            consider_grace(s, ent);
            continue;
        }
        if (ent.last_use < oldest) {
            oldest = ent.last_use;
            victim = s;
        }
    }
    if (victim != kMissing) {
        return victim;
    }
    if (allow_grace_override && grace_victim != kMissing) {
        if (out_overrode_grace) {
            *out_overrode_grace = true;
        }
        return grace_victim;
    }
    return kMissing;
}

std::size_t HeteroExperts::select_vram_victim_freq2q(const DeviceState & dev, ClassStorage & cls,
                                                     std::size_t il,
                                                     bool allow_grace_override,
                                                     bool * out_overrode_grace,
                                                     bool * out_cold_recycled) const {
    if (cls.protected_cap == 0) {
        return select_vram_victim_lru(dev, cls, il, allow_grace_override, out_overrode_grace, out_cold_recycled);
    }
    return freq2q_select_victim(
        cls, il, seen_gen_, current_gen_, expert_freq_, decode_steps_,
        l1l2_antipingpong_enabled_, allow_grace_override, out_overrode_grace, out_cold_recycled);
}


bool HeteroExperts::on_copy_slot_map(ggml_backend_t backend, const ggml_tensor * src,
                                     ggml_tensor * dst, ggml_cgraph * graph) {
    if (!miss_slot_map_to_layer_.empty() &&
        miss_slot_map_to_layer_.find(src) != miss_slot_map_to_layer_.end()) {
        return on_copy_miss_slot_map(backend, src, dst, graph);
    }
    const auto it = slot_map_to_layer_.find(src);
    if (it == slot_map_to_layer_.end()) {
        return false;
    }
    const auto t_entry = Clock::now();
    if (hs_warmer_active_) {
        last_p0_activity_ns_.store(steady_now_ns(), std::memory_order_release);
    }
    const std::uint64_t t_entry_ns = stage_trace_enabled_ ? steady_now_ns() : 0;
    const bool roctx_is_dec = (batch_phase_ == HeteroBatchPhase::decode);
    RoctxScope roctx_cb(roctx_range_push_fn_, roctx_range_pop_fn_,
                        roctx_enabled_ ? (roctx_is_dec ? "ppr:copy_slot_map_decode" : "ppr:copy_slot_map_prefill") : nullptr);
    const std::size_t virt_il = it->second;
    const std::size_t il = resolve_phys_layer(virt_il);
    if (!finalized_ || il >= phys_is_resident_.size() || phys_is_resident_[il]) {
        return false;
    }
    const std::size_t dev_idx = layer_owner_[il];
    auto & dev = devices_[dev_idx];
    if (il >= dev.pool_plan.layers.size()) {
        return false;
    }
    const std::size_t cid = dev.pool_plan.layers[il].class_id;
    if (cid >= dev.classes.size()) {
        return false;
    }
    auto & cls = dev.classes[cid];

    try {
        if (failed()) {
            throw Error(last_failure_, last_error_.empty() ? "HeteroExperts already in failed state" : last_error_);
        }
        // Runtime ownership integrity guard: fail closed if an external scheduler/config
        // ever attempts to run layer `il` on a backend other than its registered owner GPU.
        if (backend != dev.gpu_backend) {
            throw Error(Failure::compute,
                        "HeteroExperts: runtime backend mismatch at layer " + std::to_string(il) +
                        " (expected owner GPU " + std::to_string(dev.device_index) +
                        " '" + dev.device_info.backend_name + "')");
        }

        // Release any stale cold lease (defensive if prior graph aborted before custom op ran).
        wait_cold_nvme_wave(/*rethrow=*/false);
        cold_lease_.reset();
        cold_pending_layer_ = kMissing;
        cold_pending_count_ = 0;

        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        if (n_nodes > 0) {
            int start = last_lookup_node_idx_;
            if (start < 0 || start >= n_nodes) {
                start = 0;
            }
            for (int off = 0; off < n_nodes; ++off) {
                const int idx = (start + off < n_nodes) ? (start + off) : (start + off - n_nodes);
                const ggml_tensor * node = ggml_graph_node(graph, idx);
                if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                    lookup = node;
                    last_lookup_node_idx_ = (idx + 1 < n_nodes) ? (idx + 1) : 0;
                    break;
                }
            }
        }
        if (!lookup || !lookup->src[1]) {
            pending_dual_.active = false;
            throw Error(Failure::compute, "HeteroExperts: cannot find GET_ROWS lookup node for slot_map");
        }
        const ggml_tensor * sel = lookup->src[1];
        const std::size_t n_ids = static_cast<std::size_t>(ggml_nelements(sel));
        const std::size_t n_used = (sel->op == GGML_OP_RESHAPE && sel->src[0])
            ? static_cast<std::size_t>(sel->src[0]->ne[0])
            : source_->layer_top_k(il);
        const std::size_t n_tokens = n_used > 0 ? (n_ids / n_used) : 1;

        const std::size_t n_experts = source_->layer_experts(il);

        const bool use_async_h2d = dispatch_ops_frozen_ ? transfer_ops_.async_h2d_enabled : async_h2d_active();
        ids_buf_.resize(n_ids);
        {
            RoctxScope roctx_sync(roctx_range_push_fn_, roctx_range_pop_fn_,
                                  roctx_enabled_ ? (roctx_is_dec ? "ppr:sync_wait_decode" : "ppr:sync_wait_prefill") : nullptr);
            const bool use_pinned_ids = (pinned_ids_ptr_ != nullptr && n_ids <= pinned_ids_cap_);
            std::int32_t * ids_dst = use_pinned_ids ? pinned_ids_ptr_ : ids_buf_.data();
            ggml_ext::TransferBridge::fetch_route_and_signal_sync(
                backend, sel, ids_dst, ggml_nbytes(sel),
                nullptr, nullptr, 0,
                /*use_compute_only_sync=*/use_async_h2d);
            if (use_pinned_ids) {
                std::memcpy(ids_buf_.data(), pinned_ids_ptr_, n_ids * sizeof(std::int32_t));
            }
        }

        // Backend synchronization guarantees all prior async H2D uploads submitted on `backend`
        // (including pinned Host HS direct DMAs from previous layers) have completed.
        dev.pinned_hs_leases.clear();

        const auto t_copy_start = Clock::now();
        const std::uint64_t t_after_sync_ns = stage_trace_enabled_ ? steady_now_ns() : 0;
        const std::uint64_t sync_dt_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t_copy_start - t_entry).count());
        stats_.sync_wait_ns += sync_dt_ns;
        dev.dev_stats.sync_wait_ns += sync_dt_ns;

        // Decouple business decode phase (including multi-seq -np > 1 decode batches) from
        // single-token operator constraints (Cold-CPU, single-token router signal tap, lookahead).
        const bool is_decode_step = (batch_phase_ == HeteroBatchPhase::decode);
        const bool is_single_tok_decode = (is_decode_step && n_tokens == 1 && !spec_verify_batch_);
        current_step_is_decode_ = is_decode_step;
        freq2q_prot_promos_this_layer_ = 0;
        auto & st_bkt = is_decode_step ? stats_.stage_decode : stats_.stage_prefill;
        if (stage_trace_enabled_) {
            ++st_bkt.callbacks;
            if (!cb_seen_in_step_) {
                if (phase_start_ns_ > 0 && t_entry_ns >= phase_start_ns_) {
                    st_bkt.first_layer_gap_ns += (t_entry_ns - phase_start_ns_);
                }
                cb_seen_in_step_ = true;
            } else if (last_cb_exit_ns_ > 0 && t_entry_ns >= last_cb_exit_ns_) {
                st_bkt.inter_callback_ns += (t_entry_ns - last_cb_exit_ns_);
            }
            st_bkt.sync_wait_ns += sync_dt_ns;
            record_trace_event("sync_wait", t_entry_ns, t_after_sync_ns, il, 0, is_decode_step);
        }
        const std::uint64_t hs_hits_before = stats_.host_hs_hits;
        const std::uint64_t nvme_reads_before = stats_.nvme_reads;
        std::size_t layer_vram_hits = 0;

        if (virt_il == first_moe_virt_layer_) {
            if (is_decode_step) {
                if (last_step_was_prefill_) {
                    // Only normalize after a substantial Prefill burst (>= 128 tokens) so interleaved
                    // small prompt chunks in llama-server continuous batching (-np > 1) never repeatedly
                    // right-shift active decode streams' warm Protected experts.
                    if (prefill_tokens_since_decode_ >= 128ULL) {
                        normalize_prefill_frequencies_for_decode();
                    }
                    prefill_tokens_since_decode_ = 0;
                    last_step_was_prefill_ = false;
                }
                ++decode_steps_;
                if ((decode_steps_ & 255ULL) == 0) {
                    decay_frequencies();
                }
            } else {
                // Only count pure/prefill-heavy ubatches (n_tokens >= 16) toward burst normalization;
                // tiny mixed continuous-batch arrivals shouldn't reset warm decode Protected sets.
                if (n_tokens >= 16U) {
                    last_step_was_prefill_ = true;
                    prefill_tokens_since_decode_ += static_cast<std::uint64_t>(n_tokens);
                }
                ++prefill_steps_;
                if ((prefill_steps_ & 15ULL) == 0) {
                    decay_frequencies();
                }
            }
        }

        if (++current_gen_ == 0) {
            std::fill(seen_gen_.begin(), seen_gen_.end(), 0);
            current_gen_ = 1;
        }
        unique_experts_.clear();
        miss_plans_.clear();

        const std::size_t last_tok_begin = n_ids >= n_used ? (n_ids - n_used) : 0;
        const bool track_multi_seq = (multi_seq_place_enabled_ && is_decode_step && n_tokens > 1 && n_used > 0);
        for (std::size_t i = 0; i < n_ids; ++i) {
            const std::int32_t e = ids_buf_[i];
            if (e < 0 || static_cast<std::size_t>(e) >= n_experts) {
                throw Error(Failure::out_of_range,
                            "HeteroExperts: selected expert id out of range: " + std::to_string(e));
            }
            const auto eu = static_cast<std::size_t>(e);
            const bool in_last_tok = (i >= last_tok_begin);
            std::int32_t nonverify_sid = -1;
            if (track_multi_seq) {
                const std::size_t tok_idx = i / n_used;
                if (!row_is_spec_verify(tok_idx)) {
                    nonverify_sid = (tok_idx < batch_seq_ids_.size())
                        ? batch_seq_ids_[tok_idx]
                        : 0;
                    if (nonverify_sid < 0) {
                        nonverify_sid = 0;
                    }
                }
            }
            if (seen_gen_[eu] != current_gen_) {
                seen_gen_[eu] = current_gen_;
                batch_hits_scratch_[eu] = 1;
                batch_last_tok_scratch_[eu] = in_last_tok ? 1 : 0;
                batch_nonverify_first_seq_[eu] = nonverify_sid;
                batch_nonverify_multi_seq_[eu] = 0;
                unique_experts_.push_back(e);
            } else {
                ++batch_hits_scratch_[eu];
                if (nonverify_sid >= 0) {
                    if (batch_nonverify_first_seq_[eu] < 0) {
                        batch_nonverify_first_seq_[eu] = nonverify_sid;
                    } else if (batch_nonverify_first_seq_[eu] != nonverify_sid) {
                        batch_nonverify_multi_seq_[eu] = 1;
                    }
                }
                if (in_last_tok) {
                    batch_last_tok_scratch_[eu] = 1;
                }
            }
        }

        // During multi-token prefill, order unique experts by ascending (batch_hits, is_last_token)
        // so coldest 1-hit tail experts run in earlier waves while hottest & last-token experts
        // execute last and stay resident in VRAM and Host HS (eliminates global-LRU belt thrash).
        if (!is_decode_step && n_tokens > 1 && unique_experts_.size() > 1) {
            std::stable_sort(unique_experts_.begin(), unique_experts_.end(),
                             [&](std::int32_t a, std::int32_t b) {
                                 const auto ua = static_cast<std::size_t>(a);
                                 const auto ub = static_cast<std::size_t>(b);
                                 if (batch_hits_scratch_[ua] != batch_hits_scratch_[ub]) {
                                     return batch_hits_scratch_[ua] < batch_hits_scratch_[ub];
                                 }
                                 return batch_last_tok_scratch_[ua] < batch_last_tok_scratch_[ub];
                             });
        }

        if (is_single_tok_decode) {
            last_routed_[il].assign(ids_buf_.begin(), ids_buf_.end());
        }

        const bool is_cold_batch_decode =
            (is_decode_step && n_tokens >= 1 && n_tokens <= max_cold_batch_tokens_);
        const bool allow_cold_this_batch = (!spec_verify_batch_ || config_.spec_cold_cpu);
        const bool use_cold_cpu_this_layer =
            dev.cold_cpu_active && allow_cold_this_batch && is_cold_batch_decode &&
            host_hs_pool_ && host_hs_pool_->supports_layer(il);

        if (!use_cold_cpu_this_layer && unique_experts_.size() > cls.slots) {
            throw Error(Failure::insufficient_budget,
                        "HeteroExperts: layer " + std::to_string(il) + " batch needs " +
                        std::to_string(unique_experts_.size()) + " unique experts, GPU " +
                        std::to_string(dev.device_index) + " VRAM class holds " +
                        std::to_string(cls.slots) + " (reduce -ub or increase VRAM CS budget)");
        }

        // Pass 1: Update decayed frequencies (weighted by actual token hits in batch), touch all
        // VRAM hits, and partition misses between L2 VRAM promote, L1 promotion (GPU), or Cold-CPU.
        auto & lslots = layer_slots_[il];
        auto & lfreq = expert_freq_[il];
        auto & lcool = cs_cooldown_until_step_[il];
        const bool l2_enabled_this_layer =
            dev.elastic_kv.active() &&
            !dev.l2_entries.empty() &&
            il < l2_layer_slots_.size();
        std::size_t layer_l2_hits = 0;
        pinned_l2_this_layer_.clear();
        struct L2PinGuard {
            DeviceState & dev;
            std::vector<std::size_t> & pins;
            ~L2PinGuard() noexcept {
                for (const std::size_t idx : pins) {
                    if (idx < dev.l2_entries.size()) {
                        dev.l2_entries[idx].pinned_this_layer = false;
                    }
                }
                pins.clear();
            }
        } l2_pin_guard{dev, pinned_l2_this_layer_};
        cold_ids_scratch_.clear();
        std::size_t promo_this_layer = 0;
        std::size_t shared_gpu_promos = 0;
        const std::size_t max_shared_gpu_promos = (n_tokens > 1)
            ? std::min<std::size_t>(4, std::max<std::size_t>(1, cls.slots / 8))
            : 0;
        std::size_t hs_max_cold_slots = SIZE_MAX;
        std::size_t total_layer_vram_hits = 0;
        if (use_cold_cpu_this_layer) {
            const auto & hp = host_hs_pool_->plan();
            if (il < hp.layers.size() && hp.layers[il].class_id < hp.classes.size()) {
                const std::size_t hcap = (hp.policy == CsPolicy::fixed)
                    ? hp.layers[il].target
                    : hp.classes[hp.layers[il].class_id].slots;
                hs_max_cold_slots = hcap;
            }
            for (const std::int32_t e_i32 : unique_experts_) {
                if (lslots[static_cast<std::size_t>(e_i32)] != kMissing) {
                    ++total_layer_vram_hits;
                }
            }
        }
        const std::size_t evictable_gpu_slots =
            cls.slots > total_layer_vram_hits ? (cls.slots - total_layer_vram_hits) : 0;
        std::uint16_t cur_coldest_vram = use_cold_cpu_this_layer && cls.occupied_count >= cls.slots
            ? coldest_vram_freq(cls, il, /*respect_grace=*/true)
            : 0;
        const std::size_t hs_layer_target =
            (!is_decode_step && host_hs_pool_ && host_hs_pool_->supports_layer(il))
                ? host_hs_pool_->layer_fair_share(il)
                : 0;

        for (std::size_t u_idx = 0; u_idx < unique_experts_.size(); ++u_idx) {
            const std::int32_t e_i32 = unique_experts_[u_idx];
            const auto e = static_cast<std::size_t>(e_i32);
            const std::uint32_t hits_w = std::min<std::uint32_t>(batch_hits_scratch_[e], 64U);
            const std::uint32_t nf = static_cast<std::uint32_t>(lfreq[e]) + hits_w * 4U;
            lfreq[e] = static_cast<std::uint16_t>(nf > 65535U ? 65535U : nf);

            ++stats_.requests;
            ++dev.dev_stats.requests;
            const std::size_t s = lslots[e];
            if (s != kMissing) {
                cls.entries[s].last_use = ++clock_;
                if (cls.entries[s].reside_hits < UINT16_MAX) {
                    ++cls.entries[s].reside_hits;
                }
                maybe_promote_to_protected(dev, cls, s, il, e);
                ++stats_.vram_hits;
                stats_.vram_hit_bytes += cls.stride;
                ++dev.dev_stats.vram_hits;
                ++layer_vram_hits;
            } else if (use_cold_cpu_this_layer) {
                const bool has_free_slot = cls.occupied_count + miss_plans_.size() < cls.slots;
                const bool can_evict_gpu = miss_plans_.size() < evictable_gpu_slots;
                // v0.6.0: Same-GPU L2 VRAM hit promotes via ~30-45 us D2D swap even under Cold-CPU!
                const std::size_t l2_idx = (l2_enabled_this_layer && (has_free_slot || can_evict_gpu))
                    ? lookup_valid_l2_slot(dev, il, e)
                    : kMissing;
                if (l2_idx != kMissing) {
                    dev.l2_entries[l2_idx].pinned_this_layer = true;
                    pinned_l2_this_layer_.push_back(l2_idx);
                    ++layer_l2_hits;
                    miss_plans_.push_back(MissPlan{e, kMissing, l2_idx, false, true, false});
                    continue;
                }
                const bool high_reuse_shared = (n_tokens > 1 && batch_hits_scratch_[e] >= 3);
                // v0.6.4 Track 4A (opt-in, default OFF): True cross-sequence shared-expert placement
                // counts distinct non-verify sequence IDs (never letting same-seq verify rows pose as
                // cross-request sharing) and requires Host HS residency (0 NVMe miss).
                bool multi_seq_shared_hs = false;
                if (multi_seq_place_enabled_ && n_tokens > 1 && host_hs_pool_ && host_hs_pool_->contains(il, e)) {
                    multi_seq_shared_hs = (batch_nonverify_multi_seq_[e] != 0);
                }
                bool admit_p2 = false;
                if (!has_free_slot && can_evict_gpu && multi_seq_shared_hs && shared_gpu_promos < max_shared_gpu_promos) {
                    if (lcool[e] > decode_steps_) {
                        ++stats_.vram_promo_blocked_cooldown;
                    } else {
                        admit_p2 = true;
                        ++shared_gpu_promos;
                        ++stats_.multi_seq_placed_to_gpu;
                        ++dev.dev_stats.multi_seq_placed_to_gpu;
                    }
                } else if (!has_free_slot && can_evict_gpu && high_reuse_shared && shared_gpu_promos < max_shared_gpu_promos) {
                    // High-reuse cold expert shared by >= 3 concurrent tokens in this batch:
                    // eligible for bounded GPU VRAM execution/promotion if not in cooldown & beats coldest.
                    if (lcool[e] > decode_steps_) {
                        ++stats_.vram_promo_blocked_cooldown;
                    } else if (cur_coldest_vram == UINT16_MAX ||
                               static_cast<std::uint32_t>(lfreq[e]) <
                                   static_cast<std::uint32_t>(cur_coldest_vram) + config_.vram_promo_hysteresis) {
                        ++stats_.vram_promo_blocked_hysteresis;
                    } else {
                        admit_p2 = true;
                        ++shared_gpu_promos;
                    }
                } else if (!has_free_slot && can_evict_gpu && promo_this_layer < config_.max_promotions_per_layer && lfreq[e] >= 8) {
                    if (lcool[e] > decode_steps_) {
                        ++stats_.vram_promo_blocked_cooldown;
                    } else if (cur_coldest_vram == UINT16_MAX ||
                               static_cast<std::uint32_t>(lfreq[e]) <
                                   static_cast<std::uint32_t>(cur_coldest_vram) + config_.vram_promo_hysteresis) {
                        ++stats_.vram_promo_blocked_hysteresis;
                    } else {
                        admit_p2 = true;
                        ++promo_this_layer;
                    }
                }
                const bool hs_full = (cold_ids_scratch_.size() >= hs_max_cold_slots);
                const bool spill_hs_full = (!has_free_slot && !admit_p2 && hs_full && can_evict_gpu);
                if (has_free_slot || admit_p2 || spill_hs_full) {
                    if (admit_p2) {
                        ++stats_.vram_promotions;
                        ++dev.dev_stats.vram_promotions;
                        cur_coldest_vram = lfreq[e];
                    }
                    miss_plans_.push_back(MissPlan{e, kMissing, kMissing, admit_p2, true, false});
                } else if (!hs_full) {
                    cold_ids_scratch_.push_back(e_i32);
                } else {
                    throw Error(Failure::insufficient_budget,
                                "HeteroExperts: layer " + std::to_string(il) +
                                " concurrent decode batch exceeds combined evictable GPU VRAM slots (" +
                                std::to_string(evictable_gpu_slots) + ") and Host HS slots (" +
                                std::to_string(hs_max_cold_slots) + ")");
                }
            } else {
                // Mandatory GPU demand (prefill or Cold-CPU OFF): check L2 VRAM Cache first!
                const std::size_t l2_idx = l2_enabled_this_layer
                    ? lookup_valid_l2_slot(dev, il, e)
                    : kMissing;
                bool retain_hs = true;
                bool prefer_warm_hs = false;
                if (!is_decode_step && hs_layer_target > 0) {
                    const std::size_t rank_from_hottest = (unique_experts_.size() - 1) - u_idx;
                    if (unique_experts_.size() > hs_layer_target && rank_from_hottest >= hs_layer_target) {
                        retain_hs = false;
                    } else {
                        prefer_warm_hs = (batch_hits_scratch_[e] >= 2 || batch_last_tok_scratch_[e] != 0);
                    }
                }
                if (l2_idx != kMissing) {
                    dev.l2_entries[l2_idx].pinned_this_layer = true;
                    pinned_l2_this_layer_.push_back(l2_idx);
                    ++layer_l2_hits;
                    miss_plans_.push_back(MissPlan{e, kMissing, l2_idx, false, retain_hs, prefer_warm_hs});
                    continue;
                }
                miss_plans_.push_back(MissPlan{e, kMissing, kMissing, false, retain_hs, prefer_warm_hs});
            }
        }

        // v0.6.3 Track C1: HS-Ready dynamic cost routing.
        // Applies ONLY to experts already in Host HS & missing GPU L1 (preserving L2 D2D priority
        // and keeping NVMe misses on the two-phase NVMe -> HS -> CPU path). When a single-token
        // decode layer has zero NVMe misses and all cold candidates are HS-ready, compare total
        // Cold-CPU branch time (fixed dispatch/merge barrier + CPU DRAM-bound compute) against
        // GPU H2D promotion (exposed H2D after hot-kernel overlap + L1 eviction penalty).
        if (use_cold_cpu_this_layer && n_tokens == 1 && !cold_ids_scratch_.empty() &&
            cold_hs_cost_route_mode_ != ColdHsCostRouteMode::off &&
            host_hs_pool_ && host_hs_pool_->supports_layer(il) &&
            miss_plans_.size() + cold_ids_scratch_.size() <= evictable_gpu_slots) {
            // Strict layer-wide zero-NVMe invariant: verify BOTH already-planned non-L2 GPU misses
            // (free-slot / P2 / HS-full promotions) AND all cold candidates are resident in Host HS.
            bool all_hs_ready = true;
            for (const auto & mp : miss_plans_) {
                if (mp.l2_src_slot == kMissing && !host_hs_pool_->contains(il, mp.expert)) {
                    all_hs_ready = false;
                    break;
                }
            }
            if (all_hs_ready) {
                for (const std::int32_t cid_i32 : cold_ids_scratch_) {
                    if (!host_hs_pool_->contains(il, static_cast<std::size_t>(cid_i32))) {
                        all_hs_ready = false;
                        break;
                    }
                }
            }
            if (all_hs_ready) {
                bool route_to_gpu = (cold_hs_cost_route_mode_ == ColdHsCostRouteMode::always_on);
                if (!route_to_gpu) {
                    const double n_hs = static_cast<double>(cold_ids_scratch_.size());
                    const double exp_bytes = static_cast<double>(cls.stride);
                    // Calibrate effective host DRAM GEMV throughput from live Cold-CPU telemetry
                    // (Track A1 RX 7900 XT baseline: 49.5 GB/s = 0.0495 MB/us).
                    double dram_bytes_per_us = 48000.0; // 48 GB/s default
                    if (stats_.cold_cpu_experts >= 32U && stats_.cold_cpu_ns > 0U && cold_cpu_bytes_total_ > 0U) {
                        const double obs = (static_cast<double>(cold_cpu_bytes_total_) * 1000.0) /
                                           static_cast<double>(stats_.cold_cpu_ns);
                        dram_bytes_per_us = std::clamp(obs, 20000.0, 140000.0);
                    }
                    constexpr double kColdFixedBarrierUs = 300.0;
                    const double t_cold_us = kColdFixedBarrierUs + n_hs * (exp_bytes / dram_bytes_per_us);

                    // PCIe H2D transfer cost minus overlap hidden behind GPU hot MUL_MAT_ID,
                    // plus L1 eviction penalty scaled inversely with L1 VRAM residency.
                    constexpr double kPcieBytesPerUs = 16000.0; // ~16 GB/s PCIe Gen4 pinned H2D
                    const double hide_us = (layer_vram_hits > 0 && stats_.async_h2d_active) ? 120.0 : 0.0;
                    const double raw_h2d_us = n_hs * (exp_bytes / kPcieBytesPerUs);
                    const double exposed_h2d_us = raw_h2d_us > hide_us ? (raw_h2d_us - hide_us) : 0.0;
                    const double vram_res = total_model_experts_ > 0
                        ? (static_cast<double>(stats_.vram_slots) / static_cast<double>(total_model_experts_))
                        : 1.0;
                    const double evict_pen_per_exp = (vram_res < 0.25) ? 250.0
                        : ((vram_res < 0.50) ? 120.0 : 40.0);
                    const double t_gpu_us = exposed_h2d_us + n_hs * evict_pen_per_exp;
                    route_to_gpu = (t_gpu_us < t_cold_us);
                }
                if (route_to_gpu) {
                    for (const std::int32_t cid_i32 : cold_ids_scratch_) {
                        miss_plans_.push_back(MissPlan{
                            static_cast<std::size_t>(cid_i32), kMissing, kMissing, false, true, false});
                    }
                    stats_.cold_hs_routed_to_gpu += cold_ids_scratch_.size();
                    cold_ids_scratch_.clear();
                }
            }
        }

        const std::uint64_t t_before_miss_ns = stage_trace_enabled_ ? steady_now_ns() : 0;
        if (stage_trace_enabled_) {
            const std::uint64_t span = (t_before_miss_ns >= t_after_sync_ns) ? (t_before_miss_ns - t_after_sync_ns) : 0;
            st_bkt.plan_ns += span;
        }

        bool layer_had_host_or_nvme_miss = !cold_ids_scratch_.empty();
        bool use_layer_async_h2d = false;
        if (!miss_plans_.empty()) {
            // Pass 2a Phase 1: Select VRAM victims and issue ALL L1 -> L2 D2D demotes first,
            // BEFORE any L2 -> L1 promote or H2D upload overwrites those L1 victim slots!
            demand_miss_indices_.clear();
            bool any_l1_to_l2_demote = false;
            bool any_l2_to_l1_promote = false;
            for (std::size_t mi = 0; mi < miss_plans_.size(); ++mi) {
                auto & mp = miss_plans_[mi];
                bool overrode_grace = false;
                bool cold_recycled = false;
                const std::size_t victim = select_vram_victim(
                    dev, cls, il, /*allow_grace_override=*/true, &overrode_grace, &cold_recycled);
                if (victim == kMissing) {
                    throw Error(Failure::busy, "HeteroExperts: no evictable VRAM slot available");
                }
                if (overrode_grace) {
                    ++stats_.vram_grace_overrides;
                }
                if (cold_recycled) {
                    ++stats_.l1_cold_recycled;
                }
                auto & ent = cls.entries[victim];
                if (ent.occupied) {
                    const std::size_t ev_layer = ent.layer;
                    const std::size_t ev_expert = ent.expert;
                    const std::uint16_t ev_freq =
                        (ev_layer < expert_freq_.size() && ev_expert < expert_freq_[ev_layer].size())
                            ? expert_freq_[ev_layer][ev_expert]
                            : 0U;
                    // Exclusive L1 -> L2 D2D demote BEFORE L1[victim] is overwritten!
                    if (l2_enabled_this_layer && ev_layer < l2_layer_slots_.size() &&
                        ev_expert < l2_layer_slots_[ev_layer].size() &&
                        l2_layer_slots_[ev_layer][ev_expert] == kMissing) {
                        bool skipped_cold_demote = false;
                        const std::size_t l2_dst =
                            select_writable_l2_slot(dev, ev_freq, &skipped_cold_demote);
                        if (skipped_cold_demote) {
                            ++stats_.elastic_l2_demote_skipped_cold;
                        }
                        if (l2_dst != kMissing) {
                            auto & dst_ent = dev.l2_entries[l2_dst];
                            if (dst_ent.occupied && dst_ent.layer < l2_layer_slots_.size() &&
                                dst_ent.expert < l2_layer_slots_[dst_ent.layer].size()) {
                                l2_layer_slots_[dst_ent.layer][dst_ent.expert] = kMissing;
                                ++stats_.elastic_l2_evictions;
                            } else {
                                ++dev.l2_occupied_count;
                            }
                            const auto & sl = dev.elastic_kv.slices()[dst_ent.slice_id];
                            dst_ent.slice_gen = sl.generation;
                            dst_ent.layer = ev_layer;
                            dst_ent.expert = ev_expert;
                            dst_ent.last_use = ++clock_;
                            dst_ent.occupied = true;
                            if (dst_ent.slice_id < dev.l2_slice_dirty.size()) {
                                dev.l2_slice_dirty[dst_ent.slice_id] = 1U;
                            }
                            l2_layer_slots_[ev_layer][ev_expert] = l2_dst;
                            const bool time_demote = l2_device_timing_enabled_ && is_decode_step;
                            if (time_demote) {
                                ggml_ext::TransferBridge::device_event_timing_begin(backend);
                            }
                            const std::uint64_t dem_bytes_before = stats_.elastic_l2_demote_bytes;
                            if (d2d_copy_expert_l1_to_l2(backend, dev, cls, victim, dst_ent)) {
                                any_l1_to_l2_demote = true;
                            }
                            if (time_demote) {
                                stats_.elastic_l2_decode_demote_dev_ns +=
                                    ggml_ext::TransferBridge::device_event_timing_end_ns(backend);
                            }
                            ++stats_.elastic_l2_demotes;
                            if (is_decode_step) {
                                ++stats_.elastic_l2_decode_demotes;
                                stats_.elastic_l2_decode_demote_bytes +=
                                    (stats_.elastic_l2_demote_bytes - dem_bytes_before);
                            }
                        }
                    }
                    layer_slots_[ev_layer][ev_expert] = kMissing;
                    phys_slot_maps_[ev_layer][ev_expert] = static_cast<std::int32_t>(cls.guard_slot);
                    if (ent.protected_hot) {
                        if (cls.protected_count > 0) {
                            --cls.protected_count;
                        }
                        cls.invalidate_weakest_prot();
                    } else {
                        cls.remove_prob_slot(victim);
                    }
                    if ((use_cold_cpu_this_layer ||
                         (is_decode_step && freq2q_evict_cooldown_explicit_)) &&
                        config_.vram_evict_cooldown_steps > 0 &&
                        ev_layer < cs_cooldown_until_step_.size() &&
                        ev_expert < cs_cooldown_until_step_[ev_layer].size()) {
                        cs_cooldown_until_step_[ev_layer][ev_expert] =
                            decode_steps_ + config_.vram_evict_cooldown_steps;
                    }
                    if (use_cold_cpu_this_layer && config_.hs_cold_warm_tiering && host_hs_pool_ &&
                        host_hs_pool_->hint_promote_to_warm(ev_layer, ev_expert)) {
                        ++stats_.hs_promoted_to_warm;
                    }
                    if (is_decode_step && ev_layer < last_l1_evict_step_.size() &&
                        ev_expert < last_l1_evict_step_[ev_layer].size()) {
                        last_l1_evict_step_[ev_layer][ev_expert] = decode_steps_;
                    }
                    ++stats_.vram_evictions;
                    ++dev.dev_stats.vram_evictions;
                } else {
                    ++cls.occupied_count;
                }
                ent.layer = il;
                ent.expert = mp.expert;
                ent.last_use = ++clock_;
                const bool is_l2_promote = (mp.l2_src_slot != kMissing);
                ent.reside_hits = is_l2_promote ? 2U : 1U;
                std::uint64_t grace_until = 0;
                if (mp.is_p2_promotion && config_.vram_promo_grace_steps > 0) {
                    grace_until = decode_steps_ + config_.vram_promo_grace_steps;
                } else if (l1l2_antipingpong_enabled_ && is_decode_step && is_l2_promote) {
                    grace_until = decode_steps_ + 2U;
                }
                ent.grace_until_step = grace_until;
                ent.occupied = true;
                ent.protected_hot = false;
                cls.add_prob_slot(victim);
                lslots[mp.expert] = victim;
                phys_slot_maps_[il][mp.expert] = static_cast<std::int32_t>(victim);
                mp.victim = victim;
                maybe_promote_to_protected(dev, cls, victim, il, mp.expert);
                if (use_cold_cpu_this_layer && config_.hs_cold_warm_tiering && host_hs_pool_ &&
                    host_hs_pool_->hint_demote_to_cold(il, mp.expert)) {
                    ++stats_.hs_demoted_to_cold;
                }

                if (mp.l2_src_slot == kMissing) {
                    demand_miss_indices_.push_back(mi);
                }
            }

            // Phase 1 -> Phase 2 memory visibility barrier (no-op on HIP/CUDA; GPU pipelineBarrier on Vulkan):
            // guarantees all L1 -> L2 demote reads complete BEFORE L2 -> L1 promotes or H2Ds overwrite L1[victim]!
            if (any_l1_to_l2_demote) {
                ggml_ext::TransferBridge::d2d_barrier(backend);
            }

            // Pass 2a Phase 2: Issue ALL L2 -> L1 D2D promotes on compute_stream.
            for (std::size_t mi = 0; mi < miss_plans_.size(); ++mi) {
                auto & mp = miss_plans_[mi];
                if (mp.l2_src_slot == kMissing) {
                    continue;
                }
                auto & src_ent = dev.l2_entries[mp.l2_src_slot];
                if (dev.elastic_kv.validate_slice_access(src_ent.slice_id, src_ent.slice_gen)) {
                    const bool time_promote = l2_device_timing_enabled_ && is_decode_step;
                    if (time_promote) {
                        ggml_ext::TransferBridge::device_event_timing_begin(backend);
                    }
                    const std::uint64_t pro_bytes_before = stats_.elastic_l2_promote_bytes;
                    if (d2d_copy_expert_l2_to_l1(backend, dev, cls, src_ent, mp.victim)) {
                        any_l2_to_l1_promote = true;
                    }
                    if (time_promote) {
                        stats_.elastic_l2_decode_promote_dev_ns +=
                            ggml_ext::TransferBridge::device_event_timing_end_ns(backend);
                    }
                    l2_layer_slots_[il][mp.expert] = kMissing;
                    src_ent.occupied = false;
                    src_ent.layer = kMissing;
                    if (dev.l2_occupied_count > 0) {
                        --dev.l2_occupied_count;
                    }
                    ++stats_.elastic_l2_hits;
                    if (is_decode_step) {
                        ++stats_.elastic_l2_decode_promotes;
                        stats_.elastic_l2_decode_promote_bytes +=
                            (stats_.elastic_l2_promote_bytes - pro_bytes_before);
                        if (il < last_l1_evict_step_.size() &&
                            mp.expert < last_l1_evict_step_[il].size()) {
                            const std::uint64_t prev_ev = last_l1_evict_step_[il][mp.expert];
                            if (prev_ev > 0 && decode_steps_ >= prev_ev && (decode_steps_ - prev_ev) <= 4ULL) {
                                ++stats_.elastic_l2_pingpong_promotes;
                            }
                        }
                    }
                } else {
                    // Defensive fail-closed fallback: treat stale L2 entry as a normal demand miss.
                    mp.l2_src_slot = kMissing;
                    demand_miss_indices_.push_back(mi);
                }
            }

            if (!demand_miss_indices_.empty()) {
                layer_had_host_or_nvme_miss = true;
            }

            // v0.6.2 Step 5b: Dynamic per-layer async_h2d routing for dGPU Vulkan.
            // Small Host-RAM misses stay inline on compute_queue (avoiding RADV cross-queue
            // timeline semaphore + dual-branch mul_mat_id tax), while heavy misses (>= min_bytes)
            // or Disk-Bound NVMe layers overlap on dedicated transfer_queue + dual branch.
            const bool backend_dyn_h2d =
                use_async_h2d && ggml_ext::TransferBridge::backend_async_h2d_uses_dynamic_threshold(backend);
            bool layer_has_nvme_miss = false;
            if (backend_dyn_h2d && !demand_miss_indices_.empty() && vk_async_h2d_min_bytes_ > 0) {
                const bool has_hs = (host_hs_pool_ && host_hs_pool_->supports_layer(il));
                if (!has_hs) {
                    layer_has_nvme_miss = true;
                } else {
                    for (const std::size_t mi : demand_miss_indices_) {
                        if (!host_hs_pool_->contains_or_inflight(il, miss_plans_[mi].expert)) {
                            layer_has_nvme_miss = true;
                            break;
                        }
                    }
                }
            }
            const std::uint64_t layer_miss_bytes =
                static_cast<std::uint64_t>(demand_miss_indices_.size()) * static_cast<std::uint64_t>(cls.stride);
            use_layer_async_h2d = decide_layer_async_h2d(
                use_async_h2d, backend_dyn_h2d, layer_miss_bytes, layer_has_nvme_miss, vk_async_h2d_min_bytes_);
            if (backend_dyn_h2d && !demand_miss_indices_.empty()) {
                if (use_layer_async_h2d) {
                    ++stats_.vk_async_h2d_transfer_layers;
                } else {
                    ++stats_.vk_async_h2d_compute_layers;
                }
            }

            // Phase 2 -> Compute memory visibility barrier (no-op on HIP/CUDA; GPU pipelineBarrier on Vulkan):
            // guarantees L2 -> L1 D2D writes are visible to mul_mat_id shader reads!
            if (any_l2_to_l1_promote) {
                ggml_ext::TransferBridge::d2d_barrier(backend);
            }

            // WAR-hazard barrier: if any L1->L2 demote ran on compute_stream AND H2D will
            // overwrite an L1 victim slot on a separate transfer queue/stream, order H2D AFTER compute!
            if (any_l1_to_l2_demote && !demand_miss_indices_.empty()) {
                ggml_ext::TransferBridge::wait_compute_for_h2d(backend, use_layer_async_h2d);
            }

            // Mechanism 2 (Level-B Hot VRAM || Miss Cold H2D dual branch):
            // When this layer has a dual-branch decode graph AND PARTIAL_HIT (both VRAM hits
            // and GPU misses), launch zero-copy pinned-HS misses immediately on ppr_h2d_stream,
            // upload hot_slot_map WITHOUT syncing ppr_h2d_stream, and return so GPU Split B
            // (Hot VRAM experts) executes concurrently with Callback 2's HS/NVMe + H2D wave!
            const bool has_dual_graph =
                (virt_il < miss_branch_nodes_.size() && !miss_branch_nodes_[virt_il].empty());
            const bool has_h2d_misses = !demand_miss_indices_.empty();
            const bool has_hits = (layer_vram_hits + layer_l2_hits > 0);
            const bool engage_dual_branch =
                (dispatch_ops_frozen_ && transfer_ops_.should_engage_dual_branch != nullptr)
                    ? transfer_ops_.should_engage_dual_branch(
                          &transfer_ops_, has_dual_graph, use_layer_async_h2d,
                          is_decode_step, has_hits, has_h2d_misses)
                    : (async_dual_branch_mode_ != AsyncOverlapMode::off &&
                       has_dual_graph && use_layer_async_h2d && is_decode_step &&
                       has_hits && has_h2d_misses);

            if (engage_dual_branch) {
                // Fast-path: submit already-ready pinned Host HS direct DMAs immediately onto
                // ppr_h2d_stream (~10 us CPU enqueue) before Split B launches on compute_stream!
                if (!demand_miss_indices_.empty() &&
                    !pinned_hs_spans_.empty() && host_hs_pool_ && host_hs_pool_->supports_layer(il)) {
                    const std::size_t hs_cid = host_hs_pool_->plan().layers[il].class_id;
                    if (hs_cid < pinned_hs_class_ranges_.size()) {
                        struct PinnedFilterCtx {
                            const std::array<std::vector<PinnedHsRoleRange>, 3> * ranges;
                            const std::array<std::size_t, 3> * role_bytes;
                        };
                        const PinnedFilterCtx fctx{&pinned_hs_class_ranges_[hs_cid], &cls.role_bytes};
                        const SlotPool::ReadPinFilterFn filter_fn =
                            [](const std::array<const unsigned char *, 3> & ptrs, void * ud) noexcept -> bool {
                                const auto * ctx = static_cast<const PinnedFilterCtx *>(ud);
                                for (std::size_t r = 0; r < 3; ++r) {
                                    const std::size_t rb = (*ctx->role_bytes)[r];
                                    if (rb == 0) continue;
                                    const auto & bands = (*ctx->ranges)[r];
                                    const unsigned char * p = ptrs[r];
                                    if (!p || bands.empty()) return false;
                                    auto it_b = std::upper_bound(
                                        bands.begin(), bands.end(), p,
                                        [](const unsigned char * ptr, const PinnedHsRoleRange & rg) noexcept {
                                            return ptr < rg.begin;
                                        });
                                    if (it_b == bands.begin()) return false;
                                    const auto & rg = *std::prev(it_b);
                                    if (p < rg.begin || p + rb > rg.end) return false;
                                }
                                return true;
                            };
                        const std::size_t max_direct_pins = std::max<std::size_t>(16u, stats_.host_hs_slots / 8u);
                        if (dev.pinned_hs_leases.size() < max_direct_pins) {
                            dev.pinned_hs_leases.reserve(std::min<std::size_t>(
                                max_direct_pins,
                                dev.pinned_hs_leases.size() + demand_miss_indices_.size()));
                        }
                        std::size_t write_idx = 0;
                        for (std::size_t read_idx = 0; read_idx < demand_miss_indices_.size(); ++read_idx) {
                            const std::size_t mi = demand_miss_indices_[read_idx];
                            const auto & mp = miss_plans_[mi];
                            bool handled_direct = false;
                            if (dev.pinned_hs_leases.size() < max_direct_pins) {
                                std::array<const unsigned char *, 3> pinned_ptrs{};
                                auto pin_lease = host_hs_pool_->try_pin_ready_read(
                                    il, mp.expert, pinned_ptrs, filter_fn, const_cast<PinnedFilterCtx *>(&fctx));
                                if (pin_lease.valid()) {
                                    dev.pinned_hs_leases.push_back(std::move(pin_lease));
                                    for (std::size_t r = 0; r < 3; ++r) {
                                        if (cls.role_bytes[r] == 0) continue;
                                        ggml_ext::TransferBridge::upload_expert_role(
                                            backend, cls.banks[r], pinned_ptrs[r],
                                            mp.victim * cls.role_bytes[r], cls.role_bytes[r],
                                            dev.is_metal_uma, false, /*use_async_h2d=*/true);
                                        for (std::size_t k = 0; k < 2; ++k) {
                                            if (!cls.scale_banks[r][k]) continue;
                                            const std::size_t sbytes = cls.scale_rows[r][k] * sizeof(float);
                                            const float * sptr = source_->expert_scale_ptr(
                                                il, mp.expert, roles[r], static_cast<ScaleKind>(k));
                                            ggml_ext::TransferBridge::upload_scale_slice(
                                                backend, cls.scale_banks[r][k], sptr, mp.victim * sbytes, sbytes,
                                                dev.is_metal_uma, /*use_async_h2d=*/true);
                                            stats_.h2d_bytes += sbytes;
                                            dev.dev_stats.h2d_bytes += sbytes;
                                        }
                                    }
                                    ++stats_.host_hs_hits;
                                    ++stats_.pinned_hs_direct_hits;
                                    stats_.pinned_hs_direct_bytes += cls.stride;
                                    stats_.h2d_bytes += cls.stride;
                                    dev.dev_stats.h2d_bytes += cls.stride;
                                    handled_direct = true;
                                }
                            }
                            if (!handled_direct) {
                                demand_miss_indices_[write_idx++] = mi;
                            }
                        }
                        demand_miss_indices_.resize(write_idx);
                    }
                }

                // Build disjoint hot_sm (hits -> slot, misses/cold-cpu -> guard_slot)
                // and miss_sm (misses -> victim, hits/cold-cpu -> guard_slot).
                const auto guard_i32 = static_cast<std::int32_t>(cls.guard_slot);
                hot_sm_scratch_ = phys_slot_maps_[il];
                miss_sm_scratch_.assign(phys_slot_maps_[il].size(), guard_i32);
                for (const auto & mp : miss_plans_) {
                    if (mp.l2_src_slot != kMissing) {
                        // Already promoted L2 -> L1 on compute_stream before Split B runs!
                        continue;
                    }
                    hot_sm_scratch_[mp.expert] = guard_i32;
                    miss_sm_scratch_[mp.expert] = static_cast<std::int32_t>(mp.victim);
                }

                // Flush any queued fast-path H2Ds in one batched submit so transfer queue
                // starts DMA concurrently while Split B executes Hot VRAM experts!
                ggml_ext::TransferBridge::flush_h2d(backend, /*use_async_h2d=*/true);

                // Upload hot_sm to compute_stream WITHOUT waiting on ppr_h2d_stream!
                std::int32_t * sm_src = (virt_il < pinned_slotmap_ptrs_.size() && pinned_slotmap_ptrs_[virt_il] != nullptr)
                                            ? pinned_slotmap_ptrs_[virt_il]
                                            : host_slot_map_ptrs_[virt_il];
                std::memcpy(sm_src, hot_sm_scratch_.data(),
                            hot_sm_scratch_.size() * sizeof(std::int32_t));
                ggml_ext::TransferBridge::upload_slot_map(
                    backend, dst, sm_src, ggml_nbytes(dst), dev.is_metal_uma);

                if (config_.route_observer) {
                    notify_route_observer_non_verify(virt_il, n_tokens, n_used, ids_buf_.data());
                }

                // Hand off remaining miss wave + sync_transfer_to_compute + Cold-CPU to Callback 2!
                pending_dual_ = PendingDualBranchState{};
                pending_dual_.active = true;
                pending_dual_.virt_il = virt_il;
                pending_dual_.il = il;
                pending_dual_.dev_idx = dev_idx;
                pending_dual_.cid = cid;
                pending_dual_.use_cold_cpu_this_layer = use_cold_cpu_this_layer;
                pending_dual_.is_decode_step = is_decode_step;
                pending_dual_.is_single_tok_decode = is_single_tok_decode;
                pending_dual_.roctx_is_dec = roctx_is_dec;
                pending_dual_.n_tokens = n_tokens;
                pending_dual_.n_used = n_used;
                pending_dual_.n_ids = n_ids;
                pending_dual_.n_experts = n_experts;
                pending_dual_.layer_vram_hits = layer_vram_hits;
                pending_dual_.layer_had_host_or_nvme_miss = layer_had_host_or_nvme_miss;
                pending_dual_.hs_hits_before = hs_hits_before;
                pending_dual_.nvme_reads_before = nvme_reads_before;
                pending_dual_.t_before_miss_ns = t_before_miss_ns;

                const std::uint64_t copy_dt_ns = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t_copy_start).count());
                stats_.copy_ns += copy_dt_ns;
                dev.dev_stats.copy_ns += copy_dt_ns;
                if (is_decode_step) {
                    stats_.prepare_decode_ns += copy_dt_ns;
                }
                return true;
            }

            if (!demand_miss_indices_.empty()) {
                bool any_nvme_this_layer = false;
                execute_demand_miss_uploads(
                    backend, il, dev_idx, cid, is_decode_step, roctx_is_dec,
                    use_layer_async_h2d, t_before_miss_ns, st_bkt, any_nvme_this_layer);
                (void) any_nvme_this_layer;
            } else if (stage_trace_enabled_) {
                const std::uint64_t t_after_pf = steady_now_ns();
                if (t_after_pf >= t_before_miss_ns) {
                    st_bkt.plan_ns += (t_after_pf - t_before_miss_ns);
                }
            }
        }

        // Single-branch execution (100% hit, 100% miss, prefill, or non-async-H2D):
        // if a dual-branch graph is bound for this layer, dynamically skip its Miss branch!
        pending_dual_.active = false;
        if (virt_il < miss_branch_nodes_.size() && !miss_branch_nodes_[virt_il].empty()) {
            if (is_decode_step) {
                if (miss_plans_.empty()) {
                    ++stats_.dual_branch_skipped_hit;
                } else {
                    ++stats_.dual_branch_skipped_full_miss;
                }
            }
            if constexpr (ggml_ext::SchedBridge::has_conditional_skip_node()) {
                if (sched_ != nullptr) {
                    for (const auto * node : miss_branch_nodes_[virt_il]) {
                        ggml_ext::SchedBridge::set_node_skipped(sched_, node, true);
                    }
                }
            }
        }

        // Always snapshot phys_slot_maps_[il] into pinned DMA mirror (if available) and upload onto GPU dst.
        const std::uint64_t t_sm0 = stage_trace_enabled_ ? steady_now_ns() : 0;
        {
            RoctxScope roctx_sm(roctx_range_push_fn_, roctx_range_pop_fn_,
                                roctx_enabled_ ? (roctx_is_dec ? "ppr:slotmap_upload_decode" : "ppr:slotmap_upload_prefill") : nullptr);
            std::int32_t * sm_src = (virt_il < pinned_slotmap_ptrs_.size() && pinned_slotmap_ptrs_[virt_il] != nullptr)
                                        ? pinned_slotmap_ptrs_[virt_il]
                                        : host_slot_map_ptrs_[virt_il];
            std::memcpy(sm_src, phys_slot_maps_[il].data(),
                        phys_slot_maps_[il].size() * sizeof(std::int32_t));
            ggml_ext::TransferBridge::upload_slot_map(
                backend, dst, sm_src, ggml_nbytes(dst), dev.is_metal_uma);
            ggml_ext::TransferBridge::sync_transfer_to_compute(backend, use_layer_async_h2d);
        }
        if (stage_trace_enabled_) {
            const std::uint64_t t_sm1 = steady_now_ns();
            st_bkt.slotmap_upload_ns += (t_sm1 >= t_sm0) ? (t_sm1 - t_sm0) : 0;
            record_trace_event("slotmap_upload", t_sm0, t_sm1, il, 0, is_decode_step);
        }

        if (config_.route_observer) {
            notify_route_observer_non_verify(virt_il, n_tokens, n_used, ids_buf_.data());
        }

        launch_cold_cpu_and_finish_layer(
            virt_il, il, dev_idx, cid, use_cold_cpu_this_layer,
            is_decode_step, is_single_tok_decode, n_tokens, n_used, n_ids, n_experts,
            layer_vram_hits, layer_had_host_or_nvme_miss, hs_hits_before, nvme_reads_before, st_bkt);

        ++stats_.copy_callbacks;
        const std::uint64_t copy_dt_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t_copy_start).count());
        if (stage_trace_enabled_) {
            last_cb_exit_ns_ = steady_now_ns();
        }
        stats_.copy_ns += copy_dt_ns;
        dev.dev_stats.copy_ns += copy_dt_ns;
        if (is_decode_step) {
            stats_.prepare_decode_ns += copy_dt_ns;
            ++stats_.prepare_decode_groups;
        } else {
            stats_.prepare_prefill_ns += copy_dt_ns;
            ++stats_.prepare_prefill_groups;
        }
        if constexpr (ggml_ext::SchedBridge::has_conditional_skip_node()) {
            if (sched_ != nullptr) {
                ggml_ext::SchedBridge::query_stats(sched_, sched_skipped_splits_, sched_skipped_nodes_);
            }
        }
        return true;
    } catch (const Error & err) {
        ggml_ext::SchedBridge::signal_copy_abort(sched_);
        pending_dual_.active = false;
        wait_cold_nvme_wave(false);
        if (!dev.pinned_hs_leases.empty() && backend) {
            ggml_backend_synchronize(backend);
        }
        dev.pinned_hs_leases.clear();
        cold_lease_.reset();
        cold_pending_layer_ = kMissing;
        cold_pending_count_ = 0;
        has_failure_ = true;
        last_failure_ = err.failure;
        last_error_ = err.what();
        ++stats_.groups_failed;
        std::fprintf(stderr, "[ppr-hetero] ERROR at layer %zu: %s\n", il, last_error_.c_str());
        if constexpr (ggml_ext::SchedBridge::has_copy_abort_status()) {
            if (sched_ != nullptr) {
                return true;
            }
        }
        throw;
    } catch (const std::exception & err) {
        ggml_ext::SchedBridge::signal_copy_abort(sched_);
        pending_dual_.active = false;
        wait_cold_nvme_wave(false);
        if (!dev.pinned_hs_leases.empty() && backend) {
            ggml_backend_synchronize(backend);
        }
        dev.pinned_hs_leases.clear();
        cold_lease_.reset();
        cold_pending_layer_ = kMissing;
        cold_pending_count_ = 0;
        has_failure_ = true;
        last_failure_ = Failure::compute;
        last_error_ = err.what();
        ++stats_.groups_failed;
        std::fprintf(stderr, "[ppr-hetero] ERROR at layer %zu: %s\n", il, last_error_.c_str());
        if constexpr (ggml_ext::SchedBridge::has_copy_abort_status()) {
            if (sched_ != nullptr) {
                return true;
            }
        }
        throw;
    }
}

void HeteroExperts::execute_demand_miss_uploads(ggml_backend_t backend,
                                                std::size_t il,
                                                std::size_t dev_idx,
                                                std::size_t cid,
                                                bool is_decode_step,
                                                bool roctx_is_dec,
                                                bool use_async_h2d,
                                                std::uint64_t t_before_miss_ns,
                                                HeteroStageTraceBuckets & st_bkt,
                                                bool & any_nvme_this_layer) {
    auto & dev = devices_[dev_idx];
    auto & cls = dev.classes[cid];
    const std::size_t active_roles = source_->active_role_count(il);

    std::uint64_t h2d_sub_this_cb_ns = 0;
    std::uint64_t verify_this_cb_ns = 0;
    std::uint64_t demand_wave_this_cb_ns = 0;
    const std::uint64_t t_dem0 = stage_trace_enabled_ ? steady_now_ns() : 0;
    if (stage_trace_enabled_ && t_dem0 >= t_before_miss_ns) {
        st_bkt.plan_ns += (t_dem0 - t_before_miss_ns);
    }
    RoctxScope roctx_dem(roctx_range_push_fn_, roctx_range_pop_fn_,
                         roctx_enabled_ ? (roctx_is_dec ? "ppr:demand_io_decode" : "ppr:demand_io_prefill") : nullptr);
    bool verified_pre = false;
    auto ensure_pre_verified = [&]() {
        if (!verified_pre) {
            const std::uint64_t tv0 = stage_trace_enabled_ ? steady_now_ns() : 0;
            source_->verify_identity();
            if (stage_trace_enabled_) {
                const std::uint64_t tv1 = steady_now_ns();
                verify_this_cb_ns += (tv1 >= tv0) ? (tv1 - tv0) : 0;
            }
            verified_pre = true;
        }
    };
    auto submit_h2d_role = [&](const MissPlan & mp_item, std::size_t r, const unsigned char * rptr) {
        if (cls.role_bytes[r] == 0) return;
        const std::uint64_t th0 = stage_trace_enabled_ ? steady_now_ns() : 0;
        const std::size_t slot_off = mp_item.victim * cls.role_bytes[r];
        const bool already_in_metal_bank =
            cls.metal_direct_shared &&
            cls.metal_role_ptrs[r] != nullptr &&
            rptr == (cls.metal_role_ptrs[r] + slot_off);
        ggml_ext::TransferBridge::upload_expert_role(
            backend, cls.banks[r], rptr, slot_off, cls.role_bytes[r],
            dev.is_metal_uma, already_in_metal_bank, use_async_h2d);
        for (std::size_t k = 0; k < 2; ++k) {
            if (!cls.scale_banks[r][k]) continue;
            const std::size_t sbytes = cls.scale_rows[r][k] * sizeof(float);
            const float * sptr = source_->expert_scale_ptr(
                il, mp_item.expert, roles[r], static_cast<ScaleKind>(k));
            ggml_ext::TransferBridge::upload_scale_slice(
                backend, cls.scale_banks[r][k], sptr, mp_item.victim * sbytes, sbytes,
                dev.is_metal_uma, use_async_h2d);
            stats_.h2d_bytes += sbytes;
            dev.dev_stats.h2d_bytes += sbytes;
        }
        if (stage_trace_enabled_) {
            const std::uint64_t th1 = steady_now_ns();
            h2d_sub_this_cb_ns += (th1 >= th0) ? (th1 - th0) : 0;
        }
    };
    auto submit_h2d_expert_masked = [&](const MissPlan & mp_item,
                                        const std::array<unsigned char *, 3> & rptrs,
                                        std::uint8_t already_mask) {
        RoctxScope roctx_h2d(roctx_range_push_fn_, roctx_range_pop_fn_,
                             roctx_enabled_ ? (roctx_is_dec ? "ppr:h2d_submit_decode" : "ppr:h2d_submit_prefill") : nullptr);
        for (std::size_t r = 0; r < 3; ++r) {
            if (cls.role_bytes[r] == 0) continue;
            if ((already_mask & static_cast<std::uint8_t>(1U << r)) != 0) continue;
            submit_h2d_role(mp_item, r, rptrs[r]);
        }
    };

    const std::size_t orig_demand_misses = demand_miss_indices_.size();

    // Direction 3: Zero-copy direct H2D DMA from bounded pinned Host HS slots.
    if (!pinned_hs_spans_.empty() && host_hs_pool_ && host_hs_pool_->supports_layer(il)) {
        const std::size_t hs_cid = host_hs_pool_->plan().layers[il].class_id;
        if (hs_cid < pinned_hs_class_ranges_.size()) {
            struct PinnedFilterCtx {
                const std::array<std::vector<PinnedHsRoleRange>, 3> * ranges;
                const std::array<std::size_t, 3> * role_bytes;
            };
            const PinnedFilterCtx fctx{&pinned_hs_class_ranges_[hs_cid], &cls.role_bytes};
            const SlotPool::ReadPinFilterFn filter_fn =
                [](const std::array<const unsigned char *, 3> & ptrs, void * ud) noexcept -> bool {
                    const auto * ctx = static_cast<const PinnedFilterCtx *>(ud);
                    for (std::size_t r = 0; r < 3; ++r) {
                        const std::size_t rb = (*ctx->role_bytes)[r];
                        if (rb == 0) continue;
                        const auto & bands = (*ctx->ranges)[r];
                        const unsigned char * p = ptrs[r];
                        if (!p || bands.empty()) return false;
                        auto it = std::upper_bound(
                            bands.begin(), bands.end(), p,
                            [](const unsigned char * ptr, const PinnedHsRoleRange & rg) noexcept {
                                return ptr < rg.begin;
                            });
                        if (it == bands.begin()) return false;
                        const auto & rg = *std::prev(it);
                        if (p < rg.begin || p + rb > rg.end) return false;
                    }
                    return true;
                };
            const std::size_t max_direct_pins = std::max<std::size_t>(16u, stats_.host_hs_slots / 8u);
            if (dev.pinned_hs_leases.size() < max_direct_pins) {
                dev.pinned_hs_leases.reserve(std::min<std::size_t>(
                    max_direct_pins,
                    dev.pinned_hs_leases.size() + demand_miss_indices_.size()));
            }
            std::size_t write_idx = 0;
            for (std::size_t read_idx = 0; read_idx < demand_miss_indices_.size(); ++read_idx) {
                const std::size_t mi = demand_miss_indices_[read_idx];
                const auto & mp = miss_plans_[mi];
                bool handled_direct = false;
                if (dev.pinned_hs_leases.size() < max_direct_pins) {
                    std::array<const unsigned char *, 3> pinned_ptrs{};
                    auto pin_lease = host_hs_pool_->try_pin_ready_read(
                        il, mp.expert, pinned_ptrs, filter_fn, const_cast<PinnedFilterCtx *>(&fctx));
                    if (pin_lease.valid()) {
                        const std::array<unsigned char *, 3> dma_ptrs{
                            const_cast<unsigned char *>(pinned_ptrs[0]),
                            const_cast<unsigned char *>(pinned_ptrs[1]),
                            const_cast<unsigned char *>(pinned_ptrs[2]),
                        };
                        dev.pinned_hs_leases.push_back(std::move(pin_lease));
                        submit_h2d_expert_masked(mp, dma_ptrs, 0);
                        ++stats_.host_hs_hits;
                        ++stats_.pinned_hs_direct_hits;
                        stats_.pinned_hs_direct_bytes += cls.stride;
                        stats_.h2d_bytes += cls.stride;
                        dev.dev_stats.h2d_bytes += cls.stride;
                        handled_direct = true;
                    }
                }
                if (!handled_direct) {
                    demand_miss_indices_[write_idx++] = mi;
                }
            }
            demand_miss_indices_.resize(write_idx);
        }
    }

    const bool use_metal_direct_wave = cls.metal_direct_shared;
    auto item_role_ptrs = [&](std::size_t slot_idx, const MissPlan & mp_item) -> std::array<unsigned char *, 3> {
        if (use_metal_direct_wave) {
            return {
                cls.metal_role_ptrs[0] ? (cls.metal_role_ptrs[0] + mp_item.victim * cls.role_bytes[0]) : nullptr,
                cls.metal_role_ptrs[1] ? (cls.metal_role_ptrs[1] + mp_item.victim * cls.role_bytes[1]) : nullptr,
                cls.metal_role_ptrs[2] ? (cls.metal_role_ptrs[2] + mp_item.victim * cls.role_bytes[2]) : nullptr,
            };
        }
        unsigned char * st_ptr = staging_base_ + slot_idx * staging_slot_stride_;
        return {
            st_ptr,
            st_ptr + cls.role_bytes[0],
            st_ptr + cls.role_bytes[0] + cls.role_bytes[1],
        };
    };

    for (std::size_t base = 0; base < demand_miss_indices_.size(); base += demand_slots_) {
        if (base > 0 && !use_metal_direct_wave) {
            ggml_backend_synchronize(backend);
            dev.pinned_hs_leases.clear();
        }
        const std::size_t wcount = std::min(demand_slots_, demand_miss_indices_.size() - base);
        wave_use_metal_direct_ = use_metal_direct_wave;
        if (use_metal_direct_wave) {
            for (std::size_t i = 0; i < wcount; ++i) {
                const auto & mp = miss_plans_[demand_miss_indices_[base + i]];
                wave_metal_dst_ptrs_[i] = item_role_ptrs(i, mp);
            }
        }

        if (worker_count_ > 0) {
            wave_tasks_.clear();
            const bool split_hs_roles = (worker_count_ >= 2 && cls.stride >= (4ULL << 20));
            std::vector<WaveTask> hs_tasks;
            hs_tasks.reserve(split_hs_roles ? (wcount * 3) : wcount);
            bool wave_has_nvme = false;
            std::size_t wave_nvme_exps = 0;

            for (std::size_t i = 0; i < wcount; ++i) {
                const auto & mp = miss_plans_[demand_miss_indices_[base + i]];
                wave_ready_[i].store(0, std::memory_order_relaxed);
                wave_role_ready_mask_[i].store(0, std::memory_order_relaxed);
                wave_from_hs_[i].store(0, std::memory_order_relaxed);
                wave_issued_[i] = 0;
                wave_role_issued_[i] = 0;
                wave_retain_leases_[i].rollback();

                const bool in_hs = host_hs_pool_ && host_hs_pool_->supports_layer(il) &&
                                   host_hs_pool_->contains_or_inflight(il, mp.expert);
                if (in_hs) {
                    wave_from_hs_[i].store(1, std::memory_order_relaxed);
                    if (split_hs_roles) {
                        const auto act_r = static_cast<std::uint8_t>(source_->active_role_count(il));
                        wave_roles_left_[i].store(act_r, std::memory_order_relaxed);
                        for (std::size_t r = 0; r < 3; ++r) {
                            if (cls.role_bytes[r] == 0) continue;
                            hs_tasks.push_back(WaveTask{i, i, mp.expert, 1, static_cast<std::uint8_t>(r), nullptr});
                        }
                    } else {
                        wave_roles_left_[i].store(1, std::memory_order_relaxed);
                        hs_tasks.push_back(WaveTask{i, i, mp.expert, 1, 3, nullptr});
                    }
                } else {
                    wave_has_nvme = true;
                    ++wave_nvme_exps;
                    if (mp.retain_hs && host_hs_pool_ && host_hs_pool_->supports_layer(il)) {
                        wave_retain_leases_[i] =
                            host_hs_pool_->acquire_retain_slot(il, mp.expert, mp.prefer_warm_hs);
                    }
                    const auto act_r = static_cast<std::uint8_t>(source_->active_role_count(il));
                    wave_roles_left_[i].store(act_r, std::memory_order_relaxed);
                    for (std::size_t r = 0; r < 3; ++r) {
                        if (cls.role_bytes[r] == 0) continue;
                        wave_tasks_.push_back(
                            WaveTask{i, i, mp.expert, 0, static_cast<std::uint8_t>(r), nullptr});
                    }
                }
            }

            if (wave_has_nvme) {
                ensure_pre_verified();
            }
            struct DemandP0Guard {
                HeteroExperts * self;
                std::atomic<std::uint32_t> & active;
                std::uint64_t t0;
                std::size_t nvme_exps;
                bool engaged;
                bool record_decode_stats;
                DemandP0Guard(HeteroExperts * s,
                              std::atomic<std::uint32_t> & a,
                              std::size_t nex, bool on, bool rec_dec) noexcept
                    : self(s), active(a),
                      t0((on && rec_dec) ? steady_now_ns() : 0), nvme_exps(nex),
                      engaged(on), record_decode_stats(rec_dec) {
                    if (engaged) {
                        active.fetch_add(1, std::memory_order_acq_rel);
                    }
                }
                ~DemandP0Guard() noexcept {
                    if (engaged) {
                        if (active.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            self->notify_p0_idle_all();
                        }
                        if (record_decode_stats && t0 > 0 && nvme_exps > 0) {
                            const std::uint64_t t1 = steady_now_ns();
                            if (t1 >= t0) {
                                self->record_p0_io_sample(t1 - t0, nvme_exps);
                            }
                        }
                    }
                }
            } demand_p0_guard(this, p0_active_io_, wave_nvme_exps, wave_has_nvme, is_decode_step);

            if (wcount == 1 && !wave_has_nvme && !split_hs_roles) {
                const auto & mp = miss_plans_[demand_miss_indices_[base]];
                unsigned char * st_ptr = staging_base_;
                const std::array<unsigned char *, 3> role_ptrs = {
                    st_ptr,
                    st_ptr + cls.role_bytes[0],
                    st_ptr + cls.role_bytes[0] + cls.role_bytes[1],
                };
                bool copied = (wave_ready_[0].load(std::memory_order_acquire) == 1);
                if (!copied) {
                    copied = true;
                    for (std::size_t r = 0; r < 3; ++r) {
                        if (cls.role_bytes[r] == 0) continue;
                        if (!host_hs_pool_->copy(il, mp.expert, roles[r],
                                                 role_ptrs[r], cls.role_bytes[r])) {
                            copied = false;
                            break;
                        }
                    }
                }
                if (copied) {
                    ++stats_.host_hs_hits;
                    submit_h2d_expert_masked(mp, role_ptrs, 0);
                } else {
                    ensure_pre_verified();
                    any_nvme_this_layer = true;
                    if (source_->has_aos_expert(il, mp.expert)) {
                        read_expert_from_source(il, mp.expert, role_ptrs, {nullptr, nullptr, nullptr},
                                                cls.role_bytes, 0,
                                                use_direct_io_for_phase(batch_phase_), batch_phase_);
                        if (use_async_h2d) {
                            for (std::size_t r = 0; r < 3; ++r) {
                                if (cls.role_bytes[r] == 0) continue;
                                submit_h2d_role(mp, r, role_ptrs[r]);
                                ++stats_.per_role_h2d_submits;
                            }
                        } else {
                            submit_h2d_expert_masked(mp, role_ptrs, 0);
                        }
                    } else {
                        for (std::size_t r = 0; r < 3; ++r) {
                            if (cls.role_bytes[r] == 0) continue;
                            read_role_from_source(il, mp.expert, r, role_ptrs[r], nullptr,
                                                  cls.role_bytes[r], 0,
                                                  use_direct_io_for_phase(batch_phase_), batch_phase_);
                            if (use_async_h2d) {
                                submit_h2d_role(mp, r, role_ptrs[r]);
                                ++stats_.per_role_h2d_submits;
                            }
                        }
                        if (!use_async_h2d) {
                            submit_h2d_expert_masked(mp, role_ptrs, 0);
                        }
                    }
                    ++stats_.nvme_reads;
                    stats_.nvme_blocks_read += active_roles;
                    stats_.nvme_bytes += cls.stride;
                }
                stats_.h2d_bytes += cls.stride;
                dev.dev_stats.h2d_bytes += cls.stride;
                continue;
            }

            std::vector<WaveTask> raw_nvme_tasks;
            if (wave_has_nvme) {
                raw_nvme_tasks.swap(wave_tasks_);
                build_coalesced_groups(il, raw_nvme_tasks, wave_coalesced_groups_);
                stats_.nvme_coalesced_reads += wave_coalesced_groups_.size();
                for (const auto & cg : wave_coalesced_groups_) {
                    if (cg.items.size() > 1) {
                        stats_.nvme_coalesced_blocks += cg.items.size();
                    }
                }
            } else {
                wave_coalesced_groups_.clear();
            }

            bool ran_uring_nvme = false;
#ifdef __linux__
            // Mechanism 1: batch-submit coalesced NVMe reads via io_uring and stream each completed
            // role immediately onto ppr_h2d_stream while remaining NVMe reads are still in flight!
            const bool allow_uring_wave =
                hetero_uring_ && !wave_coalesced_groups_.empty() &&
                (use_async_h2d || wave_coalesced_groups_.size() >= 2);
            if (allow_uring_wave) {
                ran_uring_nvme = true;
                const bool has_hs_workers = !hs_tasks.empty();
                if (has_hs_workers) {
                    wave_tasks_ = std::move(hs_tasks);
                    wave_phase_ = batch_phase_;
                    wave_use_direct_ = use_direct_io_for_phase(batch_phase_);
                    wave_layer_ = il;
                    wave_device_id_ = dev_idx;
                    wave_class_id_ = cid;
                    wave_item_count_ = wcount;
                    wave_error_ = nullptr;
                    wave_next_task_.store(0, std::memory_order_relaxed);
                    {
                        std::lock_guard<std::mutex> lock(wave_mutex_);
                        wave_remaining_ = worker_count_;
                        ++wave_gen_;
                    }
                    wave_cv_.notify_all();
                }

                const std::size_t n_groups = wave_coalesced_groups_.size();
                const std::size_t qd = std::min<std::size_t>(uring_qd_, n_groups);
                const auto page = static_cast<std::size_t>(source_->page_size());
                const auto page_mask = static_cast<std::uint64_t>(page - 1);
                const bool use_direct = use_direct_io_for_phase(batch_phase_);

                if (uring_bounces_.size() < qd) {
                    uring_bounces_.resize(qd);
                }
                struct UringInFlight {
                    std::size_t group_idx = kMissing;
                    std::size_t head = 0;
                    std::size_t need_end = 0;
                    std::size_t read_len = 0;
                    unsigned char * buf_ptr = nullptr;
                    bool direct_into_dst = false;
                    bool is_direct = false;
                };
                std::vector<UringInFlight> slots(qd);
                std::vector<std::size_t> free_slots;
                free_slots.reserve(qd);
                for (std::size_t s = 0; s < qd; ++s) {
                    free_slots.push_back(s);
                }

                std::size_t next_g = 0;
                std::size_t in_flight = 0;
                std::size_t issued = 0;
                std::exception_ptr uring_err;

                auto flush_ready_h2d = [&]() {
                    for (std::size_t i = 0; i < wcount; ++i) {
                        if (wave_issued_[i]) continue;
                        const auto & mp = miss_plans_[demand_miss_indices_[base + i]];
                        const auto role_ptrs = item_role_ptrs(i, mp);
                        if (use_async_h2d) {
                            const std::uint8_t ready_mask = wave_role_ready_mask_[i].load(std::memory_order_acquire);
                            const std::uint8_t todo = static_cast<std::uint8_t>(ready_mask & ~wave_role_issued_[i]);
                            if (todo != 0) {
                                for (std::size_t r = 0; r < 3; ++r) {
                                    if (cls.role_bytes[r] == 0) continue;
                                    if ((todo & static_cast<std::uint8_t>(1U << r)) != 0) {
                                        submit_h2d_role(mp, r, role_ptrs[r]);
                                        wave_role_issued_[i] |= static_cast<std::uint8_t>(1U << r);
                                        ++stats_.per_role_h2d_submits;
                                    }
                                }
                            }
                        }
                        const std::uint8_t st = wave_ready_[i].load(std::memory_order_acquire);
                        if (st == 0) continue;
                        if (st != 1) {
                            if (!uring_err) {
                                uring_err = std::make_exception_ptr(
                                    Error(Failure::io, "HeteroExperts HS worker failed during uring wave"));
                            }
                            return;
                        }
                        submit_h2d_expert_masked(mp, role_ptrs, wave_role_issued_[i]);
                        wave_role_issued_[i] = 0x07U;
                        wave_issued_[i] = 1;
                        ++issued;
                    }
                };

                while ((next_g < n_groups || in_flight > 0) && !uring_err) {
                    std::size_t queued_now = 0;
                    while (next_g < n_groups && !free_slots.empty()) {
                        const std::size_t slot = free_slots.back();
                        const auto & grp = wave_coalesced_groups_[next_g];
                        const bool grp_direct = grp.from_aos
                            ? (use_direct && source_->aos_direct_io_active())
                            : (use_direct && source_->has_direct_io());
                        const int fd = grp.from_aos
                            ? (grp_direct ? source_->aos_direct_fd() : source_->aos_fd())
                            : (grp_direct ? source_->shard_direct_fd(grp.shard) : source_->shard_fd(grp.shard));
                        const std::uint64_t read_off = grp_direct ? (grp.offset & ~page_mask) : grp.offset;
                        const std::size_t head = static_cast<std::size_t>(grp.offset - read_off);
                        const std::size_t need_end = capacity_add(head, grp.span_bytes);
                        const std::size_t read_len = grp_direct ? align_up_sz(need_end, page) : grp.span_bytes;

                        unsigned char * dst_buf = nullptr;
                        bool direct_into_dst = false;
                        if (!grp_direct && grp.items.size() == 1 && !grp.from_aos) {
                            const auto & it = grp.items[0];
                            const auto & lease = wave_retain_leases_[it.item_idx];
                            unsigned char * hs_dst = lease.valid() ? lease.dest_ptrs()[it.role_idx] : nullptr;
                            unsigned char * st_ptr = staging_base_ + it.staging_slot * staging_slot_stride_;
                            const std::array<unsigned char *, 3> role_ptrs = {
                                st_ptr,
                                st_ptr + cls.role_bytes[0],
                                st_ptr + cls.role_bytes[0] + cls.role_bytes[1],
                            };
                            dst_buf = hs_dst ? hs_dst : role_ptrs[it.role_idx];
                            direct_into_dst = true;
                        } else if (!grp_direct && grp.from_aos && !wave_use_metal_direct_ &&
                                   head == 0 && !grp.items.empty() && read_len <= staging_slot_stride_) {
                            const std::size_t slot0 = grp.items[0].staging_slot;
                            const std::size_t item0 = grp.items[0].item_idx;
                            unsigned char * st0 = staging_base_ + slot0 * staging_slot_stride_;
                            const std::array<std::size_t, 3> st_role_off = {
                                0, cls.role_bytes[0], cls.role_bytes[0] + cls.role_bytes[1]};
                            bool all_match = true;
                            for (const auto & it : grp.items) {
                                if (it.staging_slot != slot0 || it.item_idx != item0 ||
                                    it.rel_offset != st_role_off[it.role_idx]) {
                                    all_match = false;
                                    break;
                                }
                            }
                            if (all_match) {
                                dst_buf = st0;
                                direct_into_dst = true;
                            }
                        }
                        if (!direct_into_dst) {
                            const std::size_t alloc_need = read_len + page;
                            if (uring_bounces_[slot].size() < alloc_need) {
                                uring_bounces_[slot].resize(alloc_need);
                            }
                            const auto raw_p = reinterpret_cast<std::uintptr_t>(uring_bounces_[slot].data());
                            const auto al_p = (raw_p + static_cast<std::uintptr_t>(page - 1)) &
                                              ~static_cast<std::uintptr_t>(page - 1);
                            dst_buf = reinterpret_cast<unsigned char *>(al_p);
                        }

                        if (!hetero_uring_->try_queue_read(fd, static_cast<std::uint64_t>(slot),
                                                           read_off, dst_buf, read_len)) {
                            break;
                        }
                        free_slots.pop_back();
                        slots[slot] = UringInFlight{
                            next_g, head, need_end, read_len, dst_buf, direct_into_dst, grp_direct};
                        ++next_g;
                        ++in_flight;
                        ++queued_now;
                    }
                    if (queued_now > 0) {
                        ++stats_.nvme_uring_submits;
                        stats_.nvme_uring_reqs += queued_now;
                        source_->record_read_request(queued_now);
                        source_->record_uring_submit(1, queued_now);
                    }
                    try {
                        hetero_uring_->submit_and_wait(in_flight > 0 ? 1U : 0U);
                    } catch (...) {
                        uring_err = std::current_exception();
                        break;
                    }

                    IoUringCompletion cqe{};
                    while (hetero_uring_->pop_cqe(cqe)) {
                        const auto slot = static_cast<std::size_t>(cqe.user_data);
                        const auto inf = slots[slot];
                        free_slots.push_back(slot);
                        --in_flight;

                        const auto & grp = wave_coalesced_groups_[inf.group_idx];
                        if (cqe.res < 0 || static_cast<std::size_t>(cqe.res) < inf.need_end) {
                            if (!uring_err) {
                                const int serr = cqe.res < 0 ? -cqe.res : 0;
                                uring_err = std::make_exception_ptr(Error(
                                    serr ? Failure::io : Failure::short_read,
                                    "HeteroExperts io_uring coalesced read failed",
                                    cqe.res > 0 ? static_cast<std::size_t>(cqe.res) : 0,
                                    serr, grp.offset));
                            }
                            continue;
                        }
                        const std::size_t actual_bytes = static_cast<std::size_t>(cqe.res);
                        record_phase_io(batch_phase_, inf.is_direct, 1, actual_bytes);
                        if (grp.from_aos) {
                            source_->record_aos_read(1, actual_bytes, inf.is_direct);
                        }
                        try {
                            const unsigned char * base_hot = inf.buf_ptr + inf.head;
                            bool aos_ok = true;
                            if (grp.from_aos) {
                                for (const auto & it : grp.items) {
                                    const unsigned char * src_hot = base_hot + it.rel_offset;
                                    if (!source_->verify_aos_role_payload(il, it.expert, it.role_idx, src_hot, it.bytes)) {
                                        aos_ok = false;
                                        break;
                                    }
                                }
                                if (!aos_ok) {
                                    source_->disable_aos_runtime("dispatch io_uring AoS payload checksum mismatch");
                                }
                            }
                            for (const auto & it : grp.items) {
                                const unsigned char * src_hot = base_hot + it.rel_offset;
                                unsigned char * st_ptr = staging_base_ + it.staging_slot * staging_slot_stride_;
                                const std::array<unsigned char *, 3> role_ptrs = {
                                    st_ptr,
                                    st_ptr + cls.role_bytes[0],
                                    st_ptr + cls.role_bytes[0] + cls.role_bytes[1],
                                };
                                const auto & lease = wave_retain_leases_[it.item_idx];
                                unsigned char * hs_dst = lease.valid() ? lease.dest_ptrs()[it.role_idx] : nullptr;
                                if (!aos_ok) {
                                    // P1-1: Discard corrupted AoS bytes and re-read from intact GGUF
                                    // before caching in Host HS, uploading to GPU, or setting wave_ready_.
                                    (void) source_->read_contiguous(
                                        il, it.expert, 1, roles[it.role_idx],
                                        role_ptrs[it.role_idx], it.bytes,
                                        /*verify_block_identity=*/true, /*use_direct=*/false);
                                    if (hs_dst) {
                                        std::memcpy(hs_dst, role_ptrs[it.role_idx], it.bytes);
                                    }
                                } else if (inf.direct_into_dst) {
                                    if (hs_dst && hs_dst == inf.buf_ptr) {
                                        std::memcpy(role_ptrs[it.role_idx], hs_dst, it.bytes);
                                    } else if (hs_dst) {
                                        std::memcpy(hs_dst, role_ptrs[it.role_idx], it.bytes);
                                    }
                                } else {
                                    std::memcpy(role_ptrs[it.role_idx], src_hot, it.bytes);
                                    if (hs_dst) {
                                        std::memcpy(hs_dst, src_hot, it.bytes);
                                    }
                                }
                                if (aos_ok) {
                                    source_->validate_and_advise_extent(
                                        il, it.expert, 1, roles[it.role_idx],
                                        role_ptrs[it.role_idx], it.bytes, false, false);
                                }
                                // Mechanism 1: stream completed NVMe role immediately to ppr_h2d_stream!
                                if (use_async_h2d &&
                                    (wave_role_issued_[it.item_idx] & static_cast<std::uint8_t>(1U << it.role_idx)) == 0) {
                                    const auto & mp = miss_plans_[demand_miss_indices_[base + it.item_idx]];
                                    submit_h2d_role(mp, it.role_idx, role_ptrs[it.role_idx]);
                                    wave_role_issued_[it.item_idx] |= static_cast<std::uint8_t>(1U << it.role_idx);
                                    ++stats_.per_role_h2d_submits;
                                }
                                if (wave_roles_left_[it.item_idx].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                                    wave_from_hs_[it.item_idx].store(0, std::memory_order_relaxed);
                                    wave_ready_[it.item_idx].store(1, std::memory_order_release);
                                }
                            }
                        } catch (...) {
                            if (!uring_err) {
                                uring_err = std::current_exception();
                            }
                        }
                    }
                    flush_ready_h2d();
                    if (use_async_h2d && in_flight > 0) {
                        ggml_ext::TransferBridge::flush_h2d(backend, true);
                    }
                }

                while (in_flight > 0) {
                    try {
                        hetero_uring_->submit_and_wait(1U);
                        IoUringCompletion cqe{};
                        while (hetero_uring_->pop_cqe(cqe)) {
                            --in_flight;
                        }
                    } catch (...) {
                        break;
                    }
                }
                if (has_hs_workers) {
                    {
                        std::unique_lock<std::mutex> lock(wave_mutex_);
                        wave_done_cv_.wait(lock, [&]() { return wave_remaining_ == 0; });
                    }
                    flush_ready_h2d();
                }
                if (uring_err || wave_error_) {
                    for (std::size_t i = 0; i < wcount; ++i) {
                        wave_retain_leases_[i].rollback();
                    }
                    if (uring_err) std::rethrow_exception(uring_err);
                    std::rethrow_exception(wave_error_);
                }
                for (std::size_t i = 0; i < wcount; ++i) {
                    if (wave_retain_leases_[i].valid()) {
                        wave_retain_leases_[i].commit();
                    }
                    if (wave_from_hs_[i].load(std::memory_order_relaxed)) {
                        ++stats_.host_hs_hits;
                    } else {
                        any_nvme_this_layer = true;
                        ++stats_.nvme_reads;
                        stats_.nvme_blocks_read += active_roles;
                        stats_.nvme_bytes += cls.stride;
                    }
                    stats_.h2d_bytes += cls.stride;
                    dev.dev_stats.h2d_bytes += cls.stride;
                }
            }
#endif
            if (!ran_uring_nvme) {
                wave_tasks_.clear();
                for (std::size_t g = 0; g < wave_coalesced_groups_.size(); ++g) {
                    WaveTask wt{};
                    wt.coalesced_group_idx = g;
                    wave_tasks_.push_back(wt);
                }
                for (const auto & t : hs_tasks) {
                    wave_tasks_.push_back(t);
                }

                wave_phase_ = batch_phase_;
                wave_use_direct_ = use_direct_io_for_phase(batch_phase_);
                wave_layer_ = il;
                wave_device_id_ = dev_idx;
                wave_class_id_ = cid;
                wave_item_count_ = wcount;
                wave_error_ = nullptr;
                wave_next_task_.store(0, std::memory_order_relaxed);
                {
                    std::lock_guard<std::mutex> lock(wave_mutex_);
                    wave_remaining_ = worker_count_;
                    ++wave_gen_;
                }
                wave_cv_.notify_all();

                if (!wave_has_nvme) {
                    for (;;) {
                        const std::size_t idx = wave_next_task_.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= wave_tasks_.size()) {
                            break;
                        }
                        try {
                            execute_wave_task(worker_count_, wave_tasks_[idx]);
                        } catch (...) {
                            {
                                std::lock_guard<std::mutex> err_lock(wave_err_mutex_);
                                if (!wave_error_) {
                                    wave_error_ = std::current_exception();
                                }
                            }
                            wave_ready_[wave_tasks_[idx].item_idx].store(2, std::memory_order_release);
                            break;
                        }
                    }
                }

                std::size_t issued = 0;
                bool had_err = false;
                std::uint32_t idle_spins = 0;
                while (issued < wcount && !had_err) {
                    bool progressed = false;
                    for (std::size_t i = 0; i < wcount; ++i) {
                        if (wave_issued_[i]) {
                            continue;
                        }
                        const auto & mp = miss_plans_[demand_miss_indices_[base + i]];
                        const auto role_ptrs = item_role_ptrs(i, mp);
                        if (use_async_h2d) {
                            const std::uint8_t ready_mask = wave_role_ready_mask_[i].load(std::memory_order_acquire);
                            const std::uint8_t todo = static_cast<std::uint8_t>(ready_mask & ~wave_role_issued_[i]);
                            if (todo != 0) {
                                for (std::size_t r = 0; r < 3; ++r) {
                                    if (cls.role_bytes[r] == 0) continue;
                                    if ((todo & static_cast<std::uint8_t>(1U << r)) != 0) {
                                        submit_h2d_role(mp, r, role_ptrs[r]);
                                        wave_role_issued_[i] |= static_cast<std::uint8_t>(1U << r);
                                        ++stats_.per_role_h2d_submits;
                                        progressed = true;
                                    }
                                }
                            }
                        }
                        const std::uint8_t st = wave_ready_[i].load(std::memory_order_acquire);
                        if (st == 0) {
                            continue;
                        }
                        if (st != 1) {
                            had_err = true;
                            break;
                        }
                        submit_h2d_expert_masked(mp, role_ptrs, wave_role_issued_[i]);
                        wave_role_issued_[i] = 0x07U;
                        wave_issued_[i] = 1;
                        ++issued;
                        progressed = true;
                    }
                    if (progressed && use_async_h2d && issued < wcount && wave_has_nvme) {
                        ggml_ext::TransferBridge::flush_h2d(backend, true);
                    }
                    if (!progressed && issued < wcount && !had_err) {
                        if (++idle_spins < 64) {
                            cpu_relax();
                        } else {
                            idle_spins = 0;
                            std::this_thread::yield();
                        }
                    } else {
                        idle_spins = 0;
                    }
                }

                {
                    std::unique_lock<std::mutex> lock(wave_mutex_);
                    wave_done_cv_.wait(lock, [&]() { return wave_remaining_ == 0; });
                }
                if (had_err || wave_error_) {
                    for (std::size_t i = 0; i < wcount; ++i) {
                        wave_retain_leases_[i].rollback();
                    }
                    if (wave_error_) {
                        std::rethrow_exception(wave_error_);
                    }
                    throw Error(Failure::io, "HeteroExperts parallel demand wave failed");
                }

                for (std::size_t i = 0; i < wcount; ++i) {
                    if (wave_retain_leases_[i].valid()) {
                        wave_retain_leases_[i].commit();
                    }
                    if (wave_from_hs_[i].load(std::memory_order_relaxed)) {
                        ++stats_.host_hs_hits;
                    } else {
                        any_nvme_this_layer = true;
                        ++stats_.nvme_reads;
                        stats_.nvme_blocks_read += active_roles;
                        stats_.nvme_bytes += cls.stride;
                    }
                    stats_.h2d_bytes += cls.stride;
                    dev.dev_stats.h2d_bytes += cls.stride;
                }
            }
        } else {
            for (std::size_t i = 0; i < wcount; ++i) {
                const auto & mp = miss_plans_[demand_miss_indices_[base + i]];
                const auto role_ptrs = item_role_ptrs(i, mp);
                bool hs_hit = false;
                if (host_hs_pool_ && host_hs_pool_->supports_layer(il)) {
                    bool copied = true;
                    for (std::size_t r = 0; r < 3; ++r) {
                        if (cls.role_bytes[r] == 0) continue;
                        if (!host_hs_pool_->copy(il, mp.expert, roles[r],
                                                 role_ptrs[r], cls.role_bytes[r])) {
                            copied = false;
                            break;
                        }
                    }
                    hs_hit = copied;
                }
                if (hs_hit) {
                    ++stats_.host_hs_hits;
                    submit_h2d_expert_masked(mp, role_ptrs, 0);
                } else {
                    struct SyncP0IoGuard {
                        HeteroExperts * self;
                        explicit SyncP0IoGuard(HeteroExperts * s) noexcept : self(s) {
                            self->p0_active_io_.fetch_add(1, std::memory_order_acq_rel);
                        }
                        ~SyncP0IoGuard() noexcept {
                            if (self->p0_active_io_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                                self->notify_p0_idle_all();
                            }
                        }
                    } sync_p0_guard(this);
                    ensure_pre_verified();
                    any_nvme_this_layer = true;
                    SlotPool::PrefetchLease lease;
                    if (mp.retain_hs && host_hs_pool_ && host_hs_pool_->supports_layer(il)) {
                        lease = host_hs_pool_->acquire_retain_slot(il, mp.expert, mp.prefer_warm_hs);
                    }
                    if (source_->has_aos_expert(il, mp.expert)) {
                        const std::array<unsigned char *, 3> hs_ptrs = lease.valid()
                            ? lease.dest_ptrs()
                            : std::array<unsigned char *, 3>{nullptr, nullptr, nullptr};
                        read_expert_from_source(il, mp.expert, role_ptrs, hs_ptrs,
                                                cls.role_bytes, 0,
                                                use_direct_io_for_phase(batch_phase_), batch_phase_);
                        if (use_async_h2d) {
                            for (std::size_t r = 0; r < 3; ++r) {
                                if (cls.role_bytes[r] == 0) continue;
                                submit_h2d_role(mp, r, role_ptrs[r]);
                                ++stats_.per_role_h2d_submits;
                            }
                        } else {
                            submit_h2d_expert_masked(mp, role_ptrs, 0);
                        }
                    } else {
                        for (std::size_t r = 0; r < 3; ++r) {
                            if (cls.role_bytes[r] == 0) continue;
                            unsigned char * hs_dst = lease.valid() ? lease.dest_ptrs()[r] : nullptr;
                            read_role_from_source(il, mp.expert, r, role_ptrs[r], hs_dst,
                                                  cls.role_bytes[r], 0,
                                                  use_direct_io_for_phase(batch_phase_), batch_phase_);
                            if (use_async_h2d) {
                                submit_h2d_role(mp, r, role_ptrs[r]);
                                ++stats_.per_role_h2d_submits;
                            }
                        }
                        if (!use_async_h2d) {
                            submit_h2d_expert_masked(mp, role_ptrs, 0);
                        }
                    }
                    if (lease.valid()) {
                        lease.commit();
                    }
                    ++stats_.nvme_reads;
                    stats_.nvme_blocks_read += active_roles;
                    stats_.nvme_bytes += cls.stride;
                }
                stats_.h2d_bytes += cls.stride;
                dev.dev_stats.h2d_bytes += cls.stride;
            }
        }
    }

    if (any_nvme_this_layer) {
        const std::uint64_t tv0 = stage_trace_enabled_ ? steady_now_ns() : 0;
        source_->verify_identity();
        if (stage_trace_enabled_) {
            const std::uint64_t tv1 = steady_now_ns();
            verify_this_cb_ns += (tv1 >= tv0) ? (tv1 - tv0) : 0;
        }
    }
    if (stage_trace_enabled_) {
        const std::uint64_t t_dem1 = steady_now_ns();
        demand_wave_this_cb_ns = (t_dem1 >= t_dem0) ? (t_dem1 - t_dem0) : 0;
        const std::uint64_t excl = h2d_sub_this_cb_ns + verify_this_cb_ns;
        const std::uint64_t net_io = demand_wave_this_cb_ns >= excl ? (demand_wave_this_cb_ns - excl) : 0;
        if (any_nvme_this_layer) {
            st_bkt.demand_nvme_wave_ns += net_io;
        } else {
            st_bkt.demand_hs_only_ns += net_io;
        }
        st_bkt.h2d_submit_ns += h2d_sub_this_cb_ns;
        st_bkt.verify_ns += verify_this_cb_ns;
        record_trace_event(any_nvme_this_layer ? "demand_nvme_io" : "demand_hs_io",
                           t_dem0, t_dem1, il, orig_demand_misses, is_decode_step);
    }
}

void HeteroExperts::launch_cold_cpu_and_finish_layer(std::size_t virt_il,
                                                     std::size_t il,
                                                     std::size_t dev_idx,
                                                     std::size_t cid,
                                                     bool use_cold_cpu_this_layer,
                                                     bool is_decode_step,
                                                     bool /*is_single_tok_decode*/,
                                                     std::size_t n_tokens,
                                                     std::size_t n_used,
                                                     std::size_t n_ids,
                                                     std::size_t n_experts,
                                                     std::size_t layer_vram_hits,
                                                     bool layer_had_host_or_nvme_miss,
                                                     std::uint64_t hs_hits_before,
                                                     std::uint64_t nvme_reads_before,
                                                     HeteroStageTraceBuckets & st_bkt) {
    if (use_cold_cpu_this_layer && !cold_ids_scratch_.empty()) {
        const std::uint64_t t_cp0 = stage_trace_enabled_ ? steady_now_ns() : 0;
        for (auto & other_dev : devices_) {
            if (!other_dev.pinned_hs_leases.empty() && other_dev.gpu_backend) {
                ggml_backend_synchronize(other_dev.gpu_backend);
                other_dev.pinned_hs_leases.clear();
            }
        }
        cold_lease_.emplace(host_hs_pool_->acquire_decode_group(
            il, cold_ids_scratch_.data(), cold_ids_scratch_.size()));
        cold_already_ready_scratch_.assign(cold_ids_scratch_.size(), 0);
        for (std::size_t ci = 0; ci < cold_ids_scratch_.size(); ++ci) {
            if (cold_lease_->already_ready()[ci]) {
                cold_already_ready_scratch_[ci] = 1;
            }
        }
        std::fill(cold_phys_slot_for_rank_.begin(), cold_phys_slot_for_rank_.end(), -1);
        cold_p1_slots_.clear();
        cold_p1_ranks_.clear();
        cold_p2_slots_.clear();
        cold_p2_ranks_.clear();
        cold_p1_active_count_ = 0;
        cold_p2_active_count_ = 0;
        if (n_tokens == 1) {
            for (std::size_t rank = 0; rank < n_used; ++rank) {
                const std::int32_t eid = ids_buf_[rank];
                for (std::size_t ci = 0; ci < cold_ids_scratch_.size(); ++ci) {
                    if (cold_ids_scratch_[ci] == eid) {
                        const auto pslot = static_cast<std::int32_t>(cold_lease_->physical_slot(ci));
                        cold_phys_slot_for_rank_[rank] = pslot;
                        if (cold_already_ready_scratch_[ci]) {
                            cold_p1_slots_.push_back(pslot);
                            cold_p1_ranks_.push_back(static_cast<std::uint8_t>(rank));
                        } else {
                            cold_p2_slots_.push_back(pslot);
                            cold_p2_ranks_.push_back(static_cast<std::uint8_t>(rank));
                        }
                        break;
                    }
                }
            }
        } else {
            if (cold_slot_by_expert_.size() < n_experts) {
                cold_slot_by_expert_.assign(n_experts, -1);
                cold_p1_by_expert_.assign(n_experts, 0);
            }
            for (std::size_t ci = 0; ci < cold_ids_scratch_.size(); ++ci) {
                const auto eid = static_cast<std::size_t>(cold_ids_scratch_[ci]);
                cold_slot_by_expert_[eid] = static_cast<std::int32_t>(cold_lease_->physical_slot(ci));
                cold_p1_by_expert_[eid] = cold_already_ready_scratch_[ci];
            }
            cold_p1_matrix_.assign(n_tokens * n_used, -1);
            cold_p2_matrix_.assign(n_tokens * n_used, -1);
            for (std::size_t idx = 0; idx < n_ids; ++idx) {
                const auto eid = static_cast<std::size_t>(ids_buf_[idx]);
                const std::int32_t pslot = cold_slot_by_expert_[eid];
                if (pslot >= 0) {
                    if (cold_p1_by_expert_[eid]) {
                        cold_p1_matrix_[idx] = pslot;
                        ++cold_p1_active_count_;
                    } else {
                        cold_p2_matrix_[idx] = pslot;
                        ++cold_p2_active_count_;
                    }
                }
            }
            for (std::size_t ci = 0; ci < cold_ids_scratch_.size(); ++ci) {
                const auto eid = static_cast<std::size_t>(cold_ids_scratch_[ci]);
                cold_slot_by_expert_[eid] = -1;
                cold_p1_by_expert_[eid] = 0;
            }
        }
        cold_pending_layer_ = il;
        cold_pending_count_ = cold_ids_scratch_.size();
        cold_pending_n_tokens_ = n_tokens;
        cold_pending_top_k_ = n_used;
        const bool can_async_cold =
#ifdef __linux__
            (worker_count_ > 0 || hetero_uring_ != nullptr);
#else
            (worker_count_ > 0);
#endif
        launch_cold_nvme_into_lease(il, dev_idx, cid, cold_ids_scratch_, *cold_lease_,
                                    cold_already_ready_scratch_, /*async=*/can_async_cold);
        if (stage_trace_enabled_ && !cold_wave_in_flight_) {
            const std::uint64_t t_cp1 = steady_now_ns();
            st_bkt.cold_prep_ns += (t_cp1 >= t_cp0) ? (t_cp1 - t_cp0) : 0;
        }
    } else if constexpr (ggml_ext::SchedBridge::has_conditional_skip_node()) {
        if (sched_ != nullptr && virt_il < cold_branch_nodes_.size() &&
            cold_branch_nodes_[virt_il].cold_out != nullptr) {
            ggml_ext::SchedBridge::set_cold_branch_skipped(
                sched_, cold_branch_nodes_[virt_il].cold_out,
                cold_branch_nodes_[virt_il].merged, true);
        }
    }

    if (is_decode_step) {
        const std::size_t layer_vram_misses = unique_experts_.size() >= layer_vram_hits
            ? (unique_experts_.size() - layer_vram_hits) : 0;
        const std::uint64_t layer_hs_delta = stats_.host_hs_hits - hs_hits_before;
        const std::uint64_t sync_nvme_delta = stats_.nvme_reads - nvme_reads_before;
        const std::uint64_t total_layer_nvme =
            sync_nvme_delta + (cold_wave_in_flight_ ? cold_wave_nvme_count_ : 0);
        ++stats_.decode_layer_steps;
        if (layer_vram_misses == 0) {
            ++stats_.decode_layer_full_vram_hits;
        }
        if (miss_plans_.empty()) {
            ++stats_.decode_layer_zero_h2d;
        }
        if (total_layer_nvme == 0) {
            ++stats_.decode_layer_zero_nvme;
        }
        ++stats_.decode_vram_miss_hist[std::min<std::size_t>(layer_vram_misses, 9)];
        if (il < layer_decode_stats_.size()) {
            auto & ls = layer_decode_stats_[il];
            ++ls.steps;
            ls.requests += unique_experts_.size();
            ls.vram_hits += layer_vram_hits;
            if (layer_vram_misses == 0) ++ls.full_vram_hits;
            if (miss_plans_.empty()) ++ls.zero_h2d;
            if (total_layer_nvme == 0) ++ls.zero_nvme;
            ls.hs_hits += layer_hs_delta;
            ls.nvme_reads += sync_nvme_delta;
        }
        if (route_block_trace_enabled_) {
            if (route_block_trace_.last_layer != static_cast<std::size_t>(-1) &&
                il <= route_block_trace_.last_layer) {
                route_block_trace_.flush_step();
            }
            route_block_trace_.last_layer = il;
            const bool full_l1 = (layer_vram_misses == 0);
            const bool full_vram = !layer_had_host_or_nvme_miss;
            route_block_trace_.cur_step_l1.push_back(full_l1 ? 1U : 0U);
            route_block_trace_.cur_step_vram.push_back(full_vram ? 1U : 0U);
        }
    }
}

bool HeteroExperts::on_copy_miss_slot_map(ggml_backend_t backend, const ggml_tensor * src,
                                          ggml_tensor * dst, ggml_cgraph * /*graph*/) {
    const auto it = miss_slot_map_to_layer_.find(src);
    if (it == miss_slot_map_to_layer_.end()) {
        return false;
    }
    const std::size_t virt_il = it->second;
    const std::size_t il = resolve_phys_layer(virt_il);
    if (!finalized_ || il >= phys_is_resident_.size() || phys_is_resident_[il]) {
        return false;
    }
    const std::size_t dev_idx = layer_owner_[il];
    auto & dev = devices_[dev_idx];
    const std::size_t cid = dev.pool_plan.layers[il].class_id;
    auto & cls = dev.classes[cid];

    // If Callback 1 did not engage the dual branch (100% hit or 100% miss):
    // - With common:sched, all miss nodes are already skipped -> instant 0-work return!
    // - Without common:sched, upload all-guard_slot miss_sm so miss_experts produces +0.0f.
    if (!pending_dual_.active || pending_dual_.virt_il != virt_il) {
        if constexpr (!ggml_ext::SchedBridge::has_conditional_skip_node()) {
            const auto guard_i32 = static_cast<std::int32_t>(cls.guard_slot);
            miss_sm_scratch_.assign(phys_slot_maps_[il].size(), guard_i32);
            std::int32_t * msm_src =
                (virt_il < pinned_miss_slotmap_ptrs_.size() && pinned_miss_slotmap_ptrs_[virt_il] != nullptr)
                    ? pinned_miss_slotmap_ptrs_[virt_il]
                    : host_miss_slot_map_ptrs_[virt_il];
            std::memcpy(msm_src, miss_sm_scratch_.data(),
                        miss_sm_scratch_.size() * sizeof(std::int32_t));
            ggml_ext::TransferBridge::upload_slot_map(
                backend, dst, msm_src, ggml_nbytes(dst), dev.is_metal_uma);
        }
        return true;
    }

    const auto t_cb2_start = Clock::now();
    const PendingDualBranchState st = pending_dual_;
    pending_dual_.active = false;
    auto & st_bkt = st.is_decode_step ? stats_.stage_decode : stats_.stage_prefill;

    try {
        if (backend != dev.gpu_backend) {
            throw Error(Failure::compute, "HeteroExperts: miss_slot_map backend mismatch");
        }
        // GPU Split B (Hot VRAM experts) is ALREADY running asynchronously on compute_stream!
        // Execute remaining HS/NVMe reads + Mechanism 1 per-role H2D onto ppr_h2d_stream!
        if (!demand_miss_indices_.empty()) {
            bool any_nvme_this_layer = false;
            execute_demand_miss_uploads(
                backend, st.il, st.dev_idx, st.cid, st.is_decode_step, st.roctx_is_dec,
                /*use_async_h2d=*/true, st.t_before_miss_ns, st_bkt, any_nvme_this_layer);
            (void) any_nvme_this_layer;
        } else if (stage_trace_enabled_) {
            const std::uint64_t t_after_pf = steady_now_ns();
            if (t_after_pf >= st.t_before_miss_ns) {
                st_bkt.plan_ns += (t_after_pf - st.t_before_miss_ns);
            }
        }

        // Upload miss_sm onto compute_stream + GPU-side StreamWaitEvent(ppr_h2d_done_event) (0 CPU wait!)
        const std::uint64_t t_sm0 = stage_trace_enabled_ ? steady_now_ns() : 0;
        {
            std::int32_t * msm_src =
                (virt_il < pinned_miss_slotmap_ptrs_.size() && pinned_miss_slotmap_ptrs_[virt_il] != nullptr)
                    ? pinned_miss_slotmap_ptrs_[virt_il]
                    : host_miss_slot_map_ptrs_[virt_il];
            std::memcpy(msm_src, miss_sm_scratch_.data(),
                        miss_sm_scratch_.size() * sizeof(std::int32_t));
            ggml_ext::TransferBridge::upload_slot_map(
                backend, dst, msm_src, ggml_nbytes(dst), dev.is_metal_uma);
            ggml_ext::TransferBridge::sync_transfer_to_compute(backend, /*use_async_h2d=*/true);
        }
        if (stage_trace_enabled_) {
            const std::uint64_t t_sm1 = steady_now_ns();
            st_bkt.slotmap_upload_ns += (t_sm1 >= t_sm0) ? (t_sm1 - t_sm0) : 0;
            record_trace_event("miss_slotmap_upload", t_sm0, t_sm1, st.il, 0, st.is_decode_step);
        }

        launch_cold_cpu_and_finish_layer(
            st.virt_il, st.il, st.dev_idx, st.cid, st.use_cold_cpu_this_layer,
            st.is_decode_step, st.is_single_tok_decode, st.n_tokens, st.n_used, st.n_ids,
            st.n_experts, st.layer_vram_hits, st.layer_had_host_or_nvme_miss, st.hs_hits_before, st.nvme_reads_before, st_bkt);

        ++stats_.dual_branch_layers;
        ++stats_.copy_callbacks;
        const std::uint64_t copy_dt_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t_cb2_start).count());
        if (stage_trace_enabled_) {
            last_cb_exit_ns_ = steady_now_ns();
        }
        stats_.copy_ns += copy_dt_ns;
        dev.dev_stats.copy_ns += copy_dt_ns;
        if (st.is_decode_step) {
            stats_.prepare_decode_ns += copy_dt_ns;
            ++stats_.prepare_decode_groups;
        }
        if constexpr (ggml_ext::SchedBridge::has_conditional_skip_node()) {
            if (sched_ != nullptr) {
                ggml_ext::SchedBridge::query_stats(sched_, sched_skipped_splits_, sched_skipped_nodes_);
            }
        }
        return true;
    } catch (const Error & err) {
        ggml_ext::SchedBridge::signal_copy_abort(sched_);
        wait_cold_nvme_wave(false);
        if (backend) {
            ggml_backend_synchronize(backend);
        }
        dev.pinned_hs_leases.clear();
        has_failure_ = true;
        last_failure_ = err.failure;
        last_error_ = err.what();
        ++stats_.groups_failed;
        std::fprintf(stderr, "[ppr-hetero] ERROR at miss_slot_map layer %zu: %s\n", il, last_error_.c_str());
        if constexpr (ggml_ext::SchedBridge::has_copy_abort_status()) {
            if (sched_ != nullptr) return true;
        }
        throw;
    } catch (const std::exception & err) {
        ggml_ext::SchedBridge::signal_copy_abort(sched_);
        wait_cold_nvme_wave(false);
        if (backend) {
            ggml_backend_synchronize(backend);
        }
        dev.pinned_hs_leases.clear();
        has_failure_ = true;
        last_failure_ = Failure::compute;
        last_error_ = err.what();
        ++stats_.groups_failed;
        std::fprintf(stderr, "[ppr-hetero] ERROR at miss_slot_map layer %zu: %s\n", il, last_error_.c_str());
        if constexpr (ggml_ext::SchedBridge::has_copy_abort_status()) {
            if (sched_ != nullptr) return true;
        }
        throw;
    }
}


} // namespace ppr
