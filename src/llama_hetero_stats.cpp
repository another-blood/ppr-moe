// HeteroExperts statistics, telemetry, Chrome trace and JSON summary export.
#include "llama_hetero_internal.hpp"

namespace ppr {
using namespace hetero_detail;

double HeteroExperts::compute_capacity_residency_ratio() const noexcept {
    if (total_model_experts_ == 0) {
        return 1.0;
    }
    // stats_.vram_slots ALREADY equals resident_model_experts_ + stats_.paged_vram_slots
    // (never double-count resident_model_experts_!).
    const std::uint64_t total_slots =
        static_cast<std::uint64_t>(stats_.vram_slots) +
        static_cast<std::uint64_t>(stats_.host_hs_slots);
    return std::min(1.0, static_cast<double>(total_slots) / static_cast<double>(total_model_experts_));
}

double HeteroExperts::compute_occupied_residency_ratio() const noexcept {
    if (total_model_experts_ == 0 || !source_) {
        return 1.0;
    }
    std::uint64_t unique_occupied = resident_model_experts_;
    const std::size_t n_layers = source_->layers();
    for (std::size_t pl = 0; pl < n_layers; ++pl) {
        if (!source_->is_moe_layer(pl) || (pl < phys_is_resident_.size() && phys_is_resident_[pl])) {
            continue;
        }
        const std::size_t n_exp = source_->layer_experts(pl);
        const bool has_vram_map = (pl < layer_slots_.size() && layer_slots_[pl].size() == n_exp);
        const bool has_hs = (host_hs_pool_ && host_hs_pool_->supports_layer(pl));
        for (std::size_t e = 0; e < n_exp; ++e) {
            const bool in_vram = has_vram_map && layer_slots_[pl][e] != kMissing;
            if (in_vram || (has_hs && host_hs_pool_->contains(pl, e))) {
                ++unique_occupied;
            }
        }
    }
    return std::min(1.0, static_cast<double>(unique_occupied) / static_cast<double>(total_model_experts_));
}

void HeteroExperts::record_p0_io_sample(std::uint64_t service_ns, std::size_t nvme_exps) noexcept {
    if (nvme_exps == 0 || service_ns == 0) {
        return;
    }
    const double ms_per_exp = (static_cast<double>(service_ns) / 1e6) / static_cast<double>(nvme_exps);
    if (p0_io_ms_samples_.size() < 4096) {
        p0_io_ms_samples_.push_back(ms_per_exp);
    }
}

void HeteroExperts::compute_p0_io_percentiles(double & out_p50, double & out_p95) const noexcept {
    out_p50 = 0.0;
    out_p95 = 0.0;
    if (p0_io_ms_samples_.empty()) {
        return;
    }
    std::vector<double> sorted = p0_io_ms_samples_;
    std::sort(sorted.begin(), sorted.end());
    const std::size_t n = sorted.size();
    out_p50 = sorted[n / 2];
    const std::size_t idx95 = std::min(n - 1, (n * 95) / 100);
    out_p95 = sorted[idx95];
}


void HeteroExperts::record_trace_event(const char * name, std::uint64_t start_ns, std::uint64_t end_ns,
                                       std::size_t layer, std::size_t misses, bool is_decode) noexcept {
    if (trace_out_path_.empty() || trace_events_.size() >= kMaxTraceEvents || end_ns < start_ns) {
        return;
    }
    const std::uint64_t rel = start_ns >= trace_origin_ns_ ? (start_ns - trace_origin_ns_) : 0;
    trace_events_.push_back(TraceEvent{
        name,
        rel,
        end_ns - start_ns,
        static_cast<std::uint32_t>(layer),
        static_cast<std::uint16_t>(std::min<std::size_t>(misses, 65535)),
        static_cast<std::uint8_t>(is_decode ? 1 : 0),
    });
}

void HeteroExperts::write_chrome_trace_if_configured() const noexcept {
    if (trace_out_path_.empty()) {
        return;
    }
    try {
        std::ofstream out(trace_out_path_, std::ios::binary | std::ios::trunc);
        if (!out) {
            return;
        }
        out << "{\"traceEvents\":[";
        for (std::size_t i = 0; i < trace_events_.size(); ++i) {
            const auto & ev = trace_events_[i];
            if (i) out << ',';
            out << "{\"name\":\"" << ev.name
                << "\",\"cat\":\"" << (ev.is_decode ? "decode" : "prefill")
                << "\",\"ph\":\"X\",\"pid\":1,\"tid\":1"
                << ",\"ts\":" << (static_cast<double>(ev.ts_ns) / 1000.0)
                << ",\"dur\":" << (static_cast<double>(ev.dur_ns) / 1000.0)
                << ",\"args\":{\"layer\":" << ev.layer << ",\"misses\":" << ev.misses << "}}";
        }
        out << "]}\n";
    } catch (...) {
        // Diagnostic trace export must never throw from destructor.
    }
}


HeteroExpertStats HeteroExperts::stats() const noexcept {
    HeteroExpertStats out = stats_;
    out.capacity_residency_ratio = compute_capacity_residency_ratio();
    out.occupied_residency_ratio = compute_occupied_residency_ratio();
    compute_p0_io_percentiles(out.p0_nvme_p50_ms, out.p0_nvme_p95_ms);
    out.nvme_uring_submits = stats_.nvme_uring_submits;
    out.nvme_uring_reqs = stats_.nvme_uring_reqs;
    if (source_) {
        out.aos_cache_active = source_->has_aos_cache();
        out.aos_direct_io_active = source_->aos_direct_io_active();
        out.aos_reads = source_->aos_reads();
        out.aos_direct_reads = source_->aos_direct_reads();
        out.aos_bytes = source_->aos_bytes();
    }
    out.prefill_direct_reads = prefill_direct_reads_.load(std::memory_order_relaxed);
    out.prefill_direct_bytes = prefill_direct_bytes_.load(std::memory_order_relaxed);
    out.prefill_buffered_reads = prefill_buffered_reads_.load(std::memory_order_relaxed);
    out.prefill_buffered_bytes = prefill_buffered_bytes_.load(std::memory_order_relaxed);
    out.decode_direct_reads = decode_direct_reads_.load(std::memory_order_relaxed);
    out.decode_direct_bytes = decode_direct_bytes_.load(std::memory_order_relaxed);
    out.decode_buffered_reads = decode_buffered_reads_.load(std::memory_order_relaxed);
    out.decode_buffered_bytes = decode_buffered_bytes_.load(std::memory_order_relaxed);
    out.other_direct_reads = other_direct_reads_.load(std::memory_order_relaxed);
    out.other_direct_bytes = other_direct_bytes_.load(std::memory_order_relaxed);
    out.other_buffered_reads = other_buffered_reads_.load(std::memory_order_relaxed);
    out.other_buffered_bytes = other_buffered_bytes_.load(std::memory_order_relaxed);
    out.hs_warmer_active = hs_warmer_active_;
    out.hs_warmer_completed = hs_warmer_completed_.load(std::memory_order_acquire);
    out.hs_warmer_experts = hs_warmer_experts_.load(std::memory_order_relaxed);
    out.hs_warmer_bytes = hs_warmer_bytes_.load(std::memory_order_relaxed);
    out.hs_warmer_yields = hs_warmer_yields_.load(std::memory_order_relaxed);
    out.hs_warmer_ms = static_cast<double>(hs_warmer_ns_.load(std::memory_order_acquire)) / 1.0e6;
    // Aggregate live Elastic KV Tail-Borrowing L2 VRAM Cache state across devices.
    out.elastic_kv_active = elastic_kv_any_active_;
    out.elastic_kv_n_ctx = elastic_kv_global_n_ctx_;
    out.elastic_kv_active_limit = elastic_kv_active_limit();
    if (elastic_kv_any_active_) {
        std::uint32_t min_floor = UINT32_MAX;
        std::uint32_t tot_slices = 0, bor_slices = 0, tot_slots = 0, bor_slots = 0;
        std::uint64_t bor_bytes = 0, y_ev = 0, y_s = 0, y_m = 0, r_ev = 0, wb_ev = 0, sb = 0, stale = 0;
        for (const auto & ds : devices_) {
            if (!ds.elastic_kv.active()) continue;
            const auto & es = ds.elastic_kv.stats();
            min_floor = std::min(min_floor, es.floor_row);
            tot_slices += es.total_slices;
            bor_slices += es.borrowed_slices_now;
            tot_slots += es.total_net_expert_slots;
            bor_slots += es.borrowed_expert_slots_now;
            bor_bytes += es.total_borrowable_bytes;
            y_ev += es.yield_events;
            y_s += es.single_slice_yields;
            y_m += es.multi_slice_yields;
            r_ev += es.reclaim_events;
            wb_ev += es.whole_buffer_reclaims;
            sb += es.sync_barrier_calls;
            stale += es.stale_gen_rejections;
        }
        out.elastic_kv_floor_row = (min_floor == UINT32_MAX) ? 0 : min_floor;
        out.elastic_kv_total_slices = tot_slices;
        out.elastic_kv_borrowed_slices_now = bor_slices;
        out.elastic_kv_total_net_slots = tot_slots;
        out.elastic_kv_borrowed_slots_now = bor_slots;
        out.elastic_kv_borrowable_bytes = bor_bytes;
        out.elastic_yield_events = y_ev;
        out.elastic_single_slice_yields = y_s;
        out.elastic_multi_slice_yields = y_m;
        out.elastic_reclaim_events = r_ev;
        out.elastic_whole_buffer_reclaims = wb_ev;
        out.elastic_sync_barriers = sb;
        out.elastic_stale_gen_rejections = stale;
    }
    auto compute_p95 = [](const std::vector<double> & samples) -> double {
        if (samples.empty()) return 0.0;
        std::vector<double> sorted = samples;
        std::sort(sorted.begin(), sorted.end());
        const std::size_t idx = (sorted.size() * 95U) / 100U;
        return sorted[std::min(idx, sorted.size() - 1U)];
    };
    out.elastic_single_yield_p95_ms = compute_p95(elastic_single_yield_ms_samples_);
    out.elastic_multi_yield_p95_ms = compute_p95(elastic_multi_yield_ms_samples_);
    return out;
}

std::vector<HeteroDeviceStats> HeteroExperts::device_stats() const {
    std::vector<HeteroDeviceStats> out;
    out.reserve(devices_.size());
    for (const auto & ds : devices_) {
        out.push_back(ds.dev_stats);
    }
    return out;
}


std::string HeteroExperts::summary_json() const {
    const auto & d0 = devices_[0];
    const double cap_res = compute_capacity_residency_ratio();
    const double occ_res = compute_occupied_residency_ratio();
    double p0_p50 = 0.0, p0_p95 = 0.0;
    compute_p0_io_percentiles(p0_p50, p0_p95);
    std::ostringstream oss;
    oss << "{\"gpu_count\":" << devices_.size()
        << ",\"backend\":\"" << d0.device_info.backend_name << "\""
        << ",\"device\":\"" << d0.device_info.device_name << "\""
        << ",\"topology\":\"" << device_topology_name(d0.device_info.topology) << "\""
        << ",\"env_class\":\"" << env_class_name(env_class_) << "\""
        << ",\"env_host_hs_usable\":" << (env_host_hs_usable_ ? "true" : "false")
        << ",\"env_policy_reason\":\"" << env_policy_reason_ << "\""
        << ",\"vram_policy\":\"" << vram_policy_name(d0.effective_vram_policy) << "\""
        << ",\"cold_cpu_active\":" << (cold_cpu_active_ ? "true" : "false")
        << ",\"vram_budget\":" << d0.vram_budget.json()
        << ",\"pool_plan\":" << d0.pool_plan.json()
        << ",\"stats\":{\"vram_allocated_bytes\":" << stats_.vram_allocated_bytes
        << ",\"resident_vram_bytes\":" << stats_.resident_vram_bytes
        << ",\"paged_vram_bytes\":" << stats_.paged_vram_bytes
        << ",\"resident_layers\":" << stats_.resident_layers
        << ",\"paged_layers\":" << stats_.paged_layers
        << ",\"resident_load_ms\":" << stats_.resident_load_ms
        << ",\"safe_ubatch_limit\":" << stats_.safe_ubatch_limit
        << ",\"vram_chunks\":" << stats_.vram_chunks
        << ",\"vram_slots\":" << stats_.vram_slots
        << ",\"paged_vram_slots\":" << stats_.paged_vram_slots
        << ",\"host_hs_bytes\":" << stats_.host_hs_bytes
        << ",\"host_hs_slots\":" << stats_.host_hs_slots
        << ",\"pinned_hs_bytes\":" << stats_.pinned_hs_bytes
        << ",\"pinned_hs_register_ms\":" << stats_.pinned_hs_register_ms
        << ",\"pinned_hs_direct_hits\":" << stats_.pinned_hs_direct_hits
        << ",\"pinned_hs_direct_bytes\":" << stats_.pinned_hs_direct_bytes
        << ",\"hs_warmer_active\":" << (hs_warmer_active_ ? "true" : "false")
        << ",\"hs_warmer_completed\":" << (hs_warmer_completed_.load(std::memory_order_acquire) ? "true" : "false")
        << ",\"hs_warmer_experts\":" << hs_warmer_experts_.load(std::memory_order_relaxed)
        << ",\"hs_warmer_bytes\":" << hs_warmer_bytes_.load(std::memory_order_relaxed)
        << ",\"hs_warmer_yields\":" << hs_warmer_yields_.load(std::memory_order_relaxed)
        << ",\"hs_warmer_ms\":" << (static_cast<double>(hs_warmer_ns_.load(std::memory_order_acquire)) / 1.0e6)
        << ",\"capacity_residency_ratio\":" << cap_res
        << ",\"occupied_residency_ratio\":" << occ_res
        << ",\"p0_nvme_p50_ms\":" << p0_p50
        << ",\"p0_nvme_p95_ms\":" << p0_p95
        << ",\"io_threads\":" << stats_.io_threads
        << ",\"cold_cpu_threads\":" << stats_.cold_cpu_threads
        << ",\"requests\":" << stats_.requests
        << ",\"vram_hits\":" << stats_.vram_hits
        << ",\"vram_hit_bytes\":" << stats_.vram_hit_bytes
        << ",\"vram_evictions\":" << stats_.vram_evictions
        << ",\"vram_promotions\":" << stats_.vram_promotions
        << ",\"vram_promo_blocked_cooldown\":" << stats_.vram_promo_blocked_cooldown
        << ",\"vram_promo_blocked_hysteresis\":" << stats_.vram_promo_blocked_hysteresis
        << ",\"vram_grace_overrides\":" << stats_.vram_grace_overrides
        << ",\"hs_demoted_to_cold\":" << stats_.hs_demoted_to_cold
        << ",\"hs_promoted_to_warm\":" << stats_.hs_promoted_to_warm
        << ",\"host_hs_hits\":" << stats_.host_hs_hits
        << ",\"nvme_reads\":" << stats_.nvme_reads
        << ",\"nvme_blocks_read\":" << stats_.nvme_blocks_read
        << ",\"nvme_bytes\":" << stats_.nvme_bytes
        << ",\"nvme_coalesced_reads\":" << stats_.nvme_coalesced_reads
        << ",\"nvme_coalesced_blocks\":" << stats_.nvme_coalesced_blocks
        << ",\"nvme_uring_submits\":" << stats_.nvme_uring_submits
        << ",\"nvme_uring_reqs\":" << stats_.nvme_uring_reqs
        << ",\"aos_cache_active\":" << ((source_ && source_->has_aos_cache()) ? "true" : "false")
        << ",\"aos_direct_io_active\":" << ((source_ && source_->aos_direct_io_active()) ? "true" : "false")
        << ",\"aos_reads\":" << (source_ ? source_->aos_reads() : 0ULL)
        << ",\"aos_direct_reads\":" << (source_ ? source_->aos_direct_reads() : 0ULL)
        << ",\"aos_bytes\":" << (source_ ? source_->aos_bytes() : 0ULL)
        << ",\"direct_io_mode\":\"" << io_direct_mode_name(direct_io_mode_) << "\""
        << ",\"prefill_direct_reads\":" << prefill_direct_reads_.load(std::memory_order_relaxed)
        << ",\"prefill_direct_bytes\":" << prefill_direct_bytes_.load(std::memory_order_relaxed)
        << ",\"prefill_buffered_reads\":" << prefill_buffered_reads_.load(std::memory_order_relaxed)
        << ",\"prefill_buffered_bytes\":" << prefill_buffered_bytes_.load(std::memory_order_relaxed)
        << ",\"decode_direct_reads\":" << decode_direct_reads_.load(std::memory_order_relaxed)
        << ",\"decode_direct_bytes\":" << decode_direct_bytes_.load(std::memory_order_relaxed)
        << ",\"decode_buffered_reads\":" << decode_buffered_reads_.load(std::memory_order_relaxed)
        << ",\"decode_buffered_bytes\":" << decode_buffered_bytes_.load(std::memory_order_relaxed)
        << ",\"other_direct_reads\":" << other_direct_reads_.load(std::memory_order_relaxed)
        << ",\"other_direct_bytes\":" << other_direct_bytes_.load(std::memory_order_relaxed)
        << ",\"other_buffered_reads\":" << other_buffered_reads_.load(std::memory_order_relaxed)
        << ",\"other_buffered_bytes\":" << other_buffered_bytes_.load(std::memory_order_relaxed)
        << ",\"h2d_bytes\":" << stats_.h2d_bytes
        << ",\"cold_cpu_experts\":" << stats_.cold_cpu_experts
        << ",\"cold_cpu_ns\":" << stats_.cold_cpu_ns
        << ",\"cold_hs_routed_to_gpu\":" << stats_.cold_hs_routed_to_gpu
        << ",\"multi_seq_placed_to_gpu\":" << stats_.multi_seq_placed_to_gpu
        << ",\"over_ram_disk_bound\":" << (stats_.over_ram_disk_bound ? "true" : "false")
        << ",\"auto_direct_io_active\":" << (stats_.auto_direct_io_active ? "true" : "false")
        << ",\"copy_callbacks\":" << stats_.copy_callbacks
        << ",\"sync_wait_ns\":" << stats_.sync_wait_ns
        << ",\"copy_ns\":" << stats_.copy_ns
        << ",\"prepare_prefill_ns\":" << stats_.prepare_prefill_ns
        << ",\"prepare_prefill_groups\":" << stats_.prepare_prefill_groups
        << ",\"prepare_decode_ns\":" << stats_.prepare_decode_ns
        << ",\"prepare_decode_groups\":" << stats_.prepare_decode_groups
        << ",\"decode_layer_steps\":" << stats_.decode_layer_steps
        << ",\"decode_layer_full_vram_hits\":" << stats_.decode_layer_full_vram_hits
        << ",\"decode_layer_full_vram_hit_rate\":"
        << (stats_.decode_layer_steps > 0
                ? static_cast<double>(stats_.decode_layer_full_vram_hits) /
                      static_cast<double>(stats_.decode_layer_steps)
                : 0.0)
        << ",\"decode_layer_zero_h2d\":" << stats_.decode_layer_zero_h2d
        << ",\"decode_layer_zero_nvme\":" << stats_.decode_layer_zero_nvme
        << ",\"decode_vram_miss_hist\":[";
    for (std::size_t b = 0; b < stats_.decode_vram_miss_hist.size(); ++b) {
        if (b) oss << ',';
        oss << stats_.decode_vram_miss_hist[b];
    }
    oss << "]";
    if (stats_.stage_trace_enabled) {
        auto emit_stage = [&](const char * label, const HeteroStageTraceBuckets & bk) {
            oss << ",\"" << label << "\":{"
                << "\"callbacks\":" << bk.callbacks
                << ",\"inter_callback_ns\":" << bk.inter_callback_ns
                << ",\"first_layer_gap_ns\":" << bk.first_layer_gap_ns
                << ",\"sync_wait_ns\":" << bk.sync_wait_ns
                << ",\"plan_ns\":" << bk.plan_ns
                << ",\"cold_prep_ns\":" << bk.cold_prep_ns
                << ",\"cold_prep_async_ns\":" << bk.cold_prep_async_ns
                << ",\"demand_hs_only_ns\":" << bk.demand_hs_only_ns
                << ",\"demand_nvme_wave_ns\":" << bk.demand_nvme_wave_ns
                << ",\"h2d_submit_ns\":" << bk.h2d_submit_ns
                << ",\"verify_ns\":" << bk.verify_ns
                << ",\"slotmap_upload_ns\":" << bk.slotmap_upload_ns
                << ",\"cold_cpu_exec_ns\":" << bk.cold_cpu_exec_ns
                << "}";
        };
        oss << ",\"stage_trace\":{\"enabled\":true";
        emit_stage("prefill", stats_.stage_prefill);
        emit_stage("decode", stats_.stage_decode);
        oss << "}";
    }
    oss << ",\"async_overlap\":\"" << async_overlap_mode_name(async_overlap_mode_) << "\""
        << ",\"async_h2d\":\"" << async_overlap_mode_name(async_h2d_mode_) << "\""
        << ",\"async_h2d_active\":" << (stats_.async_h2d_active ? "true" : "false")
        << ",\"async_h2d_dual_branch_enabled\":" << (async_h2d_dual_branch_enabled() ? "true" : "false")
        << ",\"vk_async_h2d_min_bytes\":" << stats_.vk_async_h2d_min_bytes
        << ",\"vk_async_h2d_transfer_layers\":" << stats_.vk_async_h2d_transfer_layers
        << ",\"vk_async_h2d_compute_layers\":" << stats_.vk_async_h2d_compute_layers
        << ",\"async_overlap_level\":\"" << async_overlap_level_name(async_overlap_level_) << "\""
        << ",\"dual_branch_layers\":" << stats_.dual_branch_layers
        << ",\"dual_branch_skipped_hit\":" << stats_.dual_branch_skipped_hit
        << ",\"dual_branch_skipped_full_miss\":" << stats_.dual_branch_skipped_full_miss
        << ",\"per_role_h2d_submits\":" << stats_.per_role_h2d_submits
        << ",\"model_fingerprint\":\"" << fingerprint_to_hex(model_fingerprint_) << "\"";
    if (config_.spec_verify_max_tokens > 1U) {
        oss << ",\"spec_adaptive_draft\":" << spec_adaptive_draft_.summary_json();
    }
    {
        const auto st_snap = stats();
        oss << ",\"elastic_kv\":{"
            << "\"active\":" << (st_snap.elastic_kv_active ? "true" : "false")
            << ",\"mode\":\"" << elastic_kv_borrow_mode_name(config_.elastic_kv.mode) << "\""
            << ",\"n_ctx\":" << st_snap.elastic_kv_n_ctx
            << ",\"floor_row\":" << st_snap.elastic_kv_floor_row
            << ",\"active_kv_limit\":" << st_snap.elastic_kv_active_limit
            << ",\"total_slices\":" << st_snap.elastic_kv_total_slices
            << ",\"borrowed_slices_now\":" << st_snap.elastic_kv_borrowed_slices_now
            << ",\"total_net_slots\":" << st_snap.elastic_kv_total_net_slots
            << ",\"borrowed_slots_now\":" << st_snap.elastic_kv_borrowed_slots_now
            << ",\"borrowable_bytes\":" << st_snap.elastic_kv_borrowable_bytes
            << ",\"l2_hits\":" << st_snap.elastic_l2_hits
            << ",\"l2_demotes\":" << st_snap.elastic_l2_demotes
            << ",\"l2_evictions\":" << st_snap.elastic_l2_evictions
            << ",\"l2_invalidated_entries\":" << st_snap.elastic_l2_invalidated_entries
            << ",\"l2_d2d_bytes\":" << st_snap.elastic_l2_d2d_bytes
            << ",\"l2_d2d_ns\":" << st_snap.elastic_l2_d2d_ns
            << ",\"l2_promote_bytes\":" << st_snap.elastic_l2_promote_bytes
            << ",\"l2_demote_bytes\":" << st_snap.elastic_l2_demote_bytes
            << ",\"l2_decode_promotes\":" << st_snap.elastic_l2_decode_promotes
            << ",\"l2_decode_demotes\":" << st_snap.elastic_l2_decode_demotes
            << ",\"l2_decode_promote_bytes\":" << st_snap.elastic_l2_decode_promote_bytes
            << ",\"l2_decode_demote_bytes\":" << st_snap.elastic_l2_decode_demote_bytes
            << ",\"l2_decode_promote_dev_ns\":" << st_snap.elastic_l2_decode_promote_dev_ns
            << ",\"l2_decode_demote_dev_ns\":" << st_snap.elastic_l2_decode_demote_dev_ns
            << ",\"l2_pingpong_promotes\":" << st_snap.elastic_l2_pingpong_promotes
            << ",\"l2_demote_skipped_cold\":" << st_snap.elastic_l2_demote_skipped_cold
            << ",\"l1_cold_recycled\":" << st_snap.l1_cold_recycled
            << ",\"hotspot_profile_loaded_entries\":" << st_snap.hotspot_profile_loaded_entries
            << ",\"hotspot_prefill_l1_experts\":" << st_snap.hotspot_prefill_l1_experts
            << ",\"hotspot_prefill_l2_experts\":" << st_snap.hotspot_prefill_l2_experts
            << ",\"yield_events\":" << st_snap.elastic_yield_events
            << ",\"single_slice_yields\":" << st_snap.elastic_single_slice_yields
            << ",\"multi_slice_yields\":" << st_snap.elastic_multi_slice_yields
            << ",\"reclaim_events\":" << st_snap.elastic_reclaim_events
            << ",\"whole_buffer_reclaims\":" << st_snap.elastic_whole_buffer_reclaims
            << ",\"sync_barriers\":" << st_snap.elastic_sync_barriers
            << ",\"stale_gen_rejections\":" << st_snap.elastic_stale_gen_rejections
            << ",\"single_yield_max_ms\":" << (static_cast<double>(st_snap.elastic_single_yield_ns_max) / 1.0e6)
            << ",\"multi_yield_max_ms\":" << (static_cast<double>(st_snap.elastic_multi_yield_ns_max) / 1.0e6)
            << ",\"single_yield_p95_ms\":" << st_snap.elastic_single_yield_p95_ms
            << ",\"multi_yield_p95_ms\":" << st_snap.elastic_multi_yield_p95_ms
            << "}";
    }
    oss << "},\"layer_decode_stats\":[";
    bool first_ls = true;
    for (std::size_t il = 0; il < layer_decode_stats_.size(); ++il) {
        if (!source_->is_moe_layer(il)) {
            continue;
        }
        const auto & ls = layer_decode_stats_[il];
        const bool is_res = il < phys_is_resident_.size() && phys_is_resident_[il];
        if (!first_ls) oss << ',';
        first_ls = false;
        oss << "{\"layer\":" << il
            << ",\"resident\":" << (is_res ? "true" : "false")
            << ",\"steps\":" << ls.steps
            << ",\"requests\":" << ls.requests
            << ",\"vram_hits\":" << ls.vram_hits
            << ",\"full_vram_hits\":" << ls.full_vram_hits
            << ",\"zero_h2d\":" << ls.zero_h2d
            << ",\"zero_nvme\":" << ls.zero_nvme
            << ",\"hs_hits\":" << ls.hs_hits
            << ",\"nvme_reads\":" << ls.nvme_reads
            << ",\"cold_cpu_experts\":" << ls.cold_cpu_experts
            << "}";
    }
    oss << "],\"devices\":[";

    double min_hit = 1.0, max_hit = 0.0;
    double min_evict = 1.0, max_evict = 0.0;
    double min_cold = 1.0, max_cold = 0.0;
    std::size_t active_gpus = 0;

    for (std::size_t d = 0; d < devices_.size(); ++d) {
        if (d) oss << ',';
        const auto & ds = devices_[d];
        const auto & st = ds.dev_stats;
        const double hit_rate = st.requests > 0
            ? static_cast<double>(st.vram_hits) / static_cast<double>(st.requests) : 0.0;
        const double evict_rate = st.requests > 0
            ? static_cast<double>(st.vram_evictions) / static_cast<double>(st.requests) : 0.0;
        const double cold_rate = st.requests > 0
            ? static_cast<double>(st.cold_cpu_experts) / static_cast<double>(st.requests) : 0.0;

        // Compute low-frequency / empty slot fraction for multi-GPU skew assessment.
        std::size_t total_slots_d = 0;
        std::size_t low_freq_or_empty_d = 0;
        for (const auto & cs : ds.classes) {
            total_slots_d += cs.slots;
            for (std::size_t s = 0; s < cs.slots; ++s) {
                const auto & ent = cs.entries[s];
                if (!ent.occupied || expert_freq_[ent.layer][ent.expert] <= 4) {
                    ++low_freq_or_empty_d;
                }
            }
        }
        const double low_freq_ratio = total_slots_d > 0
            ? static_cast<double>(low_freq_or_empty_d) / static_cast<double>(total_slots_d) : 0.0;

        if (st.requests > 0) {
            min_hit = std::min(min_hit, hit_rate);
            max_hit = std::max(max_hit, hit_rate);
            min_evict = std::min(min_evict, evict_rate);
            max_evict = std::max(max_evict, evict_rate);
            min_cold = std::min(min_cold, cold_rate);
            max_cold = std::max(max_cold, cold_rate);
            ++active_gpus;
        }

        oss << "{\"device_index\":" << st.device_index
            << ",\"backend\":\"" << st.backend_name << "\""
            << ",\"device\":\"" << st.device_name << "\""
            << ",\"topology\":\"" << device_topology_name(st.topology) << "\""
            << ",\"vram_policy\":\"" << vram_policy_name(st.vram_policy) << "\""
            << ",\"cold_cpu_active\":" << (st.cold_cpu_active ? "true" : "false")
            << ",\"owned_layers\":" << st.owned_layers
            << ",\"resident_layers\":" << st.resident_layers
            << ",\"paged_layers\":" << st.paged_layers
            << ",\"model_non_expert_bytes\":" << st.model_non_expert_bytes
            << ",\"kv_and_ssm_bytes\":" << st.kv_and_ssm_bytes
            << ",\"compute_workspace_bytes\":" << st.compute_workspace_bytes
            << ",\"driver_misc_reserve_bytes\":" << st.driver_misc_reserve_bytes
            << ",\"extra_vram_reserve_bytes\":" << st.extra_vram_reserve_bytes
            << ",\"vram_budget_bytes\":" << st.vram_budget_bytes
            << ",\"vram_allocated_bytes\":" << st.vram_allocated_bytes
            << ",\"resident_vram_bytes\":" << st.resident_vram_bytes
            << ",\"paged_vram_bytes\":" << st.paged_vram_bytes
            << ",\"vram_chunks\":" << st.vram_chunks
            << ",\"vram_slots\":" << st.vram_slots
            << ",\"vram_residency_ratio\":" << st.vram_residency_ratio
            << ",\"effective_vram_residency_ratio\":" << st.effective_vram_residency_ratio
            << ",\"requests\":" << st.requests
            << ",\"vram_hits\":" << st.vram_hits
            << ",\"vram_hit_rate\":" << hit_rate
            << ",\"vram_evictions\":" << st.vram_evictions
            << ",\"vram_evict_rate\":" << evict_rate
            << ",\"vram_promotions\":" << st.vram_promotions
            << ",\"cold_cpu_experts\":" << st.cold_cpu_experts
            << ",\"cold_cpu_rate\":" << cold_rate
            << ",\"cold_cpu_ns\":" << st.cold_cpu_ns
            << ",\"low_freq_slot_ratio\":" << low_freq_ratio
            << ",\"h2d_bytes\":" << st.h2d_bytes
            << ",\"copy_ns\":" << st.copy_ns
            << ",\"sync_wait_ns\":" << st.sync_wait_ns
            << "}";
    }
    if (active_gpus == 0) {
        min_hit = max_hit = min_evict = max_evict = min_cold = max_cold = 0.0;
    }
    oss << "],\"multi_gpu_skew\":{\"active_gpus\":" << active_gpus
        << ",\"vram_hit_rate_min\":" << min_hit
        << ",\"vram_hit_rate_max\":" << max_hit
        << ",\"vram_hit_rate_skew\":" << (max_hit - min_hit)
        << ",\"vram_evict_rate_min\":" << min_evict
        << ",\"vram_evict_rate_max\":" << max_evict
        << ",\"vram_evict_rate_skew\":" << (max_evict - min_evict)
        << ",\"cold_cpu_rate_min\":" << min_cold
        << ",\"cold_cpu_rate_max\":" << max_cold
        << ",\"cold_cpu_rate_skew\":" << (max_cold - min_cold)
        << "}}";
    return oss.str();
}


} // namespace ppr
