#include "ppr/llama_ondemand.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>

namespace ppr {
namespace {

constexpr std::size_t graph_nodes = 32;
constexpr std::size_t tensor_alignment = 64;

thread_local std::optional<SlotPoolOptions> tls_slot_pool_options;

template <class T>
void merge_opt(std::optional<T> & dst, const std::optional<T> & primary) {
    if (primary.has_value()) {
        dst = primary;
    }
}

RuntimeOptions merge_runtime_options(const RuntimeOptions & base, const RuntimeOptions & override_opts) {
    RuntimeOptions out = base;
    merge_opt(out.auto_opt, override_opts.auto_opt);
    merge_opt(out.backend, override_opts.backend);
    merge_opt(out.devices, override_opts.devices);
    merge_opt(out.tensor_split, override_opts.tensor_split);
    merge_opt(out.flash_attn, override_opts.flash_attn);
    merge_opt(out.io_engine, override_opts.io_engine);
    merge_opt(out.io_uring_qd, override_opts.io_uring_qd);
    merge_opt(out.io_uring_direct, override_opts.io_uring_direct);
    merge_opt(out.io_uring_direct_slots, override_opts.io_uring_direct_slots);
    merge_opt(out.cs_pretouch, override_opts.cs_pretouch);
    merge_opt(out.expert_fadv_random, override_opts.expert_fadv_random);
    merge_opt(out.expert_fadv_dontneed, override_opts.expert_fadv_dontneed);
    merge_opt(out.nonexpert_pack, override_opts.nonexpert_pack);
    merge_opt(out.nonexpert_pack_madv_seq, override_opts.nonexpert_pack_madv_seq);
    merge_opt(out.prefill_cs_retain, override_opts.prefill_cs_retain);
    merge_opt(out.prefill_double_buffer, override_opts.prefill_double_buffer);
    merge_opt(out.prefill_coalesce_read, override_opts.prefill_coalesce_read);
    merge_opt(out.group_identity_check, override_opts.group_identity_check);
    merge_opt(out.p0_io_threads, override_opts.p0_io_threads);
    merge_opt(out.p0_max_rounds, override_opts.p0_max_rounds);
    merge_opt(out.p0_coalesce_us, override_opts.p0_coalesce_us);
    merge_opt(out.p0_coalesce_min, override_opts.p0_coalesce_min);
    merge_opt(out.p0_tail_wait_us, override_opts.p0_tail_wait_us);
    merge_opt(out.sched_d21, override_opts.sched_d21);
    merge_opt(out.p0_pause_p2, override_opts.p0_pause_p2);
    merge_opt(out.p2_cancel_roles, override_opts.p2_cancel_roles);
    merge_opt(out.p2_role_ready, override_opts.p2_role_ready);
    merge_opt(out.slot_pool.enabled, override_opts.slot_pool.enabled);
    merge_opt(out.slot_pool.class_weights, override_opts.slot_pool.class_weights);
    merge_opt(out.slot_pool.stats_out, override_opts.slot_pool.stats_out);
    merge_opt(out.prefetch_direct, override_opts.prefetch_direct);
    merge_opt(out.linear_predictor, override_opts.linear_predictor);
    merge_opt(out.linear_predictor_tau, override_opts.linear_predictor_tau);
    merge_opt(out.linear_predictor_max_per_layer, override_opts.linear_predictor_max_per_layer);
    merge_opt(out.linear_predictor_gate, override_opts.linear_predictor_gate);
    merge_opt(out.linear_predictor_min_ctx, override_opts.linear_predictor_min_ctx);
    merge_opt(out.linear_predictor_window_ratio, override_opts.linear_predictor_window_ratio);
    merge_opt(out.linear_predictor_min_io_share, override_opts.linear_predictor_min_io_share);
    merge_opt(out.linear_predictor_eval_steps, override_opts.linear_predictor_eval_steps);
    merge_opt(out.linear_predictor_min_hit_rate, override_opts.linear_predictor_min_hit_rate);
    merge_opt(out.linear_predictor_stats_out, override_opts.linear_predictor_stats_out);
    merge_opt(out.desktop_vram_guard, override_opts.desktop_vram_guard);
    merge_opt(out.hetero_io_threads, override_opts.hetero_io_threads);
    merge_opt(out.hetero_vram_policy, override_opts.hetero_vram_policy);
    merge_opt(out.hetero_cold_cpu, override_opts.hetero_cold_cpu);
    merge_opt(out.hetero_cold_threads, override_opts.hetero_cold_threads);
    merge_opt(out.hetero_hs_tiering, override_opts.hetero_hs_tiering);
    merge_opt(out.hetero_prefetch, override_opts.hetero_prefetch);
    merge_opt(out.hetero_max_promo_per_layer, override_opts.hetero_max_promo_per_layer);
    merge_opt(out.hetero_promo_hysteresis, override_opts.hetero_promo_hysteresis);
    merge_opt(out.hetero_promo_grace, override_opts.hetero_promo_grace);
    merge_opt(out.hetero_evict_cooldown, override_opts.hetero_evict_cooldown);
    merge_opt(out.hetero_uma_host_hs, override_opts.hetero_uma_host_hs);
    merge_opt(out.store_recovery_ms, override_opts.store_recovery_ms);
    merge_opt(out.store_recovery_scan_limit, override_opts.store_recovery_scan_limit);
    merge_opt(out.capture_queue_shards, override_opts.capture_queue_shards);
    return out;
}

std::size_t scratch_size(const ExpertSource & source, std::size_t tokens) {
    std::size_t maximum = 0;
    for (std::size_t layer = 0; layer < source.layers(); ++layer) {
        if (!source.is_moe_layer(layer)) {
            continue;
        }
        const auto primary = source.block(layer, 0, source.primary_role(layer));
        const std::size_t n_ff = source.layer_ffn_length(layer);
        const std::size_t n_embd = static_cast<std::size_t>(primary.shape[0]);
        const auto dimensions = capacity_add(capacity_mul(3, n_ff), n_embd);
        const auto per_route = capacity_add(sizeof(std::int32_t), capacity_mul(sizeof(float), dimensions));
        maximum = std::max(maximum, per_route);
    }
    const auto routes = capacity_mul(source.top_k(), tokens);
    return capacity_add(capacity_mul(routes, maximum), 5 * tensor_alignment);
}

std::int32_t expert_id(const ggml_tensor * selected, std::size_t token, std::size_t rank) {
    std::int32_t value;
    const auto * bytes = static_cast<const unsigned char *>(selected->data);
    std::memcpy(&value, bytes + token * selected->nb[1] + rank * selected->nb[0], sizeof(value));
    return value;
}

float expert_weight(const ggml_tensor * weights, std::size_t token, std::size_t rank) {
    float value;
    const auto * bytes = static_cast<const unsigned char *>(weights->data);
    std::memcpy(&value, bytes + token * weights->nb[2] + rank * weights->nb[1], sizeof(value));
    return value;
}

std::uint64_t elapsed_ns(std::chrono::steady_clock::time_point start) {
    const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - start).count();
    return dt > 0 ? static_cast<std::uint64_t>(dt) : 0;
}

} // namespace

ScopedLlamaRuntimeOptions::ScopedLlamaRuntimeOptions(RuntimeOptions options) noexcept
    : guard_(std::make_unique<ScopedLocalRuntimeOptions>(std::move(options))) {}

ScopedLlamaRuntimeOptions::~ScopedLlamaRuntimeOptions() noexcept = default;

ScopedSlotPoolOptions::ScopedSlotPoolOptions(SlotPoolOptions options) noexcept
    : previous_(std::move(tls_slot_pool_options)) {
    tls_slot_pool_options = std::move(options);
}

ScopedSlotPoolOptions::~ScopedSlotPoolOptions() noexcept {
    tls_slot_pool_options = std::move(previous_);
}

CpuExperts::CpuExperts(std::shared_ptr<const ExpertSource> source, std::size_t budget, std::size_t slots,
                       std::size_t max_tokens, int decode_threads, int batch_threads, std::size_t prefetch_slots)
    : CpuExperts(std::move(source),
                 {budget, slots, prefetch_slots, {}, 0, 0, nullptr, nullptr, true, {}, false, nullptr, nullptr, false, {}, {}},
                 max_tokens, decode_threads, batch_threads) {}

CpuExperts::CpuExperts(std::shared_ptr<const ExpertSource> source, CpuExpertConfig config,
                       std::size_t max_tokens, int decode_threads, int batch_threads)
    : source_(std::move(source)), max_tokens_(max_tokens),
      decode_threads_(decode_threads), batch_threads_(batch_threads),
      startup_memory_(inspect_host_memory()), config_(config), effective_policy_(config.residency.policy),
      report_capacity_(config.report_capacity), report_data_(config.report_data),
      route_observer_(config.route_observer), route_observer_data_(config.route_observer_data),
      route_observer_weights_(config.route_observer_weights) {
    if (!source_ || !max_tokens_ || decode_threads_ <= 0 || decode_threads_ > GGML_MAX_N_THREADS ||
        batch_threads_ <= 0 || batch_threads_ > GGML_MAX_N_THREADS ||
        config.slots < source_->top_k() || config.slots >= source_->experts() || source_->experts() > 1024) {
        throw Error(Failure::unsupported, "expected bounded slots covering Top-K and positive thread counts");
    }
    // Resolve all runtime knobs via unified O09 resolver (explicit config > scoped > env > default).
    RuntimeOptions scoped_opts = active_local_runtime_options() ? *active_local_runtime_options() : RuntimeOptions{};
    if (tls_slot_pool_options.has_value()) {
        merge_opt(scoped_opts.slot_pool.enabled, tls_slot_pool_options->enabled);
        merge_opt(scoped_opts.slot_pool.class_weights, tls_slot_pool_options->class_weights);
        merge_opt(scoped_opts.slot_pool.stats_out, tls_slot_pool_options->stats_out);
    }
    RuntimeOptions direct_opts = config.runtime;
    merge_opt(direct_opts.slot_pool.enabled, config.slot_pool.enabled);
    merge_opt(direct_opts.slot_pool.class_weights, config.slot_pool.class_weights);
    merge_opt(direct_opts.slot_pool.stats_out, config.slot_pool.stats_out);
    const RuntimeOptions merged_opts = merge_runtime_options(scoped_opts, direct_opts);
    const auto resolved = resolve_runtime_config(merged_opts, /*resolve_io_backend=*/true);

    prefill_cs_retain_ = resolved.prefill_cs_retain;
    prefill_double_buffer_ = resolved.prefill_double_buffer;
    prefill_coalesce_read_ = resolved.prefill_coalesce_read;
    group_identity_check_ = resolved.group_identity_check;
    cs_pretouch_ = resolved.cs_pretouch;
    slot_pool_enabled_ = resolved.slot_pool_enabled;
    slot_class_weights_ = resolved.slot_class_weights;
    slot_pool_stats_out_ = resolved.slot_pool_stats_out;
    resolved_runtime_opts_ = resolved.to_options();
    io_config_.engine = resolved.io_engine_effective;
    io_config_.uring_qd = resolved.io_uring_qd;
    io_config_.direct_mode = resolved.io_uring_direct;
    io_config_.direct_slots = resolved.io_uring_direct_slots;
    p0_io_threads_ = resolved.p0_io_threads;
    p0_max_rounds_ = resolved.p0_max_rounds;
    p0_coalesce_us_ = resolved.p0_coalesce_us;
    p0_coalesce_min_ = resolved.p0_coalesce_min;
    p0_tail_wait_us_ = resolved.p0_tail_wait_us;

    auto & usage = startup_usage_;
    usage.expert_budget = config.budget;
    usage.bank = capacity_mul(ExpertBuffer::allocation_size(*source_, config.slots, io_config_),
                              prefill_double_buffer_ ? 2 : 1);
    usage.kv = config.kv_bytes;
    usage.output = config.output_bytes;
    usage.mapped_payload = config.weights_mapped ? source_->resident_tensor_bytes() : 0;
    if (!config.weights_mapped) {
        usage.copied_model_bytes = source_->resident_tensor_bytes();
    }
    // Expert .scale / .input_scale tensors are always heap-resident in ExpertSource.
    usage.copied_model_bytes = capacity_add(usage.copied_model_bytes, source_->expert_scale_bytes());
    usage.expert_payload = source_->expert_bytes();
    usage.mapped_working_pages = config.weights_mapped ? source_->mapped_weight_window() : 0;
    if (config.capacity.profile != MemoryProfile::manual && !config.capacity.expert_budget_explicit) {
        auto available = startup_memory_.effective();
        if (config.capacity.host_limit) {
            available = std::min(available.value_or(UINT64_MAX), *config.capacity.host_limit);
        }
        if (available) {
            usage.expert_budget = static_cast<std::size_t>(std::min<std::uint64_t>(SIZE_MAX, *available));
        }
    }
    ledger_ = AllocationLedger::create(usage.expert_budget);
    const auto graph_bytes = graph_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_nodes, false);
    const auto tensor_bytes = scratch_size(*source_, max_tokens_);
    const std::size_t route_per_entry = sizeof(std::int32_t) + (route_observer_weights_ ? sizeof(float) : 0);
    const std::size_t route_scratch_bytes = route_observer_
        ? aligned_allocation_size(capacity_mul(capacity_mul(max_tokens_, source_->top_k()), route_per_entry))
        : 0;
    std::size_t scale_scratch_bytes = 0;
    if (source_->has_expert_scale() || source_->has_expert_input_scale()) {
        std::size_t max_rows_per_role[3][2] = {{0, 0}, {0, 0}, {0, 0}};
        for (std::size_t l = 0; l < source_->layers(); ++l) {
            if (!source_->is_moe_layer(l)) continue;
            for (std::size_t r = 0; r < 3; ++r) {
                if (!source_->has_role(l, roles[r])) continue;
                for (std::size_t k = 0; k < 2; ++k) {
                    const auto sinfo = source_->scale_info(l, roles[r], static_cast<ScaleKind>(k));
                    if (sinfo.present && !sinfo.is_scalar()) {
                        max_rows_per_role[r][k] = std::max(max_rows_per_role[r][k], sinfo.rows_per_expert);
                    }
                }
            }
        }
        const std::size_t max_scale_slots = std::max(config.slots, source_->experts());
        for (std::size_t r = 0; r < 3; ++r) {
            for (std::size_t k = 0; k < 2; ++k) {
                if (max_rows_per_role[r][k] > 0) {
                    scale_scratch_bytes = capacity_add(
                        scale_scratch_bytes,
                        aligned_allocation_size(capacity_mul(capacity_mul(max_scale_slots, max_rows_per_role[r][k]), sizeof(float))));
                }
            }
        }
    }
    usage.expert_workspace = capacity_add(
        capacity_add(
            capacity_add(aligned_allocation_size(graph_bytes), aligned_allocation_size(tensor_bytes)),
            route_scratch_bytes),
        scale_scratch_bytes);
    check_capacity(false);
    const auto threads = std::max(decode_threads_, batch_threads_);
    graph_memory_ = ledger_->allocate(graph_bytes);
    // Shape planning does not touch any Bank, HS, CS or compute payload.
    graph_ctx_.reset(ggml_init({graph_memory_.size(), graph_memory_.data(), true}));
    if (!graph_ctx_) {
        throw Error(Failure::allocation, "cannot initialize expert graph metadata");
    }
    std::size_t work_bytes = 0;
    for (std::size_t layer = 0; layer < source_->layers(); ++layer) {
        if (!source_->is_moe_layer(layer)) {
            continue;
        }
        for (const auto role : roles) {
            if (!source_->has_role(layer, role)) {
                continue;
            }
            const auto type = source_->block(layer, 0, role).type;
            if (!cpu_supports_expert_type(type)) {
                throw Error(Failure::unsupported,
                            std::string("CPU executor does not support expert block type ") + ggml_type_name(type));
            }
        }
        auto * graph = make_group(layer, max_tokens_, source_->layer_top_k(layer), config.slots, nullptr, nullptr);
        work_bytes = std::max(work_bytes, ggml_graph_plan(graph, threads, nullptr).work_size);
    }
    usage.expert_workspace = capacity_add(usage.expert_workspace, aligned_allocation_size(work_bytes));
    check_capacity(false);
    tensor_memory_ = ledger_->allocate(tensor_bytes);
    if (tensor_memory_.data()) {
        std::memset(tensor_memory_.data(), 0, tensor_memory_.size());
    }
    work_memory_ = ledger_->allocate(work_bytes);
    if (route_scratch_bytes > 0) {
        route_scratch_memory_ = ledger_->allocate(route_scratch_bytes);
    }
    bank_ = std::make_unique<ExpertBuffer>(source_, ledger_, config.slots, p0_io_threads_, io_config_);
    if (prefill_double_buffer_) {
        alt_bank_ = std::make_unique<ExpertBuffer>(source_, ledger_, config.slots, p0_io_threads_, io_config_);
    }
    auto params = ggml_threadpool_params_default(threads);
    params.poll = 0;
    threadpool_.reset(ggml_threadpool_new(&params));
    if (!threadpool_) {
        throw Error(Failure::allocation, "cannot create the CPU expert thread pool");
    }
    if (!config.defer_capacity) {
        allocate_pools();
    }
}

CpuExperts::~CpuExperts() noexcept {
    if (slot_pool_ && !slot_pool_stats_out_.empty()) {
        try {
            errno = 0;
            std::ofstream out(slot_pool_stats_out_, std::ios::binary | std::ios::trunc);
            if (!out) {
                std::cerr << "PPR diagnostic write failed (slot-pool-stats-out='"
                          << slot_pool_stats_out_ << "'): "
                          << (errno ? std::strerror(errno) : "cannot open output file") << '\n';
            } else {
                out << slot_pool_->stats_json() << '\n';
                out.flush();
                if (!out.good()) {
                    std::cerr << "PPR diagnostic write failed (slot-pool-stats-out='"
                              << slot_pool_stats_out_ << "'): "
                              << (errno ? std::strerror(errno) : "write/flush error") << '\n';
                }
            }
        } catch (const std::exception & err) {
            try {
                std::cerr << "PPR diagnostic write failed (slot-pool-stats-out='"
                          << slot_pool_stats_out_ << "'): " << err.what() << '\n';
            } catch (...) {
            }
        } catch (...) {
        }
    }
}

void CpuExperts::allocate_pools() {
    ScopedLocalRuntimeOptions opts_guard(resolved_runtime_opts_);
    auto & usage = startup_usage_;
    const auto & options = config_.capacity;
    const auto base = check_cpu_capacity("single", usage, startup_memory_, options);
    if (!base.error.empty()) {
        check_capacity(true);
    }
    auto residency = config_.residency;
    const auto profile = options.profile;
    const bool automatic = profile != MemoryProfile::manual;
    if (automatic && !options.cs_policy_explicit && residency.policy == CsPolicy::single &&
            (!options.cs_budget_explicit || residency.budget)) {
        residency.policy = CsPolicy::shared;
    }
    const auto expert_headroom = usage.expert_budget - base.expert_floor;
    const auto room = std::min(expert_headroom, base.host.discretionary());
    const auto remaining = [](std::size_t cap, std::size_t used) { return cap - std::min(cap, used); };

    auto prefetch_slots = config_.prefetch_slots;
    const bool explicit_slots = options.prefetch_slots_explicit || prefetch_slots;
    if (!explicit_slots && options.prefetch_enabled && options.hs_budget) {
        prefetch_slots = slot_pool_enabled_
            ? std::size_t{64}
            : ExpertPrefetch::slots_for_budget(*source_, *options.hs_budget, 64);
    }
    const bool want_direct_sp_prefetch = slot_pool_enabled_ && (prefetch_slots > 0 || options.prefetch_enabled);
    const auto requested_hs = want_direct_sp_prefetch
        ? ExpertPrefetch::direct_slot_pool_allocation_size(*source_)
        : ExpertPrefetch::allocation_size(*source_, prefetch_slots);
    const auto predictor_room = (requested_hs || want_direct_sp_prefetch)
        ? remaining(base.host.discretionary(), predictor_runtime_allowance)
        : base.host.discretionary();
    if (options.hs_budget && requested_hs > *options.hs_budget) {
        throw Error(Failure::insufficient_budget, "prefetch slots need " + std::to_string(requested_hs) +
                    " bytes, exceeding the explicit HS budget " + std::to_string(*options.hs_budget));
    }

    const bool explicit_cs_budget = options.cs_budget_explicit || residency.budget;
    if (residency.policy == CsPolicy::shared && automatic && !explicit_cs_budget) {
        residency.budget = std::min(base.discretionary.cs, remaining(std::min(room, predictor_room), requested_hs));
        if (!ExpertPrefetch::slots_for_budget(*source_, residency.budget, 1)) {
            residency = {};
        }
    } else if (residency.policy == CsPolicy::fixed && automatic && !residency.layer_slots) {
        residency.quota_percent = profile == MemoryProfile::conservative ? 50 :
                                  profile == MemoryProfile::aggressive ? 200 : 100;
        if (!explicit_cs_budget) {
            auto desired = plan_residency(residency_layout(*source_), residency);
            const auto budget = std::min(base.discretionary.cs, remaining(std::min(room, predictor_room), requested_hs));
            if (desired.bytes > budget) {
                throw Error(Failure::insufficient_budget, "fixed profile CS needs " + std::to_string(desired.bytes) +
                            " bytes, available " + std::to_string(budget) + " bytes");
            }
        }
    }
    if (slot_pool_enabled_) {
        SlotPoolConfig sp_cfg{residency, slot_class_weights_};
        auto sp_plan = plan_slot_pool(*source_, sp_cfg);
        std::size_t decode_work_bytes = work_memory_.size();
        for (const auto & cls : sp_plan.classes) {
            if (!cls.fallback_to_bank && !cls.layers.empty()) {
                auto * graph = make_group_ptrs(cls.layers[0], 1, source_->top_k(), cls.slots, nullptr, nullptr);
                decode_work_bytes = std::max(
                    decode_work_bytes,
                    ggml_graph_plan(graph, decode_threads_, nullptr).work_size);
            }
        }
        const std::size_t aligned_decode_work = aligned_allocation_size(decode_work_bytes);
        if (aligned_decode_work > work_memory_.size()) {
            usage.expert_workspace = capacity_add(
                usage.expert_workspace, aligned_decode_work - work_memory_.size());
        }
        usage.cs = sp_plan.total_bytes;
        usage.cs_slots = sp_plan.total_slots;
        effective_policy_ = sp_plan.policy;
        if (!explicit_slots && options.prefetch_enabled) {
            prefetch_slots = 64;
        }
        const bool enable_sp_prefetch = (prefetch_slots > 0);
        usage.hs = enable_sp_prefetch ? ExpertPrefetch::direct_slot_pool_allocation_size(*source_) : 0;
        usage.hs_slots = prefetch_slots;
        check_capacity(true);
        if (aligned_decode_work > work_memory_.size()) {
            work_memory_ = {};
            work_memory_ = ledger_->allocate(decode_work_bytes);
        }
        slot_pool_ = std::make_unique<SlotPool>(std::move(sp_plan), ledger_, cs_pretouch_);
        if (enable_sp_prefetch) {
            prefetch_ = std::make_unique<ExpertPrefetch>(
                source_, ledger_, slot_pool_.get(), std::min<std::size_t>(prefetch_slots, 64));
        }
        return;
    }

    auto plan = plan_residency(residency_layout(*source_), residency);
    usage.cs = plan.bytes;
    usage.cs_slots = plan.slots;
    effective_policy_ = plan.policy;
    if (!explicit_slots && options.prefetch_enabled && !options.hs_budget && base.host.prediction_fits()) {
        const auto expert_room = remaining(expert_headroom, usage.cs);
        const auto host_room = remaining(remaining(base.host.discretionary(), usage.cs), predictor_runtime_allowance);
        prefetch_slots = ExpertPrefetch::slots_for_budget(*source_,
            std::min({base.discretionary.hs, expert_room, host_room}), base.discretionary.prefetch_slot_limit);
    }
    usage.hs = ExpertPrefetch::allocation_size(*source_, prefetch_slots);
    usage.hs_slots = prefetch_slots;
    check_capacity(true);
    residency_ = std::make_unique<ExpertResidency>(std::move(plan), ledger_, cs_pretouch_);
    if (prefetch_slots) {
        prefetch_ = std::make_unique<ExpertPrefetch>(source_, ledger_, prefetch_slots);
    }
}

void CpuExperts::check_capacity(bool report_on_success) const {
    const auto report = check_cpu_capacity(cs_policy_name(effective_policy_), startup_usage_, startup_memory_,
                                           config_.capacity);
    if (report_capacity_ && (report_on_success || !report.error.empty())) {
        report_capacity_(report_data_, report.json().c_str());
    }
    if (!report.error.empty()) {
        throw Error(Failure::insufficient_budget, report.error);
    }
}

void CpuExperts::reserve_context_workspace(std::size_t graph_bytes, std::size_t kv_bytes) {
    startup_usage_.context_graph = graph_bytes;
    startup_usage_.context_graph_measured = true;
    startup_usage_.kv = kv_bytes;
    try {
        if (config_.defer_capacity) {
            allocate_pools();
        } else {
            check_capacity(true);
        }
    } catch (...) {
        startup_usage_.context_graph_measured = false;
        throw;
    }
}

ggml_cgraph * CpuExperts::make_group_ptrs(std::size_t layer, std::size_t tokens, std::size_t top_k,
                                          std::size_t slots, void * input,
                                          const std::array<const void *, 3> * role_ptrs,
                                          const std::array<std::array<const float *, 2>, 3> * scale_ptrs) {
    auto * context = graph_ctx_.get();
    ggml_reset(context);
    const auto layout = source_->layer_layout(layer);
    std::array<ggml_tensor *, 3> experts{nullptr, nullptr, nullptr};
    std::array<std::array<ggml_tensor *, 2>, 3> scales{};
    for (const auto role : roles) {
        if (!source_->has_role(layer, role)) {
            continue;
        }
        const auto r = static_cast<std::size_t>(role);
        const auto block = source_->block(layer, 0, role);
        auto * tensor = ggml_new_tensor_3d(context, block.type, block.shape[0], block.shape[1], slots);
        if (tensor->nb[1] != block.row_bytes || tensor->nb[2] != block.bytes) {
            throw Error(Failure::unsupported, "CPU tensor layout differs from the source layout");
        }
        if (role_ptrs) {
            tensor->data = const_cast<void *>((*role_ptrs)[r]);
        }
        experts[r] = tensor;
        for (const auto kind : {ScaleKind::weight, ScaleKind::input}) {
            const auto k = static_cast<std::size_t>(kind);
            const auto sinfo = source_->scale_info(layer, role, kind);
            if (!sinfo.present) {
                continue;
            }
            ggml_tensor * st = nullptr;
            if (sinfo.is_scalar()) {
                st = ggml_new_tensor_1d(context, GGML_TYPE_F32, 1);
            } else if (sinfo.rows_per_expert == 1) {
                st = ggml_new_tensor_1d(context, GGML_TYPE_F32, static_cast<std::int64_t>(slots));
            } else {
                st = ggml_new_tensor_2d(context, GGML_TYPE_F32,
                                        static_cast<std::int64_t>(sinfo.rows_per_expert),
                                        static_cast<std::int64_t>(slots));
            }
            if (scale_ptrs) {
                st->data = const_cast<float *>((*scale_ptrs)[r][k]);
            }
            scales[r][k] = st;
        }
    }
    ggml_tensor * in_ref = experts[0] ? experts[0] : experts[1];
    auto * x = ggml_new_tensor_3d(context, GGML_TYPE_F32, in_ref->ne[0], 1, tokens);
    x->data = input;
    group_ids_ = ggml_new_tensor_2d(context, GGML_TYPE_I32, top_k, tokens);

    std::size_t offset = 0;
    auto alloc_tensor = [&](ggml_tensor * tensor) {
        if (!role_ptrs) {
            return;
        }
        const auto bytes = ggml_nbytes(tensor);
        if (offset > tensor_memory_.size() || bytes > tensor_memory_.size() - offset) {
            throw Error(Failure::insufficient_budget, "expert graph tensor storage exhausted");
        }
        tensor->data = static_cast<unsigned char *>(tensor_memory_.data()) + offset;
        offset += (bytes + tensor_alignment - 1) & ~(tensor_alignment - 1);
    };
    alloc_tensor(group_ids_);

    auto make_mmid = [&](std::size_t r, ggml_tensor * cur_x) -> ggml_tensor * {
        auto * res = ggml_mul_mat_id_ext(context, experts[r], cur_x, group_ids_, scales[r][0], scales[r][1]);
        if (experts[r]->type == GGML_TYPE_NVFP4) {
            ggml_prec_set_acc(res, GGML_PREC_BF16);
        }
        if (source_->role_prec_a4_disabled(layer, static_cast<Role>(r))) {
            ggml_prec_set_src(res, GGML_PREC_Q8, 1);
        }
        return res;
    };

    ggml_tensor * act = nullptr;
    if (layout == ExpertLayout::fused_gate_up_2role) {
        auto * gate_up = make_mmid(0, x);
        alloc_tensor(gate_up);
        const std::int64_t n_ff = gate_up->ne[0] / 2;
        auto * gate = ggml_view_3d(context, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                                   gate_up->nb[1], gate_up->nb[2], 0);
        auto * up = ggml_view_3d(context, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                                 gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
        act = ggml_swiglu_split(context, gate, up);
        alloc_tensor(act);
    } else if (layout == ExpertLayout::ungated_2role) {
        auto * up = make_mmid(1, x);
        alloc_tensor(up);
        auto * relu = ggml_relu(context, up);
        alloc_tensor(relu);
        act = ggml_sqr(context, relu);
        alloc_tensor(act);
    } else {
        auto * gate = make_mmid(0, x);
        auto * up = make_mmid(1, x);
        act = ggml_swiglu_split(context, gate, up);
        alloc_tensor(gate);
        alloc_tensor(up);
        alloc_tensor(act);
    }
    group_output_ = make_mmid(2, act);
    alloc_tensor(group_output_);
    auto * graph = ggml_new_graph_custom(context, graph_nodes, false);
    ggml_build_forward_expand(graph, group_output_);
    return graph;
}

ggml_cgraph * CpuExperts::make_group(std::size_t layer, std::size_t tokens, std::size_t top_k,
                                    std::size_t slots, void * input, const ExpertBuffer::Lease * lease) {
    if (!lease) {
        return make_group_ptrs(layer, tokens, top_k, slots, input, nullptr);
    }
    const std::array<const void *, 3> ptrs{
        lease->data(Role::gate), lease->data(Role::up), lease->data(Role::down)};
    return make_group_ptrs(layer, tokens, top_k, slots, input, &ptrs);
}

ggml_tensor * CpuExperts::build(ggml_context * context, ggml_tensor * input,
                               ggml_tensor * selected, ggml_tensor * positions, std::size_t layer,
                               ggml_tensor * weights) {
    // The layer number is stored in op_params. The only opaque pointer is the
    // owning llama context's executor, whose lifetime covers graph reuse.
    if (weights && !positions) {
        throw Error(Failure::invalid_group, "route weights require positions");
    }
    if (!ggml_is_contiguous(input)) {
        input = ggml_cont(context, input);
    }
    if (weights && !ggml_is_contiguous(weights)) {
        weights = ggml_cont(context, weights);
    }
    ggml_tensor * args[] = {input, selected, positions, weights};
    const bool might_prefetch = prefetch_ || (!capacity_complete() &&
        (config_.prefetch_slots || config_.capacity.prefetch_enabled));
    const int n_args = weights ? 4 : ((positions && (might_prefetch || route_observer_)) ? 3 : 2);
    auto * output = ggml_custom_4d(context, GGML_TYPE_F32, input->ne[0], selected->ne[0],
                                   selected->ne[1], 1, args, n_args, compute, 1, this);
    static_assert(sizeof(output->op_params) - sizeof(std::int32_t) >= sizeof(ggml_custom_op_t) + 2 * sizeof(void *));
    output->op_params[GGML_MAX_OP_PARAMS / sizeof(std::int32_t) - 1] = static_cast<std::int32_t>(layer);
    return output;
}

void CpuExperts::run_eval(ggml_tensor * output, CpuExperts & self) noexcept {
    if (self.failed()) {
        return;
    }
    const auto layer = output->op_params[GGML_MAX_OP_PARAMS / sizeof(std::int32_t) - 1];
    try {
        self.evaluate(output, static_cast<std::size_t>(layer));
    } catch (...) {
        self.failure_ = std::current_exception();
    }
}

void CpuExperts::compute(ggml_tensor * output, int thread, int threads, void * userdata) noexcept {
    // GGML dispatches GGML_OP_CUSTOM on all 0..params->nth-1 graph workers and
    // executes ggml_barrier(state->threadpool) after every node and at graph end.
    // Keeping non-zero workers asleep on a futex avoids spinning against the inner
    // expert threadpool and P0 I/O workers while resetting cleanly on last exit.
    auto & self = *static_cast<CpuExperts *>(userdata);
    if (threads <= 1) {
        if (thread == 0) {
            run_eval(output, self);
        }
        return;
    }
    if (thread == 0) {
        struct SignalGuard {
            CpuExperts & owner;
            int total_threads;
            ~SignalGuard() noexcept {
                bool notify = false;
                {
                    std::lock_guard<std::mutex> lock(owner.compute_sync_mutex_);
                    owner.compute_eval_done_ = true;
                    ++owner.compute_exited_;
                    if (owner.compute_exited_ >= total_threads) {
                        owner.compute_eval_done_ = false;
                        owner.compute_exited_ = 0;
                    } else {
                        notify = true;
                    }
                }
                if (notify) {
                    owner.compute_sync_cv_.notify_all();
                }
            }
        } guard{self, threads};
        {
            std::lock_guard<std::mutex> lock(self.compute_sync_mutex_);
            if (self.compute_eval_done_ || self.compute_exited_ != 0) {
                // Recover cleanly from any prior aborted graph invocation rather
                // than permanently poisoning the context.
                self.compute_eval_done_ = false;
                self.compute_exited_ = 0;
            }
        }
        run_eval(output, self);
        return;
    }
    std::unique_lock<std::mutex> lock(self.compute_sync_mutex_);
    self.compute_sync_cv_.wait(lock, [&] { return self.compute_eval_done_; });
    ++self.compute_exited_;
    if (self.compute_exited_ >= threads) {
        self.compute_eval_done_ = false;
        self.compute_exited_ = 0;
    }
}

void CpuExperts::evaluate(ggml_tensor * output, std::size_t layer) {
    if ((!residency_ && !slot_pool_) || !bank_) {
        throw Error(Failure::insufficient_budget, "expert pools were not admitted for this context");
    }
    const auto * input = output->src[0];
    const auto * selected = output->src[1];
    const auto tokens = static_cast<std::size_t>(selected->ne[1]);
    const auto top_k = static_cast<std::size_t>(selected->ne[0]);
    const auto layout = source_->block(layer, 0, source_->primary_role(layer));
    if (tokens == 0 || tokens > max_tokens_ || top_k != source_->layer_top_k(layer) ||
        input->type != GGML_TYPE_F32 || !ggml_is_contiguous(input) ||
        input->ne[0] != layout.shape[0] || input->ne[1] != selected->ne[1] ||
        selected->type != GGML_TYPE_I32 || selected->ne[2] != 1 || selected->ne[3] != 1) {
        throw Error(Failure::invalid_group, "unsupported CPU expert graph input");
    }
    const bool observe_routes = route_observer_ != nullptr;
    const bool observe_weights = observe_routes && route_observer_weights_;
    const auto * weights = observe_weights ? output->src[3] : nullptr;
    if (observe_weights) {
        if (!weights || weights->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(weights) || weights->nb[0] != sizeof(float) ||
            weights->ne[0] != 1 || weights->ne[1] != static_cast<std::int64_t>(top_k) ||
            weights->ne[2] != static_cast<std::int64_t>(tokens) || weights->ne[3] != 1) {
            throw Error(Failure::invalid_group, "unsupported CPU expert route weights input");
        }
    }
    std::uint64_t first = 0;
    std::uint64_t end = 0;
    const auto * positions = output->src[2];
    if (positions && positions->type == GGML_TYPE_I32 &&
            positions->ne[0] >= static_cast<std::int64_t>(tokens) && ggml_is_contiguous(positions)) {
        const auto * pos = static_cast<const std::int32_t *>(positions->data);
        // Output selection can shorten the final layer. Use cached data only
        // when every position for this particular consumer is explicit.
        if (pos[0] >= 0 && positions->ne[0] == static_cast<std::int64_t>(tokens) &&
                static_cast<std::int64_t>(pos[tokens - 1]) - pos[0] == static_cast<std::int64_t>(tokens - 1)) {
            first = static_cast<std::uint64_t>(pos[0]);
            end = first + tokens;
        }
    }
    std::array<bool, 1024> needed{};
    std::int32_t * route_ids = nullptr;
    float * route_weights = nullptr;
    if (observe_routes) {
        const std::size_t route_count = tokens * top_k;
        const std::size_t ids_bytes = route_count * sizeof(std::int32_t);
        const std::size_t total_bytes = ids_bytes + (observe_weights ? route_count * sizeof(float) : 0);
        if (total_bytes > route_scratch_memory_.size()) {
            throw Error(Failure::insufficient_budget, "route observer scratch storage exhausted");
        }
        auto * base = static_cast<unsigned char *>(route_scratch_memory_.data());
        route_ids = reinterpret_cast<std::int32_t *>(base);
        if (observe_weights) {
            route_weights = reinterpret_cast<float *>(base + ids_bytes);
        }
    }
    for (std::size_t token = 0; token < tokens; ++token) {
        for (std::size_t rank = 0; rank < top_k; ++rank) {
            const auto id = expert_id(selected, token, rank);
            if (id < 0 || static_cast<std::size_t>(id) >= source_->layer_experts(layer)) {
                throw Error(Failure::out_of_range, "router emitted an out-of-range expert");
            }
            for (std::size_t previous = 0; previous < rank; ++previous) {
                if (id == expert_id(selected, token, previous)) {
                    throw Error(Failure::invalid_group, "router emitted a duplicate expert for a token");
                }
            }
            needed[id] = true;
            if (observe_routes) {
                const std::size_t idx = token * top_k + rank;
                route_ids[idx] = id;
                if (observe_weights) {
                    route_weights[idx] = expert_weight(weights, token, rank);
                }
            }
        }
    }
    struct DemandEndGuard {
        ExpertPrefetch * pf = nullptr;
        ~DemandEndGuard() noexcept {
            if (pf) {
                pf->end_demand();
            }
        }
    } demand_end_guard;
    // Mark current-layer prefetched entries as demanded BEFORE route_observer_ runs
    // so spatial predictions submitted for (layer + 1) cannot expire ready entries
    // needed by the current layer.
    if (prefetch_) {
        prefetch_->begin_demand(first, end, layer, needed.data(), source_->experts());
        demand_end_guard.pf = prefetch_.get();
    }
    if (observe_routes) {
        const std::uint64_t observer_pos =
            first < end ? first : std::numeric_limits<std::uint64_t>::max();
        route_observer_(observer_pos, tokens, layer, top_k, route_ids,
                        observe_weights ? route_weights : nullptr,
                        route_observer_data_);
    }

    const auto capacity = bank_->stats().slots;
    std::array<std::int32_t, 1024> unique_experts;
    std::size_t n_unique = 0;
    for (std::size_t expert = 0; expert < source_->experts(); ++expert) {
        if (needed[expert]) {
            unique_experts[n_unique++] = static_cast<std::int32_t>(expert);
        }
    }
    const bool is_prefill_ubatch =
        (ubatch_phase_ == BatchPhase::prefill || ubatch_phase_ == BatchPhase::prefill_final);
    const bool is_final_prefill_ubatch =
        (ubatch_phase_ == BatchPhase::prefill_final && ubatch_is_last_);
    const bool track_prefill_compute =
        is_prefill_ubatch || (ubatch_phase_ == BatchPhase::unknown && tokens > 1);
    std::array<bool, 1024> last_tok_needed{};
    if (is_prefill_ubatch && prefill_cs_retain_ == PrefillCsRetain::last_token && is_final_prefill_ubatch) {
        const std::size_t last_tok = tokens - 1;
        for (std::size_t rank = 0; rank < top_k; ++rank) {
            const auto id = expert_id(selected, last_tok, rank);
            last_tok_needed[id] = true;
        }
    }

    std::array<std::int32_t, 1024> slot_for;
    const auto threads = tokens == 1 ? decode_threads_ : batch_threads_;
    const bool use_async_p0 = (p0_io_threads_ > 1) || (tokens == 1 && p0_max_rounds_ > 1);
    auto & prep_ns_counter = tokens == 1 ? prepare_decode_ns_ : prepare_prefill_ns_;
    auto & prep_groups_counter = tokens == 1 ? prepare_decode_groups_ : prepare_prefill_groups_;

    const auto cs_has_slots = [&]() -> bool {
        return slot_pool_ ? (slot_pool_->stats().slots > 0) : (residency_ && residency_->stats().slots > 0);
    };
    const auto cs_contains = [&](std::size_t l, std::size_t id) -> bool {
        return slot_pool_ ? slot_pool_->contains(l, id) : residency_->contains(l, id);
    };
    const auto cs_copy = [&](std::size_t l, std::size_t id, Role role, void * dst, std::size_t bytes) -> bool {
        return slot_pool_ ? slot_pool_->copy(l, id, role, dst, bytes) : residency_->copy(l, id, role, dst, bytes);
    };
    const auto cs_retain = [&](std::size_t l, std::size_t id, const std::array<const void *, 3> & blocks) {
        if (slot_pool_) {
            slot_pool_->retain(l, id, blocks);
        } else {
            residency_->retain(l, id, blocks);
        }
    };

    const auto retain_group_deterministic = [&](const std::int32_t * g_ids, std::size_t g_count,
                                                const std::array<const void *, 3> & role_ptrs) {
        if (!cs_has_slots()) {
            return;
        }
        std::array<std::size_t, 3> sizes{};
        std::array<const unsigned char *, 3> data{};
        std::size_t expert_total_bytes = 0;
        for (const auto role : roles) {
            const auto index = static_cast<std::size_t>(role);
            if (!source_->has_role(layer, role)) {
                sizes[index] = 0;
                data[index] = nullptr;
                continue;
            }
            sizes[index] = source_->block(layer, 0, role).bytes;
            data[index] = static_cast<const unsigned char *>(role_ptrs[index]);
            expert_total_bytes += sizes[index];
        }
        for (std::size_t slot = 0; slot < g_count; ++slot) {
            const auto id = g_ids[slot];
            bool should_retain = true;
            if (is_prefill_ubatch) {
                if (prefill_cs_retain_ == PrefillCsRetain::skip) {
                    should_retain = false;
                } else if (prefill_cs_retain_ == PrefillCsRetain::last_token) {
                    should_retain = is_final_prefill_ubatch && last_tok_needed[id];
                }
            }
            const bool already_in_cs = cs_contains(layer, id);
            if (!should_retain) {
                if (!already_in_cs) {
                    prefill_cs_skipped_.fetch_add(1, std::memory_order_relaxed);
                }
                continue;
            }
            cs_retain(layer, id, {data[0] + slot * sizes[0],
                                  data[1] + slot * sizes[1],
                                  data[2] + slot * sizes[2]});
            if (is_prefill_ubatch && !already_in_cs && cs_contains(layer, id)) {
                prefill_cs_retained_.fetch_add(1, std::memory_order_relaxed);
                prefill_cs_retain_bytes_.fetch_add(expert_total_bytes, std::memory_order_relaxed);
            }
        }
    };

    const bool layer_has_scales = source_->has_expert_scale() || source_->has_expert_input_scale();
    auto prepare_scale_ptrs = [&](std::size_t total_slots,
                                  std::size_t active_count,
                                  auto && get_slot,
                                  auto && get_expert,
                                  std::array<std::array<const float *, 2>, 3> & out_ptrs) {
        out_ptrs = {};
        if (!layer_has_scales) {
            return;
        }
        for (const auto role : roles) {
            if (!source_->has_role(layer, role)) {
                continue;
            }
            const auto r = static_cast<std::size_t>(role);
            for (const auto kind : {ScaleKind::weight, ScaleKind::input}) {
                const auto k = static_cast<std::size_t>(kind);
                const auto sinfo = source_->scale_info(layer, role, kind);
                if (!sinfo.present) {
                    continue;
                }
                if (sinfo.is_scalar()) {
                    out_ptrs[r][k] = source_->scale_data(layer, role, kind);
                    continue;
                }
                const std::size_t rows = sinfo.rows_per_expert;
                const std::size_t need = total_slots * rows;
                auto & buf = slot_scale_scratch_[r][k];
                if (buf.size() < need) {
                    buf.resize(need, 0.0f);
                }
                for (std::size_t i = 0; i < active_count; ++i) {
                    const std::size_t s_idx = get_slot(i);
                    const std::size_t e_idx = get_expert(i);
                    const float * src_s = source_->expert_scale_ptr(layer, e_idx, role, kind);
                    std::memcpy(buf.data() + s_idx * rows, src_s, rows * sizeof(float));
                }
                out_ptrs[r][k] = buf.data();
            }
        }
    };

    const auto compute_subset_for = [&](const std::int32_t * g_ids,
                                        std::size_t g_count,
                                        const std::array<const void *, 3> & role_ptrs,
                                        const bool * run_slot /* nullptr = all slots */) {
        std::array<std::array<const float *, 2>, 3> scale_ptrs{};
        if (layer_has_scales) {
            prepare_scale_ptrs(
                g_count, g_count,
                [](std::size_t i) { return i; },
                [&](std::size_t i) { return static_cast<std::size_t>(g_ids[i]); },
                scale_ptrs);
        }
        auto * graph = make_group_ptrs(layer, tokens, top_k, g_count, input->data, &role_ptrs,
                                       layer_has_scales ? &scale_ptrs : nullptr);
        auto * remapped = static_cast<std::int32_t *>(group_ids_->data);
        for (std::size_t token = 0; token < tokens; ++token) {
            for (std::size_t rank = 0; rank < top_k; ++rank) {
                const auto s = slot_for[expert_id(selected, token, rank)];
                remapped[token * top_k + rank] =
                    (s >= 0 && (!run_slot || run_slot[s])) ? s : -1;
            }
        }
        auto plan = ggml_graph_plan(graph, threads, threadpool_.get());
        if (plan.work_size > work_memory_.size()) {
            throw Error(Failure::insufficient_budget, "CPU expert plan exceeds preallocated workspace");
        }
        plan.work_data = static_cast<std::uint8_t *>(work_memory_.data());
        if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) {
            throw Error(Failure::compute, "CPU expert group compute failed");
        }
        auto * destination = static_cast<unsigned char *>(output->data);
        const auto * contributions = static_cast<const unsigned char *>(group_output_->data);
        for (std::size_t token = 0; token < tokens; ++token) {
            for (std::size_t rank = 0; rank < top_k; ++rank) {
                if (remapped[token * top_k + rank] >= 0) {
                    std::memcpy(destination + token * output->nb[2] + rank * output->nb[1],
                                contributions + token * group_output_->nb[2] + rank * group_output_->nb[1],
                                layout.shape[0] * sizeof(float));
                }
            }
        }
    };

    const std::size_t num_groups = n_unique > 0 ? (n_unique + capacity - 1) / capacity : 0;
    if (alt_bank_ && num_groups >= 2 && tokens > 1 && ubatch_phase_ != BatchPhase::decode) {
        // 7.1 Double-buffered same-layer group overlap: compute group g on banks[g & 1]
        // while reading group g+1 asynchronously into banks[(g+1) & 1].
        bool any_layer_cs_miss = false;
        for (std::size_t i = 0; i < n_unique; ++i) {
            if (!cs_contains(layer, unique_experts[i])) {
                any_layer_cs_miss = true;
                break;
            }
        }
        ExpertPrefetch::DemandIoGuard demand_guard(any_layer_cs_miss ? prefetch_.get() : nullptr);
        ExpertBuffer * banks[2] = {bank_.get(), alt_bank_.get()};

        auto launch_group = [&](std::size_t g_idx) -> ExpertBuffer::AsyncGroup {
            const std::size_t begin = g_idx * capacity;
            const std::size_t g_count = std::min(capacity, n_unique - begin);
            const auto * g_ids = unique_experts.data() + begin;
            const auto t0 = std::chrono::steady_clock::now();
            auto grp = banks[g_idx & 1]->prepare_async(
                layer, g_ids, g_count,
                [&](std::int32_t id, Role role, void * destination, std::size_t bytes) {
                    if (cs_copy(layer, id, role, destination, bytes)) {
                        return true;
                    }
                    if (prefetch_ && first < end && prefetch_->has_ready_expert(first, end, layer, id)) {
                        return prefetch_->copy(first, end, layer, id, role, destination, bytes);
                    }
                    return false;
                },
                prefetch_ && first < end
                    ? ExpertBuffer::CachedBlock([pf = prefetch_.get(), first, end, layer](
                          std::int32_t id, Role role, void * destination, std::size_t bytes) {
                          return pf->copy(first, end, layer, id, role, destination, bytes);
                      })
                    : ExpertBuffer::CachedBlock{},
                PrepareOptions{prefill_coalesce_read_, group_identity_check_, true});
            const auto launch_ns = elapsed_ns(t0);
            prep_ns_counter.fetch_add(launch_ns, std::memory_order_relaxed);
            prefill_db_exposed_wait_ns_.fetch_add(launch_ns, std::memory_order_relaxed);
            if (grp.missing_task_count() > 0) {
                p0_parallel_groups_.fetch_add(1, std::memory_order_relaxed);
                p0_parallel_blocks_.fetch_add(grp.missing_block_count(), std::memory_order_relaxed);
            }
            return grp;
        };

        std::uint64_t cur_disk_blocks = 0;
        std::uint64_t nxt_disk_blocks = 0;
        struct UnwindDiskGuard {
            std::atomic<std::uint64_t> & sink;
            std::uint64_t & cur_ref;
            std::uint64_t & nxt_ref;
            ~UnwindDiskGuard() noexcept {
                if (cur_ref) {
                    sink.fetch_add(cur_ref, std::memory_order_relaxed);
                }
                if (nxt_ref) {
                    sink.fetch_add(nxt_ref, std::memory_order_relaxed);
                }
            }
        } unwind_disk_guard{p0_parallel_disk_blocks_, cur_disk_blocks, nxt_disk_blocks};
        // Declaration order: nxt_grp is destroyed BEFORE cur_grp on exception unwind,
        // draining alt-bank workers before unwinding unwind_disk_guard and demand_guard.
        std::optional<ExpertBuffer::AsyncGroup> cur_grp;
        std::optional<ExpertBuffer::AsyncGroup> nxt_grp;

        cur_grp.emplace(launch_group(0));
        cur_grp->set_disk_blocks_sink(&cur_disk_blocks);

        for (std::size_t g = 0; g < num_groups; ++g) {
            const std::size_t begin = g * capacity;
            const std::size_t g_count = std::min(capacity, n_unique - begin);
            const auto * g_ids = unique_experts.data() + begin;
            last_active_bank_ = banks[g & 1];

            // 1. Wait & finalize current group (blocking exposed wait).
            {
                const auto t_wait = std::chrono::steady_clock::now();
                try {
                    cur_grp->wait_all_and_finalize();
                } catch (...) {
                    const auto wns = elapsed_ns(t_wait);
                    prep_ns_counter.fetch_add(wns, std::memory_order_relaxed);
                    prep_groups_counter.fetch_add(1, std::memory_order_relaxed);
                    prefill_db_exposed_wait_ns_.fetch_add(wns, std::memory_order_relaxed);
                    throw;
                }
                const auto wns = elapsed_ns(t_wait);
                prep_ns_counter.fetch_add(wns, std::memory_order_relaxed);
                prep_groups_counter.fetch_add(1, std::memory_order_relaxed);
                prefill_db_exposed_wait_ns_.fetch_add(wns, std::memory_order_relaxed);
                prefill_db_groups_.fetch_add(1, std::memory_order_relaxed);
                p0_parallel_disk_blocks_.fetch_add(cur_disk_blocks, std::memory_order_relaxed);
                cur_disk_blocks = 0;
            }

            const std::array<const void *, 3> role_ptrs{
                cur_grp->data(Role::gate), cur_grp->data(Role::up), cur_grp->data(Role::down)};

            // 2. Deterministic CS retain BEFORE launching group g+1 so residency_ sees
            // the exact same copy/retain sequence as the single-Bank path.
            retain_group_deterministic(g_ids, g_count, role_ptrs);

            // 3. Launch group g+1 async read into the other Bank before computing group g.
            if (g + 1 < num_groups) {
                nxt_disk_blocks = 0;
                nxt_grp.emplace(launch_group(g + 1));
                nxt_grp->set_disk_blocks_sink(&nxt_disk_blocks);
                prefill_db_overlap_launches_.fetch_add(1, std::memory_order_relaxed);
            }

            // 4. Compute group g on banks[g & 1] while banks[(g+1) & 1] reads group g+1.
            std::fill_n(slot_for.begin(), source_->experts(), -1);
            for (std::size_t s = 0; s < g_count; ++s) {
                slot_for[g_ids[s]] = static_cast<std::int32_t>(s);
            }
            const auto t_comp = std::chrono::steady_clock::now();
            compute_subset_for(g_ids, g_count, role_ptrs, nullptr);
            const auto cns = elapsed_ns(t_comp);
            prefill_db_compute_ns_.fetch_add(cns, std::memory_order_relaxed);
            if (track_prefill_compute) {
                prefill_compute_ns_.fetch_add(cns, std::memory_order_relaxed);
            }

            // 5. Release current Bank lease and advance to next group.
            cur_grp.reset();
            if (nxt_grp) {
                cur_grp.emplace(std::move(*nxt_grp));
                nxt_grp.reset();
                cur_disk_blocks = 0;
                nxt_disk_blocks = 0;
                cur_grp->set_disk_blocks_sink(&cur_disk_blocks);
            }
        }
        source_->verify_identity();
        return;
    }

    // Stage B1 zero-copy BankClass SlotPool Decode fast path (tokens == 1, non-prefill):
    // CS hits are pinned in-place (0 memcpy); CS misses are read directly into
    // physical SlotPool slots via bank_'s BatchIoBackend/worker pool (0 Bank copy,
    // 0 trailing retain copy); ggml_mul_mat_id indexes physical slots directly.
    // Single-token prefill microbatches stay on the regular path so PPR_PREFILL_CS_RETAIN
    // (skip / last_token) and prefill_cs_skipped_/retained_ telemetry are honored.
    if (tokens == 1 && !is_prefill_ubatch && slot_pool_ && slot_pool_->supports_layer(layer) && n_unique > 0) {
        last_active_bank_ = bank_.get();
        const std::size_t count = n_unique;
        const auto * ids = unique_experts.data();
        std::fill_n(slot_for.begin(), source_->experts(), -1);
        for (std::size_t s = 0; s < count; ++s) {
            slot_for[ids[s]] = static_cast<std::int32_t>(s);
        }

        // Declaration order: lease is declared BEFORE AsyncGroup so on any exception
        // unwind, AsyncGroup destroys FIRST (draining all P0 workers & io_uring CQEs),
        // and only then DecodeLease rolls back reading slots -> free and unpins hits.
        auto lease = slot_pool_->acquire_decode_group(layer, ids, count);
        bool any_cs_miss = false;
        for (std::size_t s = 0; s < count; ++s) {
            if (!lease.already_ready()[s]) {
                any_cs_miss = true;
                break;
            }
        }

        const auto compute_subset_pool = [&](const bool * run_slot /* nullptr = all slots */) {
            std::array<std::array<const float *, 2>, 3> scale_ptrs{};
            if (layer_has_scales) {
                prepare_scale_ptrs(
                    lease.class_slots(), count,
                    [&](std::size_t i) { return lease.physical_slot(i); },
                    [&](std::size_t i) { return static_cast<std::size_t>(ids[i]); },
                    scale_ptrs);
            }
            auto * graph = make_group_ptrs(layer, 1, top_k, lease.class_slots(),
                                           input->data, &lease.pool_role_ptrs(),
                                           layer_has_scales ? &scale_ptrs : nullptr);
            auto * remapped = static_cast<std::int32_t *>(group_ids_->data);
            for (std::size_t rank = 0; rank < top_k; ++rank) {
                const auto logical_s = slot_for[expert_id(selected, 0, rank)];
                remapped[rank] = (logical_s >= 0 && (!run_slot || run_slot[logical_s]))
                    ? static_cast<std::int32_t>(lease.physical_slot(static_cast<std::size_t>(logical_s)))
                    : -1;
            }
            auto plan = ggml_graph_plan(graph, threads, threadpool_.get());
            if (plan.work_size > work_memory_.size()) {
                throw Error(Failure::insufficient_budget,
                            "CPU expert SlotPool plan exceeds preallocated workspace");
            }
            plan.work_data = static_cast<std::uint8_t *>(work_memory_.data());
            if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) {
                throw Error(Failure::compute, "CPU expert SlotPool group compute failed");
            }
            auto * destination = static_cast<unsigned char *>(output->data);
            const auto * contributions = static_cast<const unsigned char *>(group_output_->data);
            for (std::size_t rank = 0; rank < top_k; ++rank) {
                if (remapped[rank] >= 0) {
                    std::memcpy(destination + rank * output->nb[1],
                                contributions + rank * group_output_->nb[1],
                                layout.shape[0] * sizeof(float));
                }
            }
        };

        const bool allow_direct =
            track_prefill_compute || io_config_.direct_mode == IoDirectMode::all ||
            io_config_.direct_mode == IoDirectMode::auto_select;
        if (!use_async_p0) {
            {
                ExpertPrefetch::DemandIoGuard demand_guard(any_cs_miss ? prefetch_.get() : nullptr);
                const auto t0 = std::chrono::steady_clock::now();
                try {
                    bank_->prepare_external(
                        layer, ids, count, lease.dest_ptrs(), lease.already_ready(),
                        prefetch_ && first < end
                            ? ExpertBuffer::CachedBlock([&](std::int32_t id, Role role, void * dst, std::size_t bytes) {
                                  return prefetch_->copy(first, end, layer, id, role, dst, bytes);
                              })
                            : ExpertBuffer::CachedBlock{},
                        PrepareOptions{false, group_identity_check_, allow_direct});
                } catch (...) {
                    const auto dt = elapsed_ns(t0);
                    prep_ns_counter.fetch_add(dt, std::memory_order_relaxed);
                    prep_groups_counter.fetch_add(1, std::memory_order_relaxed);
                    p0_io_wait_ns_.fetch_add(dt, std::memory_order_relaxed);
                    throw;
                }
                const auto dt = elapsed_ns(t0);
                prep_ns_counter.fetch_add(dt, std::memory_order_relaxed);
                prep_groups_counter.fetch_add(1, std::memory_order_relaxed);
                p0_io_wait_ns_.fetch_add(dt, std::memory_order_relaxed);
            }
            const auto t_comp = std::chrono::steady_clock::now();
            compute_subset_pool(nullptr);
            const auto cns = elapsed_ns(t_comp);
            p0_pass1_comp_ns_.fetch_add(cns, std::memory_order_relaxed);
            p0_rounds_1_.fetch_add(1, std::memory_order_relaxed);
            p0_pass1_experts_.fetch_add(count, std::memory_order_relaxed);
            if (track_prefill_compute) {
                prefill_compute_ns_.fetch_add(cns, std::memory_order_relaxed);
            }
            lease.commit();
            source_->verify_identity();
            return;
        }

        const bool allow_multi_round = (p0_max_rounds_ > 1);
        const std::size_t effective_max_rounds = allow_multi_round ? p0_max_rounds_ : 1;
        const PrepareOptions prepare_options{
            false,
            group_identity_check_ && !allow_multi_round,
            allow_direct};
        ExpertPrefetch::DemandIoGuard demand_guard(any_cs_miss ? prefetch_.get() : nullptr);

        std::uint64_t group_prep_ns = 0;
        std::uint64_t group_io_wait_ns = 0;
        std::uint64_t group_coalesce_idle_ns = 0;
        std::uint64_t group_tail_idle_ns = 0;
        std::uint64_t group_disk_blocks = 0;
        std::size_t group_rounds = 0;
        struct PoolAsyncPrepGuard {
            CpuExperts & owner;
            std::atomic<std::uint64_t> & ns;
            std::atomic<std::uint64_t> & groups;
            std::uint64_t & prep_accum;
            std::uint64_t & io_wait_accum;
            std::uint64_t & coalesce_accum;
            std::uint64_t & tail_accum;
            std::uint64_t & disk_blocks_accum;
            std::size_t & rounds_accum;
            bool committed = false;
            void commit() noexcept {
                if (!committed) {
                    committed = true;
                    ns.fetch_add(prep_accum, std::memory_order_relaxed);
                    groups.fetch_add(1, std::memory_order_relaxed);
                    owner.p0_io_wait_ns_.fetch_add(io_wait_accum, std::memory_order_relaxed);
                    owner.p0_coalesce_idle_ns_.fetch_add(coalesce_accum, std::memory_order_relaxed);
                    owner.p0_tail_idle_ns_.fetch_add(tail_accum, std::memory_order_relaxed);
                    if (rounds_accum == 1) {
                        owner.p0_rounds_1_.fetch_add(1, std::memory_order_relaxed);
                    } else if (rounds_accum == 2) {
                        owner.p0_rounds_2_.fetch_add(1, std::memory_order_relaxed);
                    } else if (rounds_accum > 2) {
                        owner.p0_rounds_gt2_.fetch_add(1, std::memory_order_relaxed);
                    }
                    owner.p0_parallel_disk_blocks_.fetch_add(disk_blocks_accum, std::memory_order_relaxed);
                }
            }
            ~PoolAsyncPrepGuard() noexcept { commit(); }
        } async_prep_guard{
            *this, prep_ns_counter, prep_groups_counter,
            group_prep_ns, group_io_wait_ns, group_coalesce_idle_ns, group_tail_idle_ns,
            group_disk_blocks, group_rounds};

        const auto t_start = std::chrono::steady_clock::now();
        auto group = bank_->prepare_external_async(
            layer, ids, count, lease.dest_ptrs(), lease.already_ready(),
            prefetch_ && first < end
                ? ExpertBuffer::CachedBlock([pf = prefetch_.get(), first, end, layer](
                      std::int32_t id, Role role, void * dst, std::size_t bytes) {
                      return pf->copy(first, end, layer, id, role, dst, bytes);
                  })
                : ExpertBuffer::CachedBlock{},
            prepare_options);
        const auto start_ns = elapsed_ns(t_start);
        group_prep_ns += start_ns;
        group_io_wait_ns += start_ns;
        group.set_disk_blocks_sink(&group_disk_blocks);

        if (group.missing_task_count() == 0) {
            demand_guard.release();
        } else {
            p0_parallel_groups_.fetch_add(1, std::memory_order_relaxed);
            p0_parallel_blocks_.fetch_add(group.missing_block_count(), std::memory_order_relaxed);
        }

        if (effective_max_rounds <= 1 || group.missing_task_count() == 0) {
            const auto t_wait = std::chrono::steady_clock::now();
            group.wait_all_and_finalize();
            const auto wns = elapsed_ns(t_wait);
            group_prep_ns += wns;
            group_io_wait_ns += wns;
            group_disk_blocks = group.disk_blocks_read();
            group_rounds = 1;
            demand_guard.release();
            async_prep_guard.commit();
            const auto t_comp = std::chrono::steady_clock::now();
            compute_subset_pool(nullptr);
            const auto cns = elapsed_ns(t_comp);
            p0_pass1_comp_ns_.fetch_add(cns, std::memory_order_relaxed);
            p0_pass1_experts_.fetch_add(count, std::memory_order_relaxed);
            if (track_prefill_compute) {
                prefill_compute_ns_.fetch_add(cns, std::memory_order_relaxed);
            }
            lease.commit();
            source_->verify_identity();
            return;
        }

        std::array<bool, 1024> slot_computed{};
        std::size_t computed_count = 0;
        std::size_t round = 0;
        while (computed_count < count) {
            ++round;
            group_rounds = round;
            const std::size_t remaining = count - computed_count;

            if (group.has_error()) {
                const auto t_err = std::chrono::steady_clock::now();
                group.wait_all_and_finalize();
                const auto ens = elapsed_ns(t_err);
                group_prep_ns += ens;
                group_io_wait_ns += ens;
            }

            if (round >= effective_max_rounds) {
                const auto t_wait = std::chrono::steady_clock::now();
                group.wait_all_and_finalize();
                const auto wns = elapsed_ns(t_wait);
                group_prep_ns += wns;
                group_io_wait_ns += wns;
                p0_pass2_wait_ns_.fetch_add(wns, std::memory_order_relaxed);
                demand_guard.release();
            } else {
                std::size_t ready_avail = group.ready_uncomputed(slot_computed.data());
                if (ready_avail == remaining) {
                } else if (p0_coalesce_us_ == 0) {
                    if (ready_avail == 0) {
                        const auto t_wait = std::chrono::steady_clock::now();
                        group.wait_all_and_finalize();
                        const auto wns = elapsed_ns(t_wait);
                        group_prep_ns += wns;
                        group_io_wait_ns += wns;
                        demand_guard.release();
                    }
                } else {
                    const std::size_t target_m = std::min(
                        remaining, p0_coalesce_min_ > 0 ? p0_coalesce_min_ : (remaining + 1) / 2);
                    if (ready_avail < target_m) {
                        p0_coalesce_waits_.fetch_add(1, std::memory_order_relaxed);
                        const auto t_coal = std::chrono::steady_clock::now();
                        group.wait_for_batch(slot_computed.data(), target_m, p0_coalesce_us_);
                        const auto coal_ns = elapsed_ns(t_coal);
                        group_prep_ns += coal_ns;
                        group_coalesce_idle_ns += coal_ns;
                        ready_avail = group.ready_uncomputed(slot_computed.data());
                        if (ready_avail == 0 && !group.has_error()) {
                            const auto t_io = std::chrono::steady_clock::now();
                            group.wait_for_batch(slot_computed.data(), 1, 0);
                            const auto io_ns = elapsed_ns(t_io);
                            group_prep_ns += io_ns;
                            group_io_wait_ns += io_ns;
                            ready_avail = group.ready_uncomputed(slot_computed.data());
                        }
                        if (ready_avail == remaining) {
                            p0_coalesce_hit_all_.fetch_add(1, std::memory_order_relaxed);
                        }
                    } else if (p0_tail_wait_us_ > 0 && ready_avail + 1 == remaining && prefetch_ && first < end) {
                        bool last_in_hs = false;
                        for (std::size_t s = 0; s < count; ++s) {
                            if (!slot_computed[s] && !group.is_slot_ready(s)) {
                                last_in_hs = prefetch_->is_inflight_expert(first, end, layer, ids[s]);
                                break;
                            }
                        }
                        if (last_in_hs) {
                            p0_coalesce_waits_.fetch_add(1, std::memory_order_relaxed);
                            const auto t_tail = std::chrono::steady_clock::now();
                            group.wait_for_batch(slot_computed.data(), remaining, p0_tail_wait_us_);
                            const auto tail_ns = elapsed_ns(t_tail);
                            group_prep_ns += tail_ns;
                            group_tail_idle_ns += tail_ns;
                            if (group.ready_uncomputed(slot_computed.data()) == remaining) {
                                p0_coalesce_hit_all_.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    }
                }
            }

            if (group.has_error()) {
                const auto t_err = std::chrono::steady_clock::now();
                group.wait_all_and_finalize();
                const auto ens = elapsed_ns(t_err);
                group_prep_ns += ens;
                group_io_wait_ns += ens;
            }

            std::array<bool, 1024> run_slot{};
            std::size_t batch_experts = 0;
            for (std::size_t s = 0; s < count; ++s) {
                if (!slot_computed[s] && group.is_slot_ready(s)) {
                    run_slot[s] = true;
                    ++batch_experts;
                }
            }
            if (computed_count + batch_experts == count) {
                const auto t_fin = std::chrono::steady_clock::now();
                group.wait_all_and_finalize();
                const auto fns = elapsed_ns(t_fin);
                group_prep_ns += fns;
                group_io_wait_ns += fns;
                demand_guard.release();
            }

            const bool is_overlapped_pass1 = (round == 1 && computed_count + batch_experts < count);
            const auto t_comp = std::chrono::steady_clock::now();
            compute_subset_pool(run_slot.data());
            const auto comp_ns = elapsed_ns(t_comp);
            if (round == 1) {
                p0_pass1_comp_ns_.fetch_add(comp_ns, std::memory_order_relaxed);
                if (is_overlapped_pass1) {
                    p0_pass1_overlap_comp_ns_.fetch_add(comp_ns, std::memory_order_relaxed);
                }
            } else {
                p0_pass2_comp_ns_.fetch_add(comp_ns, std::memory_order_relaxed);
            }
            if (track_prefill_compute) {
                prefill_compute_ns_.fetch_add(comp_ns, std::memory_order_relaxed);
            }

            for (std::size_t s = 0; s < count; ++s) {
                if (run_slot[s]) {
                    slot_computed[s] = true;
                }
            }
            computed_count += batch_experts;
            if (round == 1) {
                p0_pass1_experts_.fetch_add(batch_experts, std::memory_order_relaxed);
            } else if (round == 2) {
                p0_pass2_experts_.fetch_add(batch_experts, std::memory_order_relaxed);
            }
        }

        group.wait_all_and_finalize();
        group_disk_blocks = group.disk_blocks_read();
        demand_guard.release();
        async_prep_guard.commit();
        lease.commit();
        source_->verify_identity();
        return;
    }

    for (std::size_t g = 0; g < num_groups; ++g) {
        last_active_bank_ = bank_.get();
        const std::size_t begin = g * capacity;
        const std::size_t count = std::min(capacity, n_unique - begin);
        const auto * ids = unique_experts.data() + begin;
        std::fill_n(slot_for.begin(), source_->experts(), -1);
        for (std::size_t s = 0; s < count; ++s) {
            slot_for[ids[s]] = static_cast<std::int32_t>(s);
        }

        bool any_cs_miss = false;
        for (std::size_t slot = 0; slot < count; ++slot) {
            if (!cs_contains(layer, ids[slot])) {
                any_cs_miss = true;
                break;
            }
        }

        const auto compute_subset = [&](const std::array<const void *, 3> & role_ptrs,
                                        const bool * run_slot /* nullptr = all slots */) {
            compute_subset_for(ids, count, role_ptrs, run_slot);
        };

        if (!use_async_p0) {
            // Original synchronous QD=1 path (with DemandIoGuard when prefetch is active).
            struct PrepareTimer {
                std::atomic<std::uint64_t> & ns;
                std::atomic<std::uint64_t> & groups;
                std::atomic<std::uint64_t> * io_wait_ns;
                std::chrono::steady_clock::time_point start;
                ~PrepareTimer() noexcept {
                    const auto dt = elapsed_ns(start);
                    ns.fetch_add(dt, std::memory_order_relaxed);
                    groups.fetch_add(1, std::memory_order_relaxed);
                    if (io_wait_ns) {
                        io_wait_ns->fetch_add(dt, std::memory_order_relaxed);
                    }
                }
            };
            const auto lease = [&] {
                ExpertPrefetch::DemandIoGuard demand_guard(any_cs_miss ? prefetch_.get() : nullptr);
                PrepareTimer timer{
                    prep_ns_counter, prep_groups_counter,
                    tokens == 1 ? &p0_io_wait_ns_ : nullptr,
                    std::chrono::steady_clock::now()};
                return bank_->prepare(layer, ids, count,
                    [&](std::int32_t id, Role role, void * destination, std::size_t bytes) {
                        return cs_copy(layer, id, role, destination, bytes) ||
                               (prefetch_ && first < end && prefetch_->copy(first, end, layer, id, role, destination, bytes));
                    },
                    PrepareOptions{
                        prefill_coalesce_read_ && (tokens > 1 || p0_max_rounds_ <= 1),
                        group_identity_check_ && !(tokens == 1 && p0_max_rounds_ > 1),
                        track_prefill_compute || io_config_.direct_mode == IoDirectMode::all ||
                            io_config_.direct_mode == IoDirectMode::auto_select});
            }();
            const std::array<const void *, 3> role_ptrs{
                lease.data(Role::gate), lease.data(Role::up), lease.data(Role::down)};
            retain_group_deterministic(ids, count, role_ptrs);
            const auto t_comp = std::chrono::steady_clock::now();
            compute_subset(role_ptrs, nullptr);
            const auto cns = elapsed_ns(t_comp);
            if (tokens == 1) {
                p0_pass1_comp_ns_.fetch_add(cns, std::memory_order_relaxed);
                p0_rounds_1_.fetch_add(1, std::memory_order_relaxed);
                p0_pass1_experts_.fetch_add(count, std::memory_order_relaxed);
            }
            if (track_prefill_compute) {
                prefill_compute_ns_.fetch_add(cns, std::memory_order_relaxed);
            }
            continue;
        }

        // Concurrent P0 read + dynamic max_rounds / bounded coalesce execution path.
        const bool allow_multi_round = (tokens == 1 && p0_max_rounds_ > 1);
        const std::size_t effective_max_rounds = allow_multi_round ? p0_max_rounds_ : 1;
        // 7.3b never skips block-level checks on the multi-round decode path:
        // round 1 starts computing before the whole group has been read.
        const PrepareOptions prepare_options{
            prefill_coalesce_read_ && (tokens > 1 || effective_max_rounds <= 1),
            group_identity_check_ && !allow_multi_round,
            track_prefill_compute || io_config_.direct_mode == IoDirectMode::all ||
                io_config_.direct_mode == IoDirectMode::auto_select};
        ExpertPrefetch::DemandIoGuard demand_guard(any_cs_miss ? prefetch_.get() : nullptr);

        std::uint64_t group_prep_ns = 0;
        std::uint64_t group_io_wait_ns = 0;
        std::uint64_t group_coalesce_idle_ns = 0;
        std::uint64_t group_tail_idle_ns = 0;
        std::uint64_t group_disk_blocks = 0;
        std::size_t group_rounds = 0;
        struct AsyncPrepGuard {
            CpuExperts & owner;
            std::atomic<std::uint64_t> & ns;
            std::atomic<std::uint64_t> & groups;
            bool is_decode;
            std::uint64_t & prep_accum;
            std::uint64_t & io_wait_accum;
            std::uint64_t & coalesce_accum;
            std::uint64_t & tail_accum;
            std::uint64_t & disk_blocks_accum;
            std::size_t & rounds_accum;
            bool committed = false;
            void commit() noexcept {
                if (!committed) {
                    committed = true;
                    ns.fetch_add(prep_accum, std::memory_order_relaxed);
                    groups.fetch_add(1, std::memory_order_relaxed);
                    if (is_decode) {
                        owner.p0_io_wait_ns_.fetch_add(io_wait_accum, std::memory_order_relaxed);
                        owner.p0_coalesce_idle_ns_.fetch_add(coalesce_accum, std::memory_order_relaxed);
                        owner.p0_tail_idle_ns_.fetch_add(tail_accum, std::memory_order_relaxed);
                        if (rounds_accum == 1) {
                            owner.p0_rounds_1_.fetch_add(1, std::memory_order_relaxed);
                        } else if (rounds_accum == 2) {
                            owner.p0_rounds_2_.fetch_add(1, std::memory_order_relaxed);
                        } else if (rounds_accum > 2) {
                            owner.p0_rounds_gt2_.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    owner.p0_parallel_disk_blocks_.fetch_add(disk_blocks_accum, std::memory_order_relaxed);
                }
            }
            ~AsyncPrepGuard() noexcept { commit(); }
        } async_prep_guard{
            *this, prep_ns_counter, prep_groups_counter, tokens == 1,
            group_prep_ns, group_io_wait_ns, group_coalesce_idle_ns, group_tail_idle_ns,
            group_disk_blocks, group_rounds};

        const auto t_start = std::chrono::steady_clock::now();
        auto group = bank_->prepare_async(
            layer, ids, count,
            // copy_immediate: zero-wait CS hits & already-ready HS hits
            [&](std::int32_t id, Role role, void * destination, std::size_t bytes) {
                if (cs_copy(layer, id, role, destination, bytes)) {
                    return true;
                }
                if (prefetch_ && first < end && prefetch_->has_ready_expert(first, end, layer, id)) {
                    return prefetch_->copy(first, end, layer, id, role, destination, bytes);
                }
                return false;
            },
            // copy_deferred: executed on P0 worker threads before source_->read()
            prefetch_ && first < end
                ? ExpertBuffer::CachedBlock([pf = prefetch_.get(), first, end, layer](
                      std::int32_t id, Role role, void * destination, std::size_t bytes) {
                      return pf->copy(first, end, layer, id, role, destination, bytes);
                  })
                : ExpertBuffer::CachedBlock{},
            prepare_options);
        const auto start_ns = elapsed_ns(t_start);
        group_prep_ns += start_ns;
        group_io_wait_ns += start_ns;
        group.set_disk_blocks_sink(&group_disk_blocks);

        if (group.missing_task_count() == 0) {
            demand_guard.release();
        } else {
            p0_parallel_groups_.fetch_add(1, std::memory_order_relaxed);
            p0_parallel_blocks_.fetch_add(group.missing_block_count(), std::memory_order_relaxed);
        }

        const std::array<const void *, 3> role_ptrs{
            group.data(Role::gate), group.data(Role::up), group.data(Role::down)};

        if (effective_max_rounds <= 1 || group.missing_task_count() == 0) {
            const auto t_wait = std::chrono::steady_clock::now();
            group.wait_all_and_finalize();
            const auto wns = elapsed_ns(t_wait);
            group_prep_ns += wns;
            group_io_wait_ns += wns;
            group_disk_blocks = group.disk_blocks_read();
            group_rounds = 1;
            demand_guard.release();
            async_prep_guard.commit();
            retain_group_deterministic(ids, count, role_ptrs);
            const auto t_comp = std::chrono::steady_clock::now();
            compute_subset(role_ptrs, nullptr);
            const auto cns = elapsed_ns(t_comp);
            if (tokens == 1) {
                p0_pass1_comp_ns_.fetch_add(cns, std::memory_order_relaxed);
                p0_pass1_experts_.fetch_add(count, std::memory_order_relaxed);
            }
            if (track_prefill_compute) {
                prefill_compute_ns_.fetch_add(cns, std::memory_order_relaxed);
            }
            continue;
        }

        // Dynamic multi-round loop (1..effective_max_rounds, arbitrary top_k).
        std::array<bool, 1024> slot_computed{};
        std::size_t computed_count = 0;
        std::size_t round = 0;
        while (computed_count < count) {
            ++round;
            group_rounds = round;
            const std::size_t remaining = count - computed_count;

            if (group.has_error()) {
                const auto t_err = std::chrono::steady_clock::now();
                group.wait_all_and_finalize(); // rethrows I/O error cleanly
                const auto ens = elapsed_ns(t_err);
                group_prep_ns += ens;
                group_io_wait_ns += ens;
            }

            if (round >= effective_max_rounds) {
                const auto t_wait = std::chrono::steady_clock::now();
                group.wait_all_and_finalize();
                const auto wns = elapsed_ns(t_wait);
                group_prep_ns += wns;
                group_io_wait_ns += wns;
                p0_pass2_wait_ns_.fetch_add(wns, std::memory_order_relaxed);
                demand_guard.release();
            } else {
                std::size_t ready_avail = group.ready_uncomputed(slot_computed.data());
                if (ready_avail == remaining) {
                    // All remaining experts already ready -> finish in this round.
                } else if (p0_coalesce_us_ == 0) {
                    // Mode 1: immediate execution. If 0 ready, wait all (collapse to 1 round).
                    if (ready_avail == 0) {
                        const auto t_wait = std::chrono::steady_clock::now();
                        group.wait_all_and_finalize();
                        const auto wns = elapsed_ns(t_wait);
                        group_prep_ns += wns;
                        group_io_wait_ns += wns;
                        demand_guard.release();
                    }
                } else {
                    // Mode 2: bounded coalesce wait toward target_m (default ceil(remaining / 2)).
                    const std::size_t target_m = std::min(
                        remaining, p0_coalesce_min_ > 0 ? p0_coalesce_min_ : (remaining + 1) / 2);
                    if (ready_avail < target_m) {
                        p0_coalesce_waits_.fetch_add(1, std::memory_order_relaxed);
                        const auto t_coal = std::chrono::steady_clock::now();
                        group.wait_for_batch(slot_computed.data(), target_m, p0_coalesce_us_);
                        const auto coal_ns = elapsed_ns(t_coal);
                        group_prep_ns += coal_ns;
                        group_coalesce_idle_ns += coal_ns;
                        ready_avail = group.ready_uncomputed(slot_computed.data());
                        if (ready_avail == 0 && !group.has_error()) {
                            // Unbounded fallback wait for the first ready expert is real I/O wait,
                            // accounted separately from bounded coalesce idle time.
                            const auto t_io = std::chrono::steady_clock::now();
                            group.wait_for_batch(slot_computed.data(), 1, 0);
                            const auto io_ns = elapsed_ns(t_io);
                            group_prep_ns += io_ns;
                            group_io_wait_ns += io_ns;
                            ready_avail = group.ready_uncomputed(slot_computed.data());
                        }
                        if (ready_avail == remaining) {
                            p0_coalesce_hit_all_.fetch_add(1, std::memory_order_relaxed);
                        }
                    } else if (p0_tail_wait_us_ > 0 && ready_avail + 1 == remaining && prefetch_ && first < end) {
                        // Optional tail wait when the single remaining expert is already in-flight in HS.
                        bool last_in_hs = false;
                        for (std::size_t s = 0; s < count; ++s) {
                            if (!slot_computed[s] && !group.is_slot_ready(s)) {
                                last_in_hs = prefetch_->is_inflight_expert(first, end, layer, ids[s]);
                                break;
                            }
                        }
                        if (last_in_hs) {
                            p0_coalesce_waits_.fetch_add(1, std::memory_order_relaxed);
                            const auto t_tail = std::chrono::steady_clock::now();
                            group.wait_for_batch(slot_computed.data(), remaining, p0_tail_wait_us_);
                            const auto tail_ns = elapsed_ns(t_tail);
                            group_prep_ns += tail_ns;
                            group_tail_idle_ns += tail_ns;
                            if (group.ready_uncomputed(slot_computed.data()) == remaining) {
                                p0_coalesce_hit_all_.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    }
                }
            }

            if (group.has_error()) {
                const auto t_err = std::chrono::steady_clock::now();
                group.wait_all_and_finalize(); // rethrows cleanly
                const auto ens = elapsed_ns(t_err);
                group_prep_ns += ens;
                group_io_wait_ns += ens;
            }

            std::array<bool, 1024> run_slot{};
            std::size_t batch_experts = 0;
            for (std::size_t s = 0; s < count; ++s) {
                if (!slot_computed[s] && group.is_slot_ready(s)) {
                    run_slot[s] = true;
                    ++batch_experts;
                }
            }
            if (computed_count + batch_experts == count) {
                // Final round: finalize P0 reads & release P2 gate before final matmul.
                const auto t_fin = std::chrono::steady_clock::now();
                group.wait_all_and_finalize();
                const auto fns = elapsed_ns(t_fin);
                group_prep_ns += fns;
                group_io_wait_ns += fns;
                demand_guard.release();
            }

            const bool is_overlapped_pass1 = (round == 1 && computed_count + batch_experts < count);
            const auto t_comp = std::chrono::steady_clock::now();
            compute_subset(role_ptrs, run_slot.data());
            const auto comp_ns = elapsed_ns(t_comp);
            if (round == 1) {
                p0_pass1_comp_ns_.fetch_add(comp_ns, std::memory_order_relaxed);
                if (is_overlapped_pass1) {
                    p0_pass1_overlap_comp_ns_.fetch_add(comp_ns, std::memory_order_relaxed);
                }
            } else {
                p0_pass2_comp_ns_.fetch_add(comp_ns, std::memory_order_relaxed);
            }
            if (track_prefill_compute) {
                prefill_compute_ns_.fetch_add(comp_ns, std::memory_order_relaxed);
            }

            for (std::size_t s = 0; s < count; ++s) {
                if (run_slot[s]) {
                    slot_computed[s] = true;
                }
            }
            computed_count += batch_experts;
            if (round == 1) {
                p0_pass1_experts_.fetch_add(batch_experts, std::memory_order_relaxed);
            } else if (round == 2) {
                p0_pass2_experts_.fetch_add(batch_experts, std::memory_order_relaxed);
            }
        }

        // Guarantee finalize (idempotent) + deterministic slot-order CS retain.
        group.wait_all_and_finalize();
        group_disk_blocks = group.disk_blocks_read();
        demand_guard.release();
        async_prep_guard.commit();
        retain_group_deterministic(ids, count, role_ptrs);
    }
    source_->verify_identity();
}

bool CpuExperts::replace_predictions(std::uint64_t revision, std::vector<ExpertRequest> requests) {
    if (!prefetch_ || failed()) {
        return false;
    }
    requests.erase(std::remove_if(requests.begin(), requests.end(), [&](const auto & request) {
        return request.expert >= 0 &&
               (slot_pool_ ? slot_pool_->contains(request.layer, request.expert)
                           : residency_->contains(request.layer, request.expert));
    }), requests.end());
    return prefetch_->replace(revision, std::move(requests));
}

BufferStats CpuExperts::reads() const {
    auto combined = bank_->stats();
    if (alt_bank_) {
        const auto alt = alt_bank_->stats();
        combined.bank_bytes += alt.bank_bytes;
        // Double buffering holds live groups in both banks concurrently.
        combined.peak_used_bytes = capacity_add(combined.peak_used_bytes, alt.peak_used_bytes);
        combined.groups_ready += alt.groups_ready;
        combined.groups_failed += alt.groups_failed;
        combined.groups_released += alt.groups_released;
        combined.blocks_read += alt.blocks_read;
        combined.bytes_read += alt.bytes_read;
        combined.cached_blocks += alt.cached_blocks;
    }
    return combined;
}

GroupStatus CpuExperts::group_status() const {
    if (alt_bank_) {
        const auto alt = alt_bank_->status();
        const auto primary = bank_->status();
        if (alt.state == GroupState::failed && primary.state != GroupState::failed) {
            return alt;
        }
        if (primary.state == GroupState::failed) {
            return primary;
        }
        if (last_active_bank_) {
            return last_active_bank_->status();
        }
        return primary;
    }
    return bank_->status();
}

PrefetchStats CpuExperts::prefetch_stats() const {
    auto st = prefetch_ ? prefetch_->stats() : PrefetchStats{};
    if (prefetch_ && prefetch_->uses_direct_slot_pool() && slot_pool_) {
        st.hit_blocks = slot_pool_->prefetch_zerocopy_hits() * roles.size();
        st.bytes_copied = slot_pool_->prefetch_zerocopy_bytes();
    }
    return st;
}

void CpuExperts::check_failure() const {
    if (failed()) {
        std::rethrow_exception(failure_);
    }
}

} // namespace ppr
