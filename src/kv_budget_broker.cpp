#include "ppr/kv_budget_broker.hpp"
#include "ppr/kv_b3_codec.hpp"

#include <algorithm>
#include <cctype>
#include <limits>
#include <numeric>
#include <utility>

namespace ppr {
namespace {

thread_local std::shared_ptr<PprHostBudgetBroker> tls_host_budget_broker;
thread_local const std::vector<std::uint8_t> * tls_b1_cpu_kv_layer_mask = nullptr;

constexpr std::uint64_t kMiB = 1ULL << 20;
constexpr std::uint64_t kGiB = 1ULL << 30;
constexpr std::uint64_t kHsAlignGranularity = 16ULL * kMiB;

std::uint64_t sat_add(std::uint64_t a, std::uint64_t b) noexcept {
    return (a > std::numeric_limits<std::uint64_t>::max() - b)
        ? std::numeric_limits<std::uint64_t>::max()
        : (a + b);
}

std::uint64_t sat_sub(std::uint64_t a, std::uint64_t b) noexcept {
    return (a > b) ? (a - b) : 0ULL;
}

std::uint64_t align_down(std::uint64_t v, std::uint64_t g) noexcept {
    return (g == 0) ? v : (v / g) * g;
}

std::int32_t bytes_to_mib_i32(std::uint64_t bytes) noexcept {
    const std::uint64_t mib = bytes >> 20;
    return static_cast<std::int32_t>(
        std::min<std::uint64_t>(mib, static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())));
}

std::uint64_t compute_os_safety_reserve(std::uint64_t avail_bytes,
                                        bool desktop_active,
                                        std::uint64_t fixed_overhead_bytes) noexcept {
    if (avail_bytes == 0) {
        return 0;
    }
    const std::uint64_t min_reserve = std::min<std::uint64_t>(
        desktop_active ? (4ULL * kGiB) : (2ULL * kGiB),
        avail_bytes / 4ULL);
    const std::uint64_t frac_reserve = avail_bytes / 7ULL; // ~14.3% safety margin
    const std::uint64_t base_reserve = std::max(min_reserve, frac_reserve);
    return sat_add(base_reserve, fixed_overhead_bytes);
}

std::uint64_t expert_hs_full_needed(std::uint64_t overflow_bytes) noexcept {
    if (overflow_bytes == 0) {
        return 0;
    }
    // Match compute_auto_host_hs_budget_bytes(): +2% + 64 MiB alignment slack.
    return sat_add(sat_add(overflow_bytes, overflow_bytes / 50ULL), 64ULL * kMiB);
}

std::uint64_t compute_staging_subcap(std::uint64_t kv_cold_pool_bytes) noexcept {
    return std::min<std::uint64_t>(kv_cold_pool_bytes / 2ULL, 512ULL * kMiB);
}

} // namespace

void validate_kv_offload_mode_supported(KvOffloadMode mode) {
    switch (mode) {
        case KvOffloadMode::off:
        case KvOffloadMode::tier_a:
        case KvOffloadMode::b1_hybrid:
        case KvOffloadMode::b2_paged:
        case KvOffloadMode::auto_select:
            return;
    }
    throw Error(Failure::invalid_group, "unknown kv-offload-mode");
}

HostBudgetPlan plan_host_budgets(const HostBudgetPlanInput & in) {
    HostBudgetPlan plan;
    plan.uma_shared_vram_bytes = in.uma_shared_vram_bytes;
    plan.kv_active_req_bytes = in.kv_active_req_bytes;
    const std::uint64_t ple_total_req = sat_add(in.ple_table_working_set_bytes, in.ple_seq_history_bytes);
    plan.ple_host_reserved_bytes = ple_total_req;

    // Non-PPR passthrough when neither PPR nor KV override nor active KV/PLE offload is enabled.
    if (!in.ppr_active && !in.kv_ram_budget_override.has_value() &&
        in.kv_active_req_bytes == 0 && ple_total_req == 0) {
        plan.effective_cache_ram_mib = in.requested_cache_ram_mib;
        if (in.requested_cache_ram_mib > 0) {
            plan.kv_cold_pool_bytes = static_cast<std::uint64_t>(in.requested_cache_ram_mib) * kMiB;
            plan.kv_pool_total_bytes = plan.kv_cold_pool_bytes;
            plan.kv_staging_cap_bytes = compute_staging_subcap(plan.kv_cold_pool_bytes);
        }
        plan.reason = "ppr_inactive_passthrough";
        return plan;
    }

    if (in.kv_mode == KvOffloadMode::off && !in.kv_ram_budget_override.has_value() &&
        in.kv_active_req_bytes == 0 && ple_total_req == 0) {
        plan.effective_cache_ram_mib = in.requested_cache_ram_mib;
        if (in.requested_cache_ram_mib > 0) {
            plan.kv_cold_pool_bytes = static_cast<std::uint64_t>(in.requested_cache_ram_mib) * kMiB;
            plan.kv_pool_total_bytes = plan.kv_cold_pool_bytes;
            plan.kv_staging_cap_bytes = compute_staging_subcap(plan.kv_cold_pool_bytes);
        }
        plan.reason = "kv_offload_mode_off_passthrough";
        return plan;
    }

    // Host memory probe unavailable -> conservative fallback.
    if (!in.initial_avail_host_bytes.has_value() || *in.initial_avail_host_bytes == 0) {
        if (in.kv_active_req_bytes > 0 || ple_total_req > 0) {
            plan.feasible = false;
            plan.error = (ple_total_req > 0 && in.kv_active_req_bytes == 0)
                ? "host memory probe unavailable while PLE host working set admission is required"
                : "host memory probe unavailable while active KV offload is required";
            plan.reason = (ple_total_req > 0 && in.kv_active_req_bytes == 0)
                ? "no_meminfo_ple_fail_closed"
                : "no_meminfo_active_kv_fail_closed";
            return plan;
        }
        if (in.kv_ram_budget_override.has_value()) {
            plan.overridden_by_env = true;
            plan.kv_cold_pool_bytes = *in.kv_ram_budget_override;
            plan.kv_pool_total_bytes = plan.kv_cold_pool_bytes;
            plan.kv_staging_cap_bytes = compute_staging_subcap(plan.kv_cold_pool_bytes);
            plan.effective_cache_ram_mib = bytes_to_mib_i32(plan.kv_cold_pool_bytes);
            plan.reason = (plan.kv_cold_pool_bytes == 0) ? "ppr_kv_ram_env_disabled" : "ppr_kv_ram_env_no_meminfo";
        } else if (!in.has_prompt_cache || in.requested_cache_ram_mib == 0) {
            plan.effective_cache_ram_mib = 0;
            plan.reason = in.has_prompt_cache ? "cache_ram_disabled" : "no_prompt_cache_no_meminfo";
        } else if (in.requested_cache_ram_mib < 0) {
            plan.kv_cold_pool_bytes = 4ULL * kGiB;
            plan.kv_pool_total_bytes = plan.kv_cold_pool_bytes;
            plan.kv_staging_cap_bytes = compute_staging_subcap(plan.kv_cold_pool_bytes);
            plan.effective_cache_ram_mib = 4096;
            plan.clamped_by_ppr = true;
            plan.reason = "unlimited_clamped_no_meminfo";
        } else {
            plan.kv_cold_pool_bytes = static_cast<std::uint64_t>(in.requested_cache_ram_mib) * kMiB;
            plan.kv_pool_total_bytes = plan.kv_cold_pool_bytes;
            plan.kv_staging_cap_bytes = compute_staging_subcap(plan.kv_cold_pool_bytes);
            plan.effective_cache_ram_mib = in.requested_cache_ram_mib;
            plan.reason = "no_meminfo_passthrough";
        }
        return plan;
    }

    const std::uint64_t avail = *in.initial_avail_host_bytes;
    plan.initial_avail_host_bytes = avail;
    plan.os_safety_reserve_bytes = compute_os_safety_reserve(avail, in.desktop_active, in.fixed_overhead_bytes);
    plan.total_usable_bytes = sat_sub(avail, plan.os_safety_reserve_bytes);

    // On Type B UMA, GPU VRAM CS lives in the same physical host RAM; deduct it once here.
    const std::uint64_t remaining_usable = sat_sub(plan.total_usable_bytes, in.uma_shared_vram_bytes);

    // ---- Tier 0: Hard floors (active KV + co-admitted PLE host working set + expert HS floor) ----
    const std::uint64_t tier0_req = sat_add(in.kv_active_req_bytes, ple_total_req);
    if (tier0_req > remaining_usable) {
        plan.feasible = false;
        if (in.kv_active_req_bytes > remaining_usable) {
            plan.error = "insufficient usable host RAM for active KV offload requirement";
            plan.reason = "tier0_active_kv_insufficient_ram";
        } else {
            plan.error = "insufficient usable host RAM for co-admitted PLE table/history working set and active KV";
            plan.reason = "tier0_ple_and_active_kv_insufficient_ram";
        }
        return plan;
    }
    const std::uint64_t after_active_kv = sat_sub(remaining_usable, tier0_req);

    auto compute_exact_ple_preempted_hs = [&](std::uint64_t hs_with_ple) -> bool {
        if (ple_total_req == 0 || !in.expert_hs_enabled || in.settled_expert_hs_bytes.has_value()) {
            return false;
        }
        HostBudgetPlanInput in_no_ple = in;
        in_no_ple.ple_table_working_set_bytes = 0;
        in_no_ple.ple_seq_history_bytes = 0;
        const HostBudgetPlan base_no_ple = plan_host_budgets(in_no_ple);
        return base_no_ple.feasible && (hs_with_ple < base_no_ple.expert_hs_budget_bytes);
    };

    std::uint64_t expert_floor = 0;
    if (in.expert_hs_enabled && in.expert_hs_overflow_bytes > 0) {
        if (in.expert_hs_floor_bytes > 0) {
            expert_floor = std::min(in.expert_hs_floor_bytes, after_active_kv);
        } else {
            expert_floor = std::min<std::uint64_t>(
                in.expert_hs_overflow_bytes,
                std::min<std::uint64_t>(512ULL * kMiB, after_active_kv / 4ULL));
        }
    }

    const std::uint64_t hs_full = in.expert_hs_enabled ? expert_hs_full_needed(in.expert_hs_overflow_bytes) : 0ULL;

    // Helper: if Host HS has ALREADY been settled (post-init KV finalization), we know its exact
    // allocated bytes and simply cap cold KV by (after_active_kv - settled_hs).
    if (in.settled_expert_hs_bytes.has_value()) {
        const std::uint64_t settled_hs = *in.settled_expert_hs_bytes;
        if (ple_total_req > 0 && settled_hs > after_active_kv) {
            plan.feasible = false;
            plan.expert_hs_budget_bytes = settled_hs;
            plan.error = "insufficient usable host RAM for co-admitted PLE working set alongside settled Host HS";
            plan.reason = "tier0_ple_exceeds_settled_hs_ram";
            return plan;
        }
        plan.expert_hs_budget_bytes = settled_hs;
        const std::uint64_t rem_for_kv = sat_sub(after_active_kv, settled_hs);

        if (in.kv_ram_budget_override.has_value()) {
            plan.overridden_by_env = true;
            if (*in.kv_ram_budget_override == 0) {
                plan.kv_cold_pool_bytes = 0;
                plan.reason = "ppr_kv_ram_env_disabled";
            } else {
                plan.kv_cold_pool_bytes = std::min(*in.kv_ram_budget_override, rem_for_kv);
                plan.clamped_by_ppr = (plan.kv_cold_pool_bytes < *in.kv_ram_budget_override);
                plan.reason = plan.clamped_by_ppr ? "ppr_kv_ram_env_clamped_to_safe_ram" : "ppr_kv_ram_env";
            }
        } else if (!in.has_prompt_cache || in.requested_cache_ram_mib == 0) {
            plan.kv_cold_pool_bytes = 0;
            plan.reason = in.has_prompt_cache ? "cache_ram_disabled" : "no_prompt_cache";
        } else if (in.requested_cache_ram_mib < 0) {
            // Bounded unlimited: NEVER exceed remaining safe RAM after settled Host HS!
            const std::uint64_t cap = std::min<std::uint64_t>(
                rem_for_kv, std::max<std::uint64_t>(in.default_kv_cap_bytes, after_active_kv / 2ULL));
            plan.kv_cold_pool_bytes = cap;
            plan.clamped_by_ppr = true;
            plan.reason = "ppr_bounded_unlimited_cache_ram";
        } else if (in.cache_ram_explicit) {
            const std::uint64_t req = static_cast<std::uint64_t>(in.requested_cache_ram_mib) * kMiB;
            plan.kv_cold_pool_bytes = std::min(req, rem_for_kv);
            plan.clamped_by_ppr = (plan.kv_cold_pool_bytes < req);
            plan.reason = plan.clamped_by_ppr ? "explicit_cache_ram_clamped_to_safe_ram" : "explicit_cache_ram_fits";
        } else {
            const std::uint64_t default_cap = std::min<std::uint64_t>(
                in.default_kv_cap_bytes,
                static_cast<std::uint64_t>(in.requested_cache_ram_mib) * kMiB);
            if (settled_hs == 0) {
                // No Host HS allocated (Type A full-resident / Type B UMA): safe 35% cap up to default_cap.
                const std::uint64_t cap = std::min<std::uint64_t>(default_cap, (rem_for_kv * 35ULL) / 100ULL);
                plan.kv_cold_pool_bytes = cap;
                plan.clamped_by_ppr = (cap < default_cap);
                plan.reason = plan.clamped_by_ppr ? "ppr_auto_no_hs_clamped" : "ppr_auto_no_hs_within_default";
            } else {
                // Host HS already reserved its exact share from the same pre-init usable pool.
                plan.kv_cold_pool_bytes = std::min(default_cap, rem_for_kv);
                plan.clamped_by_ppr = (plan.kv_cold_pool_bytes < default_cap);
                plan.reason = plan.clamped_by_ppr ? "ppr_auto_settled_hs_clamped_kv" : "ppr_auto_settled_hs_full_kv";
            }
        }

        plan.kv_pool_total_bytes = sat_add(plan.kv_active_req_bytes, plan.kv_cold_pool_bytes);
        plan.kv_staging_cap_bytes = compute_staging_subcap(plan.kv_cold_pool_bytes);
        plan.effective_cache_ram_mib = bytes_to_mib_i32(plan.kv_cold_pool_bytes);
        return plan;
    }

    // ---- Pre-init joint split (determines Host HS ceiling AND planned KV cold pool simultaneously) ----

    // Tier 1a: Explicit KV disabled or entry point has no prompt cache (llama-cli / decision model).
    const bool kv_explicitly_off =
        (in.kv_ram_budget_override.has_value() && *in.kv_ram_budget_override == 0) ||
        (!in.kv_ram_budget_override.has_value() && in.requested_cache_ram_mib == 0);
    if (kv_explicitly_off || (!in.has_prompt_cache && !in.kv_ram_budget_override.has_value())) {
        plan.kv_cold_pool_bytes = 0;
        if (in.kv_ram_budget_override.has_value()) {
            plan.overridden_by_env = true;
        }
        if (in.expert_hs_enabled) {
            if (in.expert_hs_explicit_bytes.has_value()) {
                plan.expert_hs_budget_bytes = std::min(*in.expert_hs_explicit_bytes, after_active_kv);
            } else {
                plan.expert_hs_budget_bytes = align_down(std::min(after_active_kv, hs_full), kHsAlignGranularity);
            }
            plan.ple_preempted_hs = compute_exact_ple_preempted_hs(plan.expert_hs_budget_bytes);
        }
        plan.kv_pool_total_bytes = plan.kv_active_req_bytes;
        plan.kv_staging_cap_bytes = 0;
        plan.effective_cache_ram_mib = 0;
        plan.reason = kv_explicitly_off
            ? (in.kv_ram_budget_override.has_value() ? "ppr_kv_ram_env_disabled" : "cache_ram_disabled")
            : "no_prompt_cache_all_to_expert_hs";
        return plan;
    }

    // Tier 1b: Explicit positive KV budget (PPR_KV_RAM_BUDGET or explicit --cache-ram N > 0).
    if (in.kv_ram_budget_override.has_value() || (in.cache_ram_explicit && in.requested_cache_ram_mib > 0)) {
        const bool from_env = in.kv_ram_budget_override.has_value();
        plan.overridden_by_env = from_env;
        const std::uint64_t want_kv = from_env
            ? *in.kv_ram_budget_override
            : (static_cast<std::uint64_t>(in.requested_cache_ram_mib) * kMiB);

        const std::uint64_t reserve_for_hs = in.expert_hs_explicit_bytes.has_value()
            ? std::min(*in.expert_hs_explicit_bytes, after_active_kv)
            : expert_floor;
        const std::uint64_t max_cold_kv = sat_sub(after_active_kv, reserve_for_hs);
        plan.kv_cold_pool_bytes = std::min(want_kv, max_cold_kv);
        plan.clamped_by_ppr = (plan.kv_cold_pool_bytes < want_kv);

        if (in.expert_hs_enabled) {
            const std::uint64_t rem_for_hs = sat_sub(after_active_kv, plan.kv_cold_pool_bytes);
            if (in.expert_hs_explicit_bytes.has_value()) {
                plan.expert_hs_budget_bytes = std::min(*in.expert_hs_explicit_bytes, rem_for_hs);
            } else {
                plan.expert_hs_budget_bytes = align_down(std::min(rem_for_hs, hs_full), kHsAlignGranularity);
            }
            plan.ple_preempted_hs = compute_exact_ple_preempted_hs(plan.expert_hs_budget_bytes);
        }
        plan.kv_pool_total_bytes = sat_add(plan.kv_active_req_bytes, plan.kv_cold_pool_bytes);
        plan.kv_staging_cap_bytes = compute_staging_subcap(plan.kv_cold_pool_bytes);
        plan.effective_cache_ram_mib = bytes_to_mib_i32(plan.kv_cold_pool_bytes);
        if (from_env) {
            plan.reason = plan.clamped_by_ppr ? "ppr_kv_ram_env_clamped_to_safe_ram" : "ppr_kv_ram_env";
        } else {
            plan.reason = plan.clamped_by_ppr ? "explicit_cache_ram_clamped_to_safe_ram" : "explicit_cache_ram_fits";
        }
        return plan;
    }

    // Tier 1c: Explicit unlimited --cache-ram -1 -> NEVER unbounded; protect Host HS first, bound remainder.
    if (in.requested_cache_ram_mib < 0) {
        if (in.expert_hs_enabled) {
            if (in.expert_hs_explicit_bytes.has_value()) {
                plan.expert_hs_budget_bytes = std::min(*in.expert_hs_explicit_bytes, after_active_kv);
            } else if (hs_full <= after_active_kv) {
                plan.expert_hs_budget_bytes = align_down(hs_full, kHsAlignGranularity);
            } else {
                // Constrained RAM: keep ~80% for Host HS and up to ~20% for KV cold pool.
                plan.expert_hs_budget_bytes = align_down((after_active_kv * 80ULL) / 100ULL, kHsAlignGranularity);
            }
            plan.ple_preempted_hs = compute_exact_ple_preempted_hs(plan.expert_hs_budget_bytes);
        }
        const std::uint64_t rem_for_kv = sat_sub(after_active_kv, plan.expert_hs_budget_bytes);
        plan.kv_cold_pool_bytes = std::min<std::uint64_t>(
            rem_for_kv, std::max<std::uint64_t>(in.default_kv_cap_bytes, after_active_kv / 2ULL));
        plan.clamped_by_ppr = true;
        plan.kv_pool_total_bytes = sat_add(plan.kv_active_req_bytes, plan.kv_cold_pool_bytes);
        plan.kv_staging_cap_bytes = compute_staging_subcap(plan.kv_cold_pool_bytes);
        plan.effective_cache_ram_mib = bytes_to_mib_i32(plan.kv_cold_pool_bytes);
        plan.reason = "ppr_bounded_unlimited_cache_ram";
        return plan;
    }

    // ---- Tier 2: Universal model-size-aware + RAM-size-aware auto default waterfall ----
    const std::uint64_t default_cap = std::min<std::uint64_t>(
        in.default_kv_cap_bytes,
        static_cast<std::uint64_t>(in.requested_cache_ram_mib) * kMiB);

    if (in.expert_hs_enabled && in.expert_hs_explicit_bytes.has_value()) {
        plan.expert_hs_budget_bytes = std::min(*in.expert_hs_explicit_bytes, after_active_kv);
        plan.ple_preempted_hs = compute_exact_ple_preempted_hs(plan.expert_hs_budget_bytes);
        const std::uint64_t rem_for_kv = sat_sub(after_active_kv, plan.expert_hs_budget_bytes);
        plan.kv_cold_pool_bytes = std::min(default_cap, rem_for_kv);
        plan.clamped_by_ppr = (plan.kv_cold_pool_bytes < default_cap);
        plan.reason = plan.ple_preempted_hs
            ? "ppr_auto_ple_preempted_explicit_hs"
            : (plan.clamped_by_ppr ? "ppr_auto_explicit_hs_clamped_kv" : "ppr_auto_explicit_hs_full_kv");
    } else if (!in.expert_hs_enabled || hs_full == 0) {
        // Type A full-resident or Type B UMA (no Host HS): safe 35% share capped by default_cap.
        plan.expert_hs_budget_bytes = 0;
        const std::uint64_t cap = std::min<std::uint64_t>(default_cap, (after_active_kv * 35ULL) / 100ULL);
        plan.kv_cold_pool_bytes = cap;
        plan.clamped_by_ppr = (cap < default_cap);
        plan.reason = plan.clamped_by_ppr ? "ppr_auto_no_hs_clamped" : "ppr_auto_no_hs_within_default";
    } else {
        // Type C discrete GPU / CPU on-demand with overflow experts:
        // Guarantee cold KV minimum floor, then check if full overflow experts fit in Host RAM.
        const std::uint64_t kv_min = std::min<std::uint64_t>(512ULL * kMiB, after_active_kv / 10ULL);
        const std::uint64_t hs_full_aligned = align_down(hs_full, kHsAlignGranularity);
        if (sat_add(hs_full_aligned, kv_min) <= after_active_kv) {
            // Branch A: Host RAM fits 100% of overflow experts -> fill Host HS first (0 NVMe reads!),
            // then give surplus up to default_cap to KV cold pool.
            plan.expert_hs_budget_bytes = hs_full_aligned;
            const std::uint64_t surplus = sat_sub(after_active_kv, plan.expert_hs_budget_bytes);
            plan.kv_cold_pool_bytes = std::min(default_cap, surplus);
            plan.clamped_by_ppr = (plan.kv_cold_pool_bytes < default_cap);
            plan.reason = "ppr_auto_full_hs_surplus_kv";
        } else {
            // Branch B: Constrained host RAM -> keep KV bounded at ~15%
            // (clamped to [kv_min, default_cap]) and preserve ~85% for Host HS hot experts.
            const std::uint64_t share_15 = (after_active_kv * 15ULL) / 100ULL;
            const std::uint64_t bounded_kv = std::min(default_cap, std::max(kv_min, share_15));
            plan.kv_cold_pool_bytes = std::min(bounded_kv, after_active_kv);
            plan.expert_hs_budget_bytes = align_down(
                sat_sub(after_active_kv, plan.kv_cold_pool_bytes), kHsAlignGranularity);
            plan.ple_preempted_hs = compute_exact_ple_preempted_hs(plan.expert_hs_budget_bytes);
            plan.clamped_by_ppr = (plan.kv_cold_pool_bytes < default_cap);
            plan.reason = plan.ple_preempted_hs ? "ppr_auto_ple_preempted_hs_split" : "ppr_auto_constrained_split";
        }
    }

    plan.kv_pool_total_bytes = sat_add(plan.kv_active_req_bytes, plan.kv_cold_pool_bytes);
    plan.kv_staging_cap_bytes = compute_staging_subcap(plan.kv_cold_pool_bytes);
    plan.effective_cache_ram_mib = bytes_to_mib_i32(plan.kv_cold_pool_bytes);
    return plan;
}

// ============================================================================
// PprHostBudgetBroker implementation
// ============================================================================

PprHostBudgetBroker::PprHostBudgetBroker(HostBudgetBrokerConfig cfg)
    : cfg_(std::move(cfg)) {
    validate_kv_offload_mode_supported(cfg_.kv_mode);
    if (cfg_.initial_avail_host_bytes.has_value()) {
        sampled_avail_bytes_ = cfg_.initial_avail_host_bytes;
    } else {
        sampled_avail_bytes_ = inspect_host_memory().effective();
    }
}

HostBudgetPlan PprHostBudgetBroker::reserve_active_kv(std::uint64_t active_kv_bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    HostBudgetPlanInput in;
    in.initial_avail_host_bytes = sampled_avail_bytes_;
    in.desktop_active = cfg_.desktop_active;
    in.fixed_overhead_bytes = fixed_overhead_bytes_;
    in.uma_shared_vram_bytes = settled_uma_shared_bytes_;
    in.ppr_active = cfg_.ppr_active || (active_kv_bytes > 0);
    in.has_prompt_cache = cfg_.has_prompt_cache;
    in.kv_mode = cfg_.kv_mode;
    in.requested_cache_ram_mib = cfg_.requested_cache_ram_mib;
    in.cache_ram_explicit = cfg_.cache_ram_explicit;
    in.kv_ram_budget_override = cfg_.kv_ram_budget_override;
    in.default_kv_cap_bytes = cfg_.default_kv_cap_bytes;
    in.kv_active_req_bytes = sat_add(cfg_.kv_active_req_bytes, active_kv_bytes);
    in.ple_table_working_set_bytes = ple_table_bytes_;
    in.ple_seq_history_bytes = ple_seq_history_bytes_;
    in.expert_hs_enabled = expert_hs_enabled_;
    in.expert_hs_overflow_bytes = expert_hs_overflow_bytes_;
    in.expert_hs_floor_bytes = expert_hs_floor_bytes_;
    in.expert_hs_explicit_bytes = explicit_hs_bytes_;
    if (expert_hs_settled_) {
        in.settled_expert_hs_bytes = settled_expert_hs_bytes_;
    }

    const HostBudgetPlan plan = plan_host_budgets(in);
    if (plan.feasible) {
        cfg_.kv_active_req_bytes = in.kv_active_req_bytes;
    }
    return plan;
}

void PprHostBudgetBroker::release_active_kv(std::uint64_t active_kv_bytes) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    cfg_.kv_active_req_bytes = sat_sub(cfg_.kv_active_req_bytes, active_kv_bytes);
}

HostBudgetPlan PprHostBudgetBroker::reserve_ple_working_set(std::uint64_t table_bytes,
                                                            std::uint64_t seq_history_bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    HostBudgetPlanInput in;
    in.initial_avail_host_bytes = sampled_avail_bytes_;
    in.desktop_active = cfg_.desktop_active;
    in.fixed_overhead_bytes = fixed_overhead_bytes_;
    in.uma_shared_vram_bytes = settled_uma_shared_bytes_;
    in.ppr_active = cfg_.ppr_active || (table_bytes > 0) || (seq_history_bytes > 0);
    in.has_prompt_cache = cfg_.has_prompt_cache;
    in.kv_mode = cfg_.kv_mode;
    in.requested_cache_ram_mib = cfg_.requested_cache_ram_mib;
    in.cache_ram_explicit = cfg_.cache_ram_explicit;
    in.kv_ram_budget_override = cfg_.kv_ram_budget_override;
    in.default_kv_cap_bytes = cfg_.default_kv_cap_bytes;
    in.kv_active_req_bytes = cfg_.kv_active_req_bytes;
    in.ple_table_working_set_bytes = sat_add(ple_table_bytes_, table_bytes);
    in.ple_seq_history_bytes = sat_add(ple_seq_history_bytes_, seq_history_bytes);
    in.expert_hs_enabled = expert_hs_enabled_;
    in.expert_hs_overflow_bytes = expert_hs_overflow_bytes_;
    in.expert_hs_floor_bytes = expert_hs_floor_bytes_;
    in.expert_hs_explicit_bytes = explicit_hs_bytes_;
    if (expert_hs_settled_) {
        in.settled_expert_hs_bytes = settled_expert_hs_bytes_;
    }

    const HostBudgetPlan plan = plan_host_budgets(in);
    if (plan.feasible) {
        ple_table_bytes_ = in.ple_table_working_set_bytes;
        ple_seq_history_bytes_ = in.ple_seq_history_bytes;
    }
    return plan;
}

void PprHostBudgetBroker::release_ple_working_set(std::uint64_t table_bytes,
                                                  std::uint64_t seq_history_bytes) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    ple_table_bytes_ = sat_sub(ple_table_bytes_, table_bytes);
    ple_seq_history_bytes_ = sat_sub(ple_seq_history_bytes_, seq_history_bytes);
}

std::uint64_t PprHostBudgetBroker::reserved_ple_bytes() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return sat_add(ple_table_bytes_, ple_seq_history_bytes_);
}

std::uint64_t PprHostBudgetBroker::reserved_ple_table_bytes() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return ple_table_bytes_;
}

std::uint64_t PprHostBudgetBroker::reserved_ple_history_bytes() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return ple_seq_history_bytes_;
}

std::uint64_t PprHostBudgetBroker::reserve_expert_hs(const ExpertHsLeaseRequest & req) {
    std::lock_guard<std::mutex> lock(mu_);
    cfg_.desktop_active = cfg_.desktop_active || req.desktop_active;
    fixed_overhead_bytes_ = sat_add(fixed_overhead_bytes_, req.fixed_overhead_bytes);
    expert_hs_enabled_ = req.allow_hs;
    expert_hs_overflow_bytes_ = req.paged_expert_bytes;
    expert_hs_floor_bytes_ = req.expert_hs_floor_bytes;
    explicit_hs_bytes_ = req.explicit_hs_bytes;

    if (!req.allow_hs || req.paged_expert_bytes == 0) {
        reserved_expert_hs_bytes_ = 0;
        return 0;
    }

    HostBudgetPlanInput in;
    in.initial_avail_host_bytes = sampled_avail_bytes_;
    in.desktop_active = cfg_.desktop_active;
    in.fixed_overhead_bytes = fixed_overhead_bytes_;
    in.uma_shared_vram_bytes = settled_uma_shared_bytes_;
    in.ppr_active = true;
    in.has_prompt_cache = cfg_.has_prompt_cache;
    in.kv_mode = cfg_.kv_mode;
    in.requested_cache_ram_mib = cfg_.requested_cache_ram_mib;
    in.cache_ram_explicit = cfg_.cache_ram_explicit;
    in.kv_ram_budget_override = cfg_.kv_ram_budget_override;
    in.default_kv_cap_bytes = cfg_.default_kv_cap_bytes;
    in.kv_active_req_bytes = cfg_.kv_active_req_bytes;
    in.ple_table_working_set_bytes = ple_table_bytes_;
    in.ple_seq_history_bytes = ple_seq_history_bytes_;
    in.expert_hs_enabled = true;
    in.expert_hs_overflow_bytes = req.paged_expert_bytes;
    in.expert_hs_floor_bytes = req.expert_hs_floor_bytes;
    in.expert_hs_explicit_bytes = req.explicit_hs_bytes;

    const HostBudgetPlan plan = plan_host_budgets(in);
    std::uint64_t granted = plan.expert_hs_budget_bytes;

    // Preserve Type A small-buffer contract ONLY when Host HS is unusable (< 25% of overflow).
    // When VRAM >= 80% AND Host RAM can comfortably hold the remaining <= 20% overflow
    // (env_host_hs_usable == true), do NOT artificially chop granted down to 512 MiB —
    // plan_host_budgets() already bounds granted <= paged_expert_bytes within safe RAM headroom,
    // preventing the 80% residency NVMe cliff (+26 ms/tok on 30B @ 20 GiB dGPU).
    if (!req.explicit_hs_bytes.has_value() &&
        req.env_class == EnvClass::type_a &&
        !req.env_host_hs_usable &&
        granted > 0) {
        constexpr std::uint64_t kTypeAUnusableCap = 256ULL * kMiB;
        granted = align_down(std::min(granted, kTypeAUnusableCap), kHsAlignGranularity);
        if (req.min_top_k_bytes > 0 && granted < req.min_top_k_bytes) {
            granted = 0;
        }
    }

    reserved_expert_hs_bytes_ = granted;
    return granted;
}

void PprHostBudgetBroker::settle_expert_hs(std::uint64_t actual_hs_bytes,
                                           std::uint64_t uma_shared_vram_bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    settled_expert_hs_bytes_ = sat_add(settled_expert_hs_bytes_, actual_hs_bytes);
    settled_uma_shared_bytes_ = sat_add(settled_uma_shared_bytes_, uma_shared_vram_bytes);
    expert_hs_settled_ = true;
}

HostBudgetPlan PprHostBudgetBroker::finalize_kv_pool() {
    std::lock_guard<std::mutex> lock(mu_);
    HostBudgetPlanInput in;
    in.initial_avail_host_bytes = sampled_avail_bytes_;
    in.desktop_active = cfg_.desktop_active;
    in.fixed_overhead_bytes = fixed_overhead_bytes_;
    in.uma_shared_vram_bytes = settled_uma_shared_bytes_;
    in.ppr_active = cfg_.ppr_active || (settled_expert_hs_bytes_ > 0);
    in.has_prompt_cache = cfg_.has_prompt_cache;
    in.kv_mode = cfg_.kv_mode;
    in.requested_cache_ram_mib = cfg_.requested_cache_ram_mib;
    in.cache_ram_explicit = cfg_.cache_ram_explicit;
    in.kv_ram_budget_override = cfg_.kv_ram_budget_override;
    in.default_kv_cap_bytes = cfg_.default_kv_cap_bytes;
    in.kv_active_req_bytes = cfg_.kv_active_req_bytes;
    in.ple_table_working_set_bytes = ple_table_bytes_;
    in.ple_seq_history_bytes = ple_seq_history_bytes_;
    in.expert_hs_enabled = expert_hs_enabled_;
    in.expert_hs_overflow_bytes = expert_hs_overflow_bytes_;
    in.expert_hs_floor_bytes = expert_hs_floor_bytes_;
    in.expert_hs_explicit_bytes = explicit_hs_bytes_;
    if (expert_hs_settled_) {
        in.settled_expert_hs_bytes = settled_expert_hs_bytes_;
    }

    const HostBudgetPlan plan = plan_host_budgets(in);
    kv_cold_pool_bytes_ = plan.kv_cold_pool_bytes;
    borrowed_kv_to_hs_bytes_ = 0;
    return plan;
}

std::uint64_t PprHostBudgetBroker::borrow_unused_kv_to_hs(std::uint64_t requested_bytes) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    const std::uint64_t avail = sat_sub(kv_cold_pool_bytes_, borrowed_kv_to_hs_bytes_);
    const std::uint64_t grant = std::min(requested_bytes, avail);
    borrowed_kv_to_hs_bytes_ = sat_add(borrowed_kv_to_hs_bytes_, grant);
    return grant;
}

void PprHostBudgetBroker::release_borrowed_hs_bytes(std::uint64_t bytes) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    borrowed_kv_to_hs_bytes_ = sat_sub(borrowed_kv_to_hs_bytes_, bytes);
}

std::uint64_t PprHostBudgetBroker::borrowed_kv_to_hs_bytes() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return borrowed_kv_to_hs_bytes_;
}

void PprHostBudgetBroker::reset() noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    cfg_.kv_active_req_bytes = 0;
    expert_hs_enabled_ = false;
    expert_hs_settled_ = false;
    fixed_overhead_bytes_ = 0;
    expert_hs_overflow_bytes_ = 0;
    expert_hs_floor_bytes_ = 0;
    explicit_hs_bytes_.reset();
    reserved_expert_hs_bytes_ = 0;
    settled_expert_hs_bytes_ = 0;
    settled_uma_shared_bytes_ = 0;
    kv_cold_pool_bytes_ = 0;
    borrowed_kv_to_hs_bytes_ = 0;
    ple_table_bytes_ = 0;
    ple_seq_history_bytes_ = 0;
}

std::optional<std::uint64_t> PprHostBudgetBroker::initial_avail_host_bytes() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return sampled_avail_bytes_;
}

std::uint64_t PprHostBudgetBroker::reserved_active_kv_bytes() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return cfg_.kv_active_req_bytes;
}

std::uint64_t PprHostBudgetBroker::settled_expert_hs_bytes() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return settled_expert_hs_bytes_;
}

std::uint64_t PprHostBudgetBroker::settled_uma_shared_bytes() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return settled_uma_shared_bytes_;
}

ScopedHostBudgetBroker::ScopedHostBudgetBroker(std::shared_ptr<PprHostBudgetBroker> broker) noexcept
    : previous_(std::move(tls_host_budget_broker)) {
    tls_host_budget_broker = std::move(broker);
}

ScopedHostBudgetBroker::~ScopedHostBudgetBroker() noexcept {
    tls_host_budget_broker = std::move(previous_);
}

std::shared_ptr<PprHostBudgetBroker> active_host_budget_broker() noexcept {
    return tls_host_budget_broker;
}

void set_active_host_budget_broker_tls(std::shared_ptr<PprHostBudgetBroker> broker) noexcept {
    tls_host_budget_broker = std::move(broker);
}

ScopedB1KvLayerMask::ScopedB1KvLayerMask(const std::vector<std::uint8_t> * mask) noexcept
    : previous_(tls_b1_cpu_kv_layer_mask) {
    tls_b1_cpu_kv_layer_mask = mask;
}

ScopedB1KvLayerMask::~ScopedB1KvLayerMask() noexcept {
    tls_b1_cpu_kv_layer_mask = previous_;
}

bool is_active_b1_cpu_kv_layer(int layer_idx) noexcept {
    if (!tls_b1_cpu_kv_layer_mask || layer_idx < 0) {
        return false;
    }
    const std::size_t idx = static_cast<std::size_t>(layer_idx);
    return idx < tls_b1_cpu_kv_layer_mask->size() && (*tls_b1_cpu_kv_layer_mask)[idx] != 0;
}

// ============================================================================
// VramPlacementPlanner implementation
// ============================================================================

VramPreKvPlan VramPlacementPlanner::plan_pre_kv(const VramDeviceSamplePoint1 & sp1) {
    VramPreKvPlan plan;
    const std::uint64_t reserves = sat_add(
        sat_add(sp1.safety_headroom_bytes, sp1.driver_misc_reserve_bytes),
        sat_add(sp1.estimated_compute_workspace_bytes, sp1.min_expert_cs_floor_bytes));

    const std::uint64_t avail_for_kv_and_ssm = sat_sub(sp1.live_free_pre_kv_bytes, reserves);
    plan.usable_for_kv_bytes = avail_for_kv_and_ssm;

    // Recurrent / SSM states are always pinned in VRAM during active inference.
    if (sp1.recurrent_ssm_est_bytes > avail_for_kv_and_ssm) {
        plan.feasible = false;
        plan.shortfall_bytes = sp1.recurrent_ssm_est_bytes - avail_for_kv_and_ssm;
        plan.reason = "insufficient_vram_for_recurrent_ssm_and_reserves";
        return plan;
    }

    const std::size_t n_layers = sp1.per_layer_kv_est_bytes.size();
    plan.layers.resize(n_layers);
    std::uint64_t total_kv_est = 0;
    for (std::size_t i = 0; i < n_layers; ++i) {
        total_kv_est = sat_add(total_kv_est, sp1.per_layer_kv_est_bytes[i]);
        plan.layers[i] = LayerKvPlacement{
            static_cast<int>(i),
            sp1.device_index,
            sp1.device_index,
            false,
            sp1.per_layer_kv_est_bytes[i],
        };
    }

    const std::uint64_t kv_room = sat_sub(avail_for_kv_and_ssm, sp1.recurrent_ssm_est_bytes);

    // Explicit forced_b1_cpu_layers override (for deterministic testing / manual layer pinning).
    std::uint64_t vram_kv = total_kv_est;
    std::uint64_t cpu_kv = 0;
    std::size_t forced_offloaded = 0;
    if (sp1.b1_enabled && sp1.forced_b1_cpu_layers.has_value() && *sp1.forced_b1_cpu_layers > 0) {
        for (std::size_t idx = n_layers; idx-- > 0 && forced_offloaded < *sp1.forced_b1_cpu_layers;) {
            const std::uint64_t layer_b = sp1.per_layer_kv_est_bytes[idx];
            if (layer_b == 0) {
                continue;
            }
            plan.layers[idx].kv_storage_dev = -1;
            plan.layers[idx].attn_exec_dev = -1;
            plan.layers[idx].offloaded_to_cpu = true;
            vram_kv = sat_sub(vram_kv, layer_b);
            cpu_kv = sat_add(cpu_kv, layer_b);
            ++forced_offloaded;
        }
    }

    if (vram_kv <= kv_room) {
        plan.feasible = true;
        plan.total_vram_kv_est_bytes = sat_add(vram_kv, sp1.recurrent_ssm_est_bytes);
        plan.total_cpu_kv_est_bytes = cpu_kv;
        plan.reason = (cpu_kv > 0) ? "b1_hybrid_explicit_cpu_layers" : "all_vram_kv_fits";
        return plan;
    }

    const bool auto_offload_disallowed =
        !sp1.b1_enabled ||
        sp1.env_class == EnvClass::type_b ||
        (sp1.forced_b1_cpu_layers.has_value() && *sp1.forced_b1_cpu_layers == 0);
    if (auto_offload_disallowed) {
        // Without B1 (or on UMA where CPU/GPU share RAM, or explicit 0 layers), report exact shortfall fail-closed.
        plan.feasible = false;
        plan.total_vram_kv_est_bytes = sat_add(vram_kv, sp1.recurrent_ssm_est_bytes);
        plan.total_cpu_kv_est_bytes = cpu_kv;
        plan.shortfall_bytes = vram_kv - kv_room;
        if (!sp1.b1_enabled) {
            plan.reason = "vram_kv_shortfall_b1_disabled";
        } else if (sp1.env_class == EnvClass::type_b) {
            plan.reason = "uma_no_b1_kv_shortfall";
        } else {
            plan.reason = "b1_forced_zero_layers_kv_shortfall";
        }
        return plan;
    }

    // B1 enabled on discrete GPU: greedily offload back layers to Host CPU with bidirectional
    // (kv_storage_dev = -1, attn_exec_dev = -1) binding until remaining VRAM KV fits kv_room.
    for (std::size_t idx = n_layers; idx-- > 0 && vram_kv > kv_room;) {
        const std::uint64_t layer_b = sp1.per_layer_kv_est_bytes[idx];
        if (layer_b == 0 || plan.layers[idx].offloaded_to_cpu) {
            continue;
        }
        plan.layers[idx].kv_storage_dev = -1;
        plan.layers[idx].attn_exec_dev = -1;
        plan.layers[idx].offloaded_to_cpu = true;
        vram_kv = sat_sub(vram_kv, layer_b);
        cpu_kv = sat_add(cpu_kv, layer_b);
    }

    plan.total_vram_kv_est_bytes = sat_add(vram_kv, sp1.recurrent_ssm_est_bytes);
    plan.total_cpu_kv_est_bytes = cpu_kv;
    if (vram_kv <= kv_room) {
        plan.feasible = true;
        plan.reason = "b1_hybrid_per_layer_cpu_offload";
    } else {
        plan.feasible = false;
        plan.shortfall_bytes = vram_kv - kv_room;
        plan.reason = "b1_hybrid_still_exceeds_vram";
    }
    return plan;
}

MultiGpuPreKvPlan VramPlacementPlanner::plan_pre_kv_multi_gpu(
        const std::vector<VramDeviceSamplePoint1> & devices,
        std::uint64_t host_avail_bytes,
        bool is_row_split) {
    MultiGpuPreKvPlan out;
    if (devices.size() > 1 && is_row_split) {
        out.feasible = false;
        out.reason = "multi_gpu_b1_row_split_unsupported";
        out.error = "B1 multi-GPU KV offload requires layer-split (-sm layer); row/tensor split is not supported";
        return out;
    }

    std::size_t max_layers = 0;
    for (const auto & sp1 : devices) {
        max_layers = std::max(max_layers, sp1.per_layer_kv_est_bytes.size());
    }
    out.cpu_kv_layer_mask.assign(max_layers, 0u);
    out.per_gpu.reserve(devices.size());

    for (const auto & sp1 : devices) {
        VramPreKvPlan p = plan_pre_kv(sp1);
        out.total_vram_kv_est_bytes = sat_add(out.total_vram_kv_est_bytes, p.total_vram_kv_est_bytes);
        out.total_cpu_kv_est_bytes  = sat_add(out.total_cpu_kv_est_bytes, p.total_cpu_kv_est_bytes);
        if (!p.feasible) {
            out.feasible = false;
            out.shortfall_bytes = sat_add(out.shortfall_bytes, p.shortfall_bytes);
            if (out.reason.empty()) {
                out.reason = "multi_gpu_b1_device_infeasible_" + p.reason;
                out.error = "GPU " + std::to_string(sp1.device_index) + " B1 pre-KV planner failed: " + p.reason;
            }
        } else {
            for (const auto & lp : p.layers) {
                if (lp.offloaded_to_cpu && lp.layer_idx >= 0 &&
                    static_cast<std::size_t>(lp.layer_idx) < out.cpu_kv_layer_mask.size()) {
                    out.cpu_kv_layer_mask[static_cast<std::size_t>(lp.layer_idx)] = 1u;
                }
            }
        }
        out.per_gpu.push_back(std::move(p));
    }

    if (!out.feasible) {
        return out;
    }

    // Iron Rule #2: Global Host RAM check across ALL GPUs' offloaded CPU KV layers combined.
    if (host_avail_bytes > 0 && out.total_cpu_kv_est_bytes > host_avail_bytes) {
        out.feasible = false;
        out.shortfall_bytes = out.total_cpu_kv_est_bytes - host_avail_bytes;
        out.reason = "multi_gpu_b1_global_host_ram_insufficient";
        out.error = "Combined multi-GPU B1 CPU KV exceeds safe usable Host RAM";
        return out;
    }

    out.reason = (out.total_cpu_kv_est_bytes > 0)
        ? "multi_gpu_b1_layer_split_offload"
        : "multi_gpu_b1_all_vram_fits";
    return out;
}

VramSettledBudget VramPlacementPlanner::settle_post_kv(const VramDeviceSamplePoint2 & sp2) noexcept {
    VramSettledBudget out;
    std::uint64_t reserves = sat_add(
        sat_add(sp2.measured_compute_workspace_bytes, sp2.driver_misc_reserve_bytes),
        sp2.safety_headroom_bytes);

    // Guarantee single deduction of KV/SSM and model non-expert bytes:
    // if live_free_post_kv_bytes was sampled AFTER model.create_memory() already allocated KV,
    // do NOT subtract actual_kv_and_ssm_bytes a second time.
    if (!sp2.kv_already_allocated_in_live_free) {
        reserves = sat_add(reserves, sp2.actual_kv_and_ssm_bytes);
        out.kv_deducted_once_bytes = sp2.actual_kv_and_ssm_bytes;
    } else {
        out.kv_deducted_once_bytes = sp2.actual_kv_and_ssm_bytes;
    }
    if (!sp2.model_already_allocated_in_live_free) {
        reserves = sat_add(reserves, sp2.model_non_expert_bytes);
    }

    out.total_reserves_bytes = reserves;
    out.net_expert_vram_bytes = sat_sub(sp2.live_free_post_kv_bytes, reserves);
    out.reason = sp2.kv_already_allocated_in_live_free
        ? "post_kv_live_free_single_deduction"
        : "pre_kv_total_single_deduction";
    return out;
}

const char * kv_auto_route_name(KvAutoRoute route) noexcept {
    switch (route) {
        case KvAutoRoute::exact_elastic: return "exact_elastic";
        case KvAutoRoute::paged_tiered:  return "paged_tiered";
        case KvAutoRoute::b1_hybrid:     return "b1_hybrid";
        case KvAutoRoute::fail_closed:   return "fail_closed";
        case KvAutoRoute::streaming_kv:  return "streaming_kv";
    }
    return "exact_elastic";
}

const char * kv_auto_tier_name(KvAutoTier tier) noexcept {
    switch (tier) {
        case KvAutoTier::l0_tier_a:    return "L0_tier_a";
        case KvAutoTier::l1_b2_sparse: return "L1_b2_sparse";
        case KvAutoTier::l2_m3_1_q4:   return "L2_m3_1_q4";
        case KvAutoTier::l3_m3_2_q3:   return "L3_m3_2_q3";
        case KvAutoTier::l4_m3_2_q2:   return "L4_m3_2_q2";
        case KvAutoTier::b1_hybrid:    return "B1_hybrid";
        case KvAutoTier::fail_closed:  return "fail_closed";
        case KvAutoTier::l2_m3_1_q3k:  return "L2_m3_1_q3k";
    }
    return "L0_tier_a";
}

// kv_b3_warm_dtype_name() and parse_kv_b3_warm_dtype() live in runtime_config.cpp.

KvB3WarmDtype resolve_kv_b3_warm_dtype(KvB3WarmDtype requested,
                                       bool quant_ext_supported,
                                       bool q8_0_eligible) noexcept {
    switch (requested) {
        case KvB3WarmDtype::auto_select:
            return quant_ext_supported ? KvB3WarmDtype::quant_ext : KvB3WarmDtype::f16;
        case KvB3WarmDtype::f16:
            return KvB3WarmDtype::f16;
        case KvB3WarmDtype::q8_0:
            return q8_0_eligible ? KvB3WarmDtype::q8_0 : KvB3WarmDtype::f16;
        case KvB3WarmDtype::quant_ext:
            if (quant_ext_supported) {
                return KvB3WarmDtype::quant_ext;
            }
            return q8_0_eligible ? KvB3WarmDtype::q8_0 : KvB3WarmDtype::f16;
    }
    return KvB3WarmDtype::f16;
}

EffectiveWarmPagesResult resolve_effective_warm_pages(
    std::uint32_t requested_pages,
    bool          requested_lag1,
    bool          sparse_enabled,
    std::uint32_t total_pages,
    std::uint32_t topk_pages,
    std::uint32_t sink_pages) noexcept {
    EffectiveWarmPagesResult out{};
    const std::uint64_t min_w_u64 =
        static_cast<std::uint64_t>(topk_pages) + static_cast<std::uint64_t>(sink_pages) + 4ULL;
    out.min_lag1_pages = (min_w_u64 > 1024ULL) ? 1024u : static_cast<std::uint32_t>(min_w_u64);
    if (requested_pages == 0u || total_pages == 0u) {
        out.effective_pages = 0u;
        out.lag1_enabled = false;
        return out;
    }
    if (requested_lag1 && sparse_enabled) {
        const std::uint32_t clamped = std::min<std::uint32_t>(
            total_pages, std::max<std::uint32_t>(requested_pages, out.min_lag1_pages));
        if (clamped >= out.min_lag1_pages) {
            out.effective_pages = clamped;
            out.lag1_enabled = true;
        } else {
            out.effective_pages = 0u;
            out.lag1_enabled = false;
        }
        return out;
    }
    out.effective_pages = std::min<std::uint32_t>(total_pages, requested_pages);
    out.lag1_enabled = false;
    return out;
}

KvAutoPlanResult VramPlacementPlanner::plan_kv_auto(const KvAutoPlanInput & in) {
    KvAutoPlanResult res;

    if (in.model_kv_malformed) {
        res.feasible = false;
        res.route = KvAutoRoute::fail_closed;
        res.tier = KvAutoTier::fail_closed;
        res.reason = "malformed_kv_geometry";
        res.error = "Malformed or corrupt model KV geometry cannot fall through to L0";
        return res;
    }

    auto uma_hard_cap_for = [](std::uint64_t avail_bytes, bool has_authorized_d) noexcept -> std::uint64_t {
        return has_authorized_d ? avail_bytes : ((avail_bytes * 85ULL) / 100ULL);
    };

    const std::uint64_t reserves = in.authorized_pool_cap_d_bytes.has_value()
        ? sat_add(in.estimated_compute_workspace_bytes, in.recurrent_ssm_est_bytes)
        : sat_add(
              sat_add(in.safety_headroom_bytes, in.driver_misc_reserve_bytes),
              sat_add(in.estimated_compute_workspace_bytes, in.recurrent_ssm_est_bytes));
    const std::uint64_t v_base = in.authorized_pool_cap_d_bytes.has_value()
        ? *in.authorized_pool_cap_d_bytes
        : in.live_free_pre_kv_bytes;
    const std::uint64_t v_avail = sat_sub(v_base, reserves);
    res.vram_avail_bytes = v_avail;

    // 1. Dynamic B2/B3 sub-parameter ladder by n_ctx & n_batch (explicit user overrides always win).
    const std::uint32_t page_tokens = in.explicit_page_tokens.value_or(64u);
    const std::uint32_t total_pages = (page_tokens > 0) ? (in.n_ctx / page_tokens) : 0u;

    std::uint32_t d_sink = 2u;
    std::uint32_t d_recent = 4u;
    std::uint32_t d_topk = 8u;
    std::uint32_t d_hot_min = 12u;
    std::size_t d_bypass_m3 = 512u;
    std::size_t d_bypass_l1 = 2048u;
    if (in.n_ctx > 131072u) {
        d_sink = 4u; d_recent = 8u; d_topk = 32u; d_hot_min = 24u; d_bypass_m3 = 1024u; d_bypass_l1 = 4096u;
    } else if (in.n_ctx >= 65536u) {
        d_sink = 4u; d_recent = 8u; d_topk = 24u; d_hot_min = 20u; d_bypass_m3 = 1024u; d_bypass_l1 = 4096u;
    } else if (in.n_ctx >= 16384u) {
        d_sink = 2u; d_recent = 6u; d_topk = 16u; d_hot_min = 16u; d_bypass_m3 = 1024u; d_bypass_l1 = 4096u;
    }

    const std::uint32_t sink_pages = in.explicit_sink_pages.value_or(d_sink);
    const std::uint32_t recent_pages = in.explicit_recent_pages.value_or(d_recent);
    const std::uint32_t topk_pages = in.explicit_topk_pages.value_or(d_topk);
    const std::uint32_t batch_pages = (page_tokens > 0) ? ((in.n_batch + page_tokens - 1u) / page_tokens) : 1u;
    const std::uint32_t n_seq_eff = std::max<std::uint32_t>(1u, in.n_seq_max);
    const std::uint32_t base_hot = n_seq_eff * (sink_pages + recent_pages + 2u) + batch_pages + 2u;
    std::uint32_t hot_pages = in.explicit_hot_pages.value_or(std::max(d_hot_min, base_hot));
    if (total_pages > 0 && hot_pages > total_pages) {
        hot_pages = total_pages;
    }
    const KvB3SummaryDtype sum_dtype = in.explicit_summary_dtype.value_or(KvB3SummaryDtype::q8_0);

    // 2. Exact byte estimators for each tier (matches real Vulkan/HIP buffers within <0.2%).
    const std::uint64_t f16_kv = (in.f16_equiv_kv_bytes > 0) ? in.f16_equiv_kv_bytes : in.full_kv_bytes;
    const std::uint64_t f16_k  = (in.f16_equiv_k_bytes > 0) ? in.f16_equiv_k_bytes : (f16_kv / 2ULL);
    const std::uint64_t q8_0_kv_bytes = (in.q8_0_equiv_kv_bytes > 0)
        ? in.q8_0_equiv_kv_bytes
        : ((f16_kv * 34ULL + 63ULL) / 64ULL);

    // v0.6.5 Step 4: Finite startup auto q8_0 eligibility gate.
    // Strict precedence: explicit -ctk/-ctv > --ppr-preset exact / --kv-auto-exact > auto q8_0.
    // Hardware + FA gate: requires flash_attn_enabled && q8_0_fa_supported (Adreno Vulkan unconditionally FALSE).
    // NEVER auto-selects q4_0.
    bool can_auto_q8_0 = false;
    std::string q8_0_block_reason;
    if (in.kv_type_explicit) {
        q8_0_block_reason = "blocked_explicit_kv_type";
    } else if (in.kv_auto_exact || in.preset_exact) {
        q8_0_block_reason = "blocked_exact_mode";
    } else if (!in.current_kv_is_fp16_or_bf16) {
        q8_0_block_reason = "already_non_fp16";
    } else if (!in.flash_attn_enabled) {
        q8_0_block_reason = "blocked_no_fa";
    } else if (!in.q8_0_fa_supported) {
        q8_0_block_reason = "blocked_backend_whitelist";
    } else if (q8_0_kv_bytes == 0ULL || q8_0_kv_bytes >= in.full_kv_bytes) {
        q8_0_block_reason = "no_q8_0_savings";
    } else {
        can_auto_q8_0 = true;
    }

    auto make_exact_result = [&](bool use_q8_0,
                                 std::uint64_t gpu_b,
                                 std::uint64_t host_b,
                                 std::string why,
                                 std::string q8_why) -> KvAutoPlanResult {
        res.feasible = true;
        res.route = KvAutoRoute::exact_elastic;
        res.tier = KvAutoTier::l0_tier_a;
        res.effective_mode = KvOffloadMode::tier_a;
        res.auto_q8_0_selected = use_q8_0;
        res.q8_0_reason = std::move(q8_why);
        res.est_gpu_kv_bytes = gpu_b;
        res.est_host_kv_bytes = host_b;
        res.reason = std::move(why);
        return res;
    };

    auto make_b1_result = [&](std::uint64_t gpu_b,
                              std::uint64_t host_b,
                              std::string why,
                              std::string q8_why) -> KvAutoPlanResult {
        res.feasible = true;
        res.route = KvAutoRoute::b1_hybrid;
        res.tier = KvAutoTier::b1_hybrid;
        res.effective_mode = KvOffloadMode::b1_hybrid;
        res.auto_q8_0_selected = false;
        res.q8_0_reason = std::move(q8_why);
        res.est_gpu_kv_bytes = gpu_b;
        res.est_host_kv_bytes = host_b;
        res.reason = std::move(why);
        return res;
    };

    auto make_fail_result = [&](std::string why,
                                std::string err,
                                std::string q8_why) -> KvAutoPlanResult {
        res.feasible = false;
        res.route = KvAutoRoute::fail_closed;
        res.tier = KvAutoTier::fail_closed;
        res.effective_mode = KvOffloadMode::tier_a;
        res.auto_q8_0_selected = false;
        res.q8_0_reason = std::move(q8_why);
        res.reason = std::move(why);
        res.error = std::move(err);
        return res;
    };
    const std::uint64_t hot_bytes = (total_pages > 0)
        ? ((in.full_kv_bytes / total_pages) * hot_pages + ((in.full_kv_bytes % total_pages) * hot_pages) / total_pages)
        : in.full_kv_bytes;
    // Summary tensor: 2 * head_dim per page per KV head. F16 = 2 * (f16_k / page_tokens); Q8_0 = 34/64 of F16.
    const std::uint64_t sum_f16_bytes = (page_tokens > 0) ? ((f16_k * 2ULL) / page_tokens) : 0ULL;
    const std::uint64_t sum_bytes = (sum_dtype == KvB3SummaryDtype::q8_0)
        ? ((sum_f16_bytes * 34ULL + 63ULL) / 64ULL)
        : sum_f16_bytes;
    // Cold pools: Q4_0 = 18/64 of F16 (4.50 bpe); Q3_K = 110/512 (3.4375 bpe).
    // M3-2 Host cold (q3_ppr / q2_ppr) uses the exact codec per-layer group-size formula (G=64 vs G=32).
    const std::uint64_t cold_q4_bytes  = (f16_kv * 18ULL + 63ULL) / 64ULL;
    const std::uint64_t cold_q3k_bytes = (f16_kv * 110ULL + 511ULL) / 512ULL;

    const std::uint64_t est_m3_1_gpu  = sat_add(sat_add(hot_bytes, cold_q4_bytes), sum_bytes);
    const std::uint64_t est_m3_q3k_gpu = sat_add(sat_add(hot_bytes, cold_q3k_bytes), sum_bytes);
    const std::uint64_t est_m3_2_gpu  = sat_add(hot_bytes, sum_bytes);

    // Shared exact codec per-layer-page sizing & unified cold candidate evaluator:
    // - Shares kv_b3_layer_page_encoded_bytes() with KvB3ColdPageStore (exact G=64 vs G=32 group sizing).
    // - Separates unknown RAM budget (std::nullopt) from known zero remaining RAM (0ULL) for strict monotonicity.
    // - Evaluates true demotable pages (total_pages - min(hot_pages, sink + recent)) uniformly for tier
    //   selection, startup fail-closed admission, host RAM reservation, and runtime ram_cap / staging_cap.
    const std::uint64_t total_pages_eff = std::max<std::uint64_t>(1ULL, total_pages);
    const std::uint64_t min_hot_pinned_pages = std::min<std::uint64_t>(
        hot_pages, static_cast<std::uint64_t>(sink_pages) + recent_pages);
    const std::uint64_t max_demotable_pages = sat_sub(total_pages_eff, min_hot_pinned_pages);

    auto build_layer_page_bytes = [&](KvB3ColdDtype cold,
                                      const std::vector<KvLayerGeometry> & geoms,
                                      std::uint32_t fallback_layers,
                                      std::uint64_t fallback_f16_kv) -> std::vector<std::uint64_t> {
        std::vector<std::uint64_t> out;
        if (!geoms.empty()) {
            out.reserve(geoms.size());
            for (const auto & g : geoms) {
                const std::uint64_t b = kv_b3_layer_page_encoded_bytes(
                    cold, page_tokens, g.n_embd_k_gqa, g.n_embd_v_gqa);
                if (b > 0ULL) {
                    out.push_back(b);
                }
            }
            if (!out.empty()) {
                return out;
            }
        }
        const std::uint32_t nl = std::max<std::uint32_t>(1u, fallback_layers);
        // Infer exact uniform K/V row width from F16 total bytes when it divides cleanly into a
        // valid multiple-of-32 GQA dimension (covers synthetic unit tests without layer_kv_geoms).
        const std::uint64_t denom = 2ULL * static_cast<std::uint64_t>(std::max<std::uint32_t>(1u, in.n_ctx)) *
                                    static_cast<std::uint64_t>(nl);
        if (fallback_f16_kv > 0ULL && denom > 0ULL && (fallback_f16_kv % denom) == 0ULL) {
            const std::uint64_t kv_elems_per_tok = fallback_f16_kv / denom;
            if ((kv_elems_per_tok % 64ULL) == 0ULL && (kv_elems_per_tok / 2ULL) <= std::numeric_limits<std::uint32_t>::max()) {
                const std::uint32_t half = static_cast<std::uint32_t>(kv_elems_per_tok / 2ULL);
                const std::uint64_t lp_b = kv_b3_layer_page_encoded_bytes(cold, page_tokens, half, half);
                if (lp_b > 0ULL) {
                    out.assign(nl, lp_b);
                    return out;
                }
            }
        }
        const std::uint64_t num = (cold == KvB3ColdDtype::q2_ppr) ? 20ULL : 28ULL;
        const std::uint64_t approx_total = (fallback_f16_kv * num + 127ULL) / 128ULL;
        const std::uint64_t all_lp = static_cast<std::uint64_t>(nl) * total_pages_eff;
        const std::uint64_t lp_b = std::max<std::uint64_t>(1ULL, (approx_total + all_lp - 1ULL) / all_lp);
        out.assign(nl, lp_b);
        return out;
    };

    // P1-01: Unified geometry compatibility helper across ALL cold KV dtypes:
    //   - q4_0 / q3_ppr / q2_ppr: K > 0, K % 32 == 0, and (V == 0 || V % 32 == 0)
    //   - q3_k:                   K > 0, K % 256 == 0, and (V == 0 || V % 256 == 0)
    // Empty `geoms` (synthetic tests without per-layer geometry) returns true for compatibility.
    auto cold_dtype_geoms_supported = [](KvB3ColdDtype cold,
                                         const std::vector<KvLayerGeometry> & geoms,
                                         std::string * err_out = nullptr) -> bool {
        const std::uint32_t align = (cold == KvB3ColdDtype::q3_k) ? 256u : 32u;
        for (std::size_t gi = 0; gi < geoms.size(); ++gi) {
            const auto & g = geoms[gi];
            if (g.n_embd_k_gqa == 0u && g.n_embd_v_gqa == 0u) {
                continue;
            }
            const bool ok = (cold == KvB3ColdDtype::q3_k)
                ? (g.n_embd_k_gqa > 0u && (g.n_embd_k_gqa % 256u) == 0u &&
                   (g.n_embd_v_gqa == 0u || (g.n_embd_v_gqa % 256u) == 0u))
                : kv_b3_layer_geometry_supported(g.n_embd_k_gqa, g.n_embd_v_gqa);
            if (!ok) {
                if (err_out) {
                    *err_out = std::string("Cold KV dtype (") + kv_b3_cold_dtype_name(cold) +
                               ") incompatible with layer " + std::to_string(gi) +
                               " geometry (n_embd_k_gqa=" + std::to_string(g.n_embd_k_gqa) +
                               ", n_embd_v_gqa=" + std::to_string(g.n_embd_v_gqa) +
                               "; requires K > 0 and K/V divisible by " + std::to_string(align) + ")";
                }
                return false;
            }
        }
        return true;
    };

    std::string single_q4_geom_err;
    const bool q4_0_eligible = cold_dtype_geoms_supported(KvB3ColdDtype::q4_0, in.layer_kv_geoms, &single_q4_geom_err);
    const bool q3_k_eligible_eff =
        in.q3_k_eligible && cold_dtype_geoms_supported(KvB3ColdDtype::q3_k, in.layer_kv_geoms);

    struct ColdCandidatePlan {
        bool feasible = true;
        bool failed_geometry = false;            // A1: Layer K/V width incompatible with q3_ppr/q2_ppr (not 32-aligned)
        bool failed_ram_workspace = false;       // Distinguishes host/UMA RAM shortfall from disk budget shortfall
        bool needs_disk_spill = false;
        std::uint64_t demotable_bytes = 0;       // True max logical cold bytes (excl. pinned hot pages)
        std::uint64_t cold_ram_cap_bytes = 0;    // Pure resident cold-page RAM cap when spilling (0 = unclamped)
        std::uint64_t staging_bytes = 0;         // Bounded staging RAM overhead when spilling
        std::uint64_t host_resident_bytes = 0;   // Resident cold RAM + staging
        std::uint64_t disk_spill_bytes = 0;      // Logical cold KV bytes expected to spill to disk
        std::uint64_t disk_arena_req_bytes = 0;  // Exact conservative 32 KiB slot-aligned disk arena requirement
        std::string error;
    };

    auto evaluate_cold_candidate = [&](KvB3ColdDtype cold,
                                       std::optional<std::uint64_t> max_host_ram_bytes,
                                       const std::vector<KvLayerGeometry> & geoms,
                                       std::uint32_t fallback_layers,
                                       std::uint64_t fallback_f16_kv) -> ColdCandidatePlan {
        ColdCandidatePlan out;
        constexpr std::uint64_t kSlotBytes = kKvB3ColdDiskSlotBytes;
        constexpr std::uint64_t kOverhead = kKvB3ColdDiskRecordOverheadBytes;

        // A1: Reject q3_ppr/q2_ppr if ANY KV layer has K or non-empty V not divisible by 32
        // (avoids silent tail truncation in G=64/G=32 codec loops).
        for (std::size_t gi = 0; gi < geoms.size(); ++gi) {
            const auto & g = geoms[gi];
            if (g.n_embd_k_gqa == 0u && g.n_embd_v_gqa == 0u) {
                continue;
            }
            if (!kv_b3_layer_geometry_supported(g.n_embd_k_gqa, g.n_embd_v_gqa)) {
                out.feasible = false;
                out.failed_geometry = true;
                out.error = "Cold KV codec (q3_ppr/q2_ppr) incompatible with layer " +
                            std::to_string(gi) + " geometry (n_embd_k_gqa=" +
                            std::to_string(g.n_embd_k_gqa) + ", n_embd_v_gqa=" +
                            std::to_string(g.n_embd_v_gqa) + "; requires K > 0 and K/V divisible by 32)";
                return out;
            }
        }

        const auto layer_lp = build_layer_page_bytes(cold, geoms, fallback_layers, fallback_f16_kv);
        std::uint64_t sum_lp_bytes = 0ULL;
        std::uint64_t max_lp_bytes = 1ULL;
        std::uint64_t sum_lp_slots = 0ULL;
        struct LayerSlotInfo {
            std::uint64_t bytes = 0;
            std::uint64_t slots = 0;
        };
        std::vector<LayerSlotInfo> linfo;
        linfo.reserve(layer_lp.size());
        for (std::uint64_t b : layer_lp) {
            const std::uint64_t eff_b = std::max<std::uint64_t>(1ULL, b);
            const std::uint64_t sl = ((eff_b + kOverhead) + kSlotBytes - 1ULL) / kSlotBytes;
            sum_lp_bytes = sat_add(sum_lp_bytes, eff_b);
            max_lp_bytes = std::max(max_lp_bytes, eff_b);
            sum_lp_slots = sat_add(sum_lp_slots, sl);
            linfo.push_back(LayerSlotInfo{ eff_b, sl });
        }

        const std::uint64_t demotable_bytes = (max_demotable_pages == 0ULL)
            ? 0ULL
            : (sum_lp_bytes > (std::numeric_limits<std::uint64_t>::max() / max_demotable_pages)
                   ? std::numeric_limits<std::uint64_t>::max()
                   : (sum_lp_bytes * max_demotable_pages));
        const std::uint64_t total_demotable_slots = (max_demotable_pages == 0ULL)
            ? 0ULL
            : (sum_lp_slots > (std::numeric_limits<std::uint64_t>::max() / max_demotable_pages)
                   ? std::numeric_limits<std::uint64_t>::max()
                   : (sum_lp_slots * max_demotable_pages));
        out.demotable_bytes = demotable_bytes;

        const bool user_cap_forces_spill =
            in.disk_spill_enabled && in.disk_spill_ram_cap_bytes > 0ULL &&
            demotable_bytes > in.disk_spill_ram_cap_bytes;
        const bool ram_limit_forces_spill =
            max_host_ram_bytes.has_value() && demotable_bytes > *max_host_ram_bytes;
        const bool wants_spill = user_cap_forces_spill || ram_limit_forces_spill;

        if (!wants_spill) {
            out.feasible = true;
            out.needs_disk_spill = false;
            out.host_resident_bytes = demotable_bytes;
            return out;
        }

        if (!in.disk_spill_enabled) {
            out.feasible = false;
            out.failed_ram_workspace = true;
            out.error = "Cold KV requires " + std::to_string((demotable_bytes + kMiB - 1ULL) / kMiB) +
                        " MiB of host RAM, exceeding usable budget and disk spill is disabled";
            return out;
        }

        // Minimum working space required to commit spilled cold pages safely without starving RAM:
        // at least one full encoded layer-page record in staging (>= 64 KiB) + minimum resident cold RAM.
        const std::uint64_t min_staging = std::max<std::uint64_t>(64ULL << 10, max_lp_bytes + kOverhead);
        const std::uint64_t min_cold_ram = (in.disk_spill_ram_cap_bytes > 0ULL)
            ? std::max<std::uint64_t>(1ULL, std::min<std::uint64_t>(in.disk_spill_ram_cap_bytes, max_lp_bytes))
            : max_lp_bytes;
        const std::uint64_t default_staging = 8ULL * kMiB;
        const std::uint64_t base_staging = std::max<std::uint64_t>(
            min_staging, (in.disk_spill_staging_bytes > 0ULL) ? in.disk_spill_staging_bytes : default_staging);

        std::uint64_t staging = base_staging;
        std::uint64_t cold_res = demotable_bytes;
        if (in.disk_spill_ram_cap_bytes > 0ULL) {
            cold_res = std::min(cold_res, in.disk_spill_ram_cap_bytes);
        }
        if (max_host_ram_bytes.has_value()) {
            const std::uint64_t H = *max_host_ram_bytes;
            if (H < sat_add(min_staging, min_cold_ram)) {
                out.feasible = false;
                out.failed_ram_workspace = true;
                out.error = "Insufficient host RAM remaining (" + std::to_string(H) +
                            " B) for cold KV disk spill staging + resident workspace (requires >= " +
                            std::to_string(sat_add(min_staging, min_cold_ram)) + " B)";
                return out;
            }
            // Monotonic split: staging(H) = clamp(min(base_staging, H/4), min_staging, H - min_cold_ram).
            // H - staging(H) is strictly non-decreasing in H across all H >= min_staging + min_cold_ram.
            const std::uint64_t max_staging_for_H = sat_sub(H, min_cold_ram);
            staging = std::min<std::uint64_t>(base_staging, H / 4ULL);
            if (staging < min_staging) {
                staging = min_staging;
            }
            if (staging > max_staging_for_H) {
                staging = max_staging_for_H;
            }
            const std::uint64_t max_cold_res = sat_sub(H, staging);
            cold_res = std::min(cold_res, max_cold_res);
        } else if (in.disk_spill_ram_cap_bytes > 0ULL) {
            // Keep staging aligned with KvB3ColdPageStore default min(ram_cap/4, 8 MiB) when host cap is unknown.
            staging = std::max<std::uint64_t>(
                min_staging, std::min<std::uint64_t>(base_staging, std::max<std::uint64_t>(min_staging, cold_res / 4ULL)));
        }

        // Compute conservative upper bound on spilled 32 KiB disk slots across uniform OR heterogeneous layers:
        // Assign resident RAM to layers with the LOWEST slots/byte density first (minimum slots saved per
        // byte of RAM) so no runtime eviction order can ever require more disk slots than estimated.
        std::sort(linfo.begin(), linfo.end(), [](const LayerSlotInfo & a, const LayerSlotInfo & b) {
            // Exact overflow-free comparison of a.slots / a.bytes vs b.slots / b.bytes (portable ISO C++17).
            auto mul_u64 = [](std::uint64_t x, std::uint64_t y) noexcept -> std::pair<std::uint64_t, std::uint64_t> {
                const std::uint64_t x_lo = x & 0xFFFFFFFFULL, x_hi = x >> 32;
                const std::uint64_t y_lo = y & 0xFFFFFFFFULL, y_hi = y >> 32;
                const std::uint64_t p0 = x_lo * y_lo;
                const std::uint64_t p1 = x_lo * y_hi;
                const std::uint64_t p2 = x_hi * y_lo;
                const std::uint64_t p3 = x_hi * y_hi;
                const std::uint64_t mid = (p0 >> 32) + (p1 & 0xFFFFFFFFULL) + (p2 & 0xFFFFFFFFULL);
                const std::uint64_t hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
                const std::uint64_t lo = (mid << 32) | (p0 & 0xFFFFFFFFULL);
                return { hi, lo };
            };
            const auto lhs = mul_u64(a.slots, b.bytes);
            const auto rhs = mul_u64(b.slots, a.bytes);
            if (lhs != rhs) {
                return lhs < rhs;
            }
            return a.bytes > b.bytes;
        });
        std::uint64_t rem_ram = cold_res;
        std::uint64_t saved_slots = 0ULL;
        for (const auto & li : linfo) {
            if (rem_ram < li.bytes || max_demotable_pages == 0ULL) {
                continue;
            }
            const std::uint64_t take = std::min<std::uint64_t>(max_demotable_pages, rem_ram / li.bytes);
            saved_slots = sat_add(saved_slots, take * li.slots);
            rem_ram -= take * li.bytes;
        }
        const std::uint64_t spilled_slots = sat_sub(total_demotable_slots, saved_slots);
        const std::uint64_t arena_req = (spilled_slots > (std::numeric_limits<std::uint64_t>::max() / kSlotBytes))
            ? std::numeric_limits<std::uint64_t>::max()
            : (spilled_slots * kSlotBytes);
        const std::uint64_t spill_logical = sat_sub(demotable_bytes, cold_res);

        out.needs_disk_spill = (spilled_slots > 0ULL);
        out.cold_ram_cap_bytes = cold_res;
        out.staging_bytes = out.needs_disk_spill ? staging : 0ULL;
        out.host_resident_bytes = sat_add(cold_res, out.staging_bytes);
        out.disk_spill_bytes = out.needs_disk_spill ? spill_logical : 0ULL;
        out.disk_arena_req_bytes = arena_req;

        if (in.disk_spill_budget_bytes > 0ULL && arena_req > in.disk_spill_budget_bytes) {
            out.feasible = false;
            out.error = "Cold KV disk spill requires " + std::to_string((arena_req + kMiB - 1ULL) / kMiB) +
                        " MiB of 32 KiB arena slots, exceeding available cold disk budget " +
                        std::to_string(in.disk_spill_budget_bytes / kMiB) +
                        " MiB (after prompt-cache share). Increase PPR_KV_DISK_BUDGET or reduce -c.";
            return out;
        }
        if (max_host_ram_bytes.has_value() && out.host_resident_bytes > *max_host_ram_bytes) {
            out.feasible = false;
            out.failed_ram_workspace = true;
            out.error = "Disk-backed cold KV resident RAM + staging exceeds usable host RAM budget";
            return out;
        }
        return out;
    };

    auto est_warm_bytes_for = [&](std::uint64_t dev_f16_kv,
                                  std::uint64_t dev_q8_kv,
                                  std::uint32_t dev_layers,
                                  const std::vector<KvLayerGeometry> & dev_geoms,
                                  KvB3ColdDtype dev_cold,
                                  KvB3WarmDtype eff_warm_dtype,
                                  std::uint32_t w) noexcept -> std::uint64_t {
        if (w == 0u || in.n_ctx == 0u || page_tokens == 0u) {
            return 0ULL;
        }
        const std::uint64_t warm_cells = static_cast<std::uint64_t>(w) * page_tokens;
        std::uint64_t kv_b = 0ULL;
        if (eff_warm_dtype == KvB3WarmDtype::quant_ext) {
            if (!dev_geoms.empty()) {
                for (const auto & g : dev_geoms) {
                    const std::uint64_t pb = kv_b3_layer_page_encoded_bytes(
                        dev_cold, page_tokens, g.n_embd_k_gqa, g.n_embd_v_gqa);
                    kv_b = sat_add(kv_b, pb * w);
                }
            } else {
                const std::uint64_t f16_w = (dev_f16_kv / in.n_ctx) * warm_cells +
                                            ((dev_f16_kv % in.n_ctx) * warm_cells) / in.n_ctx;
                // Conservative fallback when per-layer geometries are omitted (covers G=32 worst case):
                // q3_ppr G=32: 16B / 64B = 8/32 (25.0%); q2_ppr G=32: 12B / 64B = 6/32 (18.75%).
                const std::uint64_t num = (dev_cold == KvB3ColdDtype::q2_ppr) ? 6ULL : 8ULL;
                kv_b = (f16_w * num + 31ULL) / 32ULL;
            }
        } else if (eff_warm_dtype == KvB3WarmDtype::q8_0) {
            if (dev_q8_kv > 0ULL) {
                kv_b = (dev_q8_kv / in.n_ctx) * warm_cells +
                       ((dev_q8_kv % in.n_ctx) * warm_cells) / in.n_ctx;
            } else {
                const std::uint64_t f16_w = (dev_f16_kv / in.n_ctx) * warm_cells +
                                            ((dev_f16_kv % in.n_ctx) * warm_cells) / in.n_ctx;
                kv_b = (f16_w * 34ULL + 63ULL) / 64ULL;
            }
        } else {
            kv_b = (dev_f16_kv / in.n_ctx) * warm_cells +
                   ((dev_f16_kv % in.n_ctx) * warm_cells) / in.n_ctx;
        }
        const std::uint64_t rows_b = static_cast<std::uint64_t>(dev_layers) * warm_cells * 4ULL;
        return sat_add(kv_b, rows_b);
    };
    auto est_host_warm_bytes_for = [&](std::uint32_t w) noexcept -> std::uint64_t {
        if (w == 0u || in.n_ctx == 0u || page_tokens == 0u) {
            return 0ULL;
        }
        const std::uint64_t warm_cells = static_cast<std::uint64_t>(w) * page_tokens;
        return (f16_kv / in.n_ctx) * warm_cells +
               ((f16_kv % in.n_ctx) * warm_cells) / in.n_ctx;
    };

    auto apply_b2_tier = [&](KvAutoTier tier, KvB3ColdDtype cold, std::uint64_t gpu_b, std::uint64_t host_b, std::string why,
                             std::uint64_t disk_spill_b = 0ULL, std::uint64_t disk_arena_req_b = 0ULL,
                             std::uint64_t cold_ram_cap_b = 0ULL, std::uint64_t disk_staging_b = 0ULL) {
        res.feasible = true;
        res.route = KvAutoRoute::paged_tiered;
        res.tier = tier;
        res.effective_mode = KvOffloadMode::b2_paged;
        res.auto_q8_0_selected = false;
        res.q8_0_reason = can_auto_q8_0 ? "routed_to_paged_tiered" : q8_0_block_reason;
        res.cold_dtype = cold;
        res.exec_mode = in.explicit_exec_mode.value_or(
            (cold != KvB3ColdDtype::off) ? KvB2ExecMode::scratch_gather : KvB2ExecMode::auto_select);
        res.page_tokens = page_tokens;
        res.sink_pages = sink_pages;
        res.recent_pages = recent_pages;
        res.topk_pages = topk_pages;
        res.hot_pages = (cold != KvB3ColdDtype::off) ? hot_pages : 0u;
        res.summary_dtype = sum_dtype;
        res.sparse_enabled = in.explicit_sparse.value_or(true);
        res.bypass_tokens = in.explicit_bypass_tokens.value_or(
            (cold != KvB3ColdDtype::off) ? d_bypass_m3 : d_bypass_l1);
        res.est_gpu_kv_bytes = gpu_b;
        res.est_host_kv_bytes = host_b;
        res.effective_cold_ram_cap_bytes = cold_ram_cap_b;
        res.est_disk_staging_bytes = disk_staging_b;
        res.est_disk_spill_kv_bytes = disk_spill_b;
        res.est_disk_arena_req_bytes = disk_arena_req_b;
        res.cold_disk_spill_active = (disk_spill_b > 0ULL || disk_staging_b > 0ULL || cold_ram_cap_b > 0ULL);
        res.warm_pages = 0u;
        res.warm_lag1 = false;
        res.warm_dtype = resolve_kv_b3_warm_dtype(
            in.requested_warm_dtype, in.warm_quant_ext_supported, in.warm_q8_0_eligible);
        res.est_warm_gpu_bytes = 0ULL;
        res.warm_reason = "off_not_m3_2";

        const bool is_m3_2_host_cold = (cold == KvB3ColdDtype::q3_ppr || cold == KvB3ColdDtype::q2_ppr);
        if (is_m3_2_host_cold) {
            if (in.explicit_warm_pages.has_value()) {
                const auto wres = resolve_effective_warm_pages(
                    *in.explicit_warm_pages,
                    in.explicit_warm_lag1.value_or(false),
                    res.sparse_enabled,
                    total_pages,
                    topk_pages,
                    sink_pages);
                res.warm_pages = wres.effective_pages;
                res.warm_lag1 = wres.lag1_enabled;
                if (res.warm_lag1) {
                    if (in.per_gpu.size() >= 2u && res.per_gpu.size() == in.per_gpu.size()) {
                        std::uint64_t total_warm = 0ULL;
                        for (std::size_t d = 0; d < in.per_gpu.size(); ++d) {
                            auto & pg = res.per_gpu[d];
                            if (pg.cold_dtype == KvB3ColdDtype::q3_ppr || pg.cold_dtype == KvB3ColdDtype::q2_ppr) {
                                const auto & dev = in.per_gpu[d];
                                const std::uint64_t d_f16_kv = (dev.f16_equiv_kv_bytes > 0) ? dev.f16_equiv_kv_bytes : dev.full_kv_bytes;
                                const KvB3WarmDtype d_wdtype = resolve_kv_b3_warm_dtype(
                                    in.requested_warm_dtype, dev.warm_quant_ext_supported, dev.warm_q8_0_eligible);
                                const std::uint64_t d_warm = est_warm_bytes_for(
                                    d_f16_kv, dev.q8_0_equiv_kv_bytes, dev.n_kv_layers,
                                    dev.layer_kv_geoms, pg.cold_dtype, d_wdtype, res.warm_pages);
                                pg.est_gpu_kv_bytes = sat_add(pg.est_gpu_kv_bytes, d_warm);
                                total_warm = sat_add(total_warm, d_warm);
                            }
                        }
                        res.est_warm_gpu_bytes = total_warm;
                    } else {
                        res.est_warm_gpu_bytes = est_warm_bytes_for(
                            f16_kv, q8_0_kv_bytes, in.n_kv_layers, in.layer_kv_geoms, cold, res.warm_dtype, res.warm_pages);
                    }
                    res.est_gpu_kv_bytes = sat_add(res.est_gpu_kv_bytes, res.est_warm_gpu_bytes);
                } else if (res.warm_pages > 0u) {
                    res.est_host_kv_bytes = sat_add(res.est_host_kv_bytes, est_host_warm_bytes_for(res.warm_pages));
                }
                res.warm_reason = (res.warm_pages == 0u)
                    ? ((*in.explicit_warm_pages == 0u) ? "explicit_disabled" : "explicit_ineligible_total_pages")
                    : "explicit_override";

                // P2-1: Final hard-cap verification after adding effective Warm Cache reservation.
                auto fail_explicit_warm = [&](const char * r_tag, std::uint64_t need_b, std::uint64_t cap_b) -> KvAutoPlanResult {
                    const std::uint64_t deficit_b = sat_sub(need_b, cap_b);
                    std::string msg = "Explicit Warm Cache (effective_pages=" + std::to_string(res.warm_pages) +
                        ", min_lag1_pages=" + std::to_string(wres.min_lag1_pages) +
                        ", dtype=" + kv_b3_warm_dtype_name(res.warm_dtype) +
                        ", warm_mib=" + std::to_string(static_cast<double>(res.est_warm_gpu_bytes) / double(kMiB)) +
                        ") exceeds hard memory ceiling by " +
                        std::to_string((deficit_b + kMiB - 1ULL) / kMiB) + " MiB (" +
                        std::to_string((need_b + kMiB - 1ULL) / kMiB) + " / " +
                        std::to_string(cap_b / kMiB) + " MiB); disable warm (--kv-b3-warm-pages 0) or reduce -c";
                    res.feasible = false;
                    res.route = KvAutoRoute::fail_closed;
                    res.tier = KvAutoTier::fail_closed;
                    res.warm_reason = r_tag;
                    res.reason = r_tag;
                    res.error = std::move(msg);
                    return res;
                };
                if (res.warm_pages > 0u) {
                    if (in.env_class == EnvClass::type_b &&
                        (in.authorized_pool_cap_d_bytes.has_value() || in.live_free_pre_kv_bytes > 0ULL)) {
                        const std::uint64_t uma_hard = uma_hard_cap_for(
                            v_avail, in.authorized_pool_cap_d_bytes.has_value());
                        const std::uint64_t combined = sat_add(res.est_gpu_kv_bytes, res.est_host_kv_bytes);
                        if (combined > uma_hard) {
                            return fail_explicit_warm("explicit_warm_exceeds_uma_hard_cap", combined, uma_hard);
                        }
                    } else if (in.env_class == EnvClass::cpu_fallback && in.host_avail_bytes > 0ULL) {
                        const std::uint64_t cpu_hard = (in.host_avail_bytes * 80ULL) / 100ULL;
                        if (res.est_host_kv_bytes > cpu_hard) {
                            return fail_explicit_warm("explicit_warm_exceeds_host_hard_cap", res.est_host_kv_bytes, cpu_hard);
                        }
                    } else if (in.per_gpu.size() >= 2u && res.per_gpu.size() == in.per_gpu.size()) {
                        for (std::size_t d = 0; d < in.per_gpu.size(); ++d) {
                            if ((in.per_gpu[d].authorized_pool_cap_d_bytes.has_value() ||
                                 in.per_gpu[d].live_free_pre_kv_bytes > 0ULL) &&
                                res.per_gpu[d].est_gpu_kv_bytes > res.per_gpu[d].vram_avail_bytes) {
                                return fail_explicit_warm("explicit_warm_exceeds_vram_hard_cap",
                                                          res.per_gpu[d].est_gpu_kv_bytes,
                                                          res.per_gpu[d].vram_avail_bytes);
                            }
                        }
                    } else if ((in.authorized_pool_cap_d_bytes.has_value() || in.live_free_pre_kv_bytes > 0ULL) &&
                               res.est_gpu_kv_bytes > v_avail) {
                        return fail_explicit_warm("explicit_warm_exceeds_vram_hard_cap", res.est_gpu_kv_bytes, v_avail);
                    }
                }
            } else if (in.kv_auto_exact || !res.sparse_enabled || in.n_gpu_devices == 0u || in.n_ctx == 0u) {
                res.warm_reason = "off_ineligible";
            } else if (in.n_seq_max > 1u) {
                res.warm_reason = "off_multi_seq";
            } else {
                const std::uint32_t w_min = sat_add(static_cast<std::uint64_t>(topk_pages) + sink_pages, 4ULL) > 1024ULL
                    ? 1024u : (topk_pages + sink_pages + 4u);
                std::vector<std::uint32_t> candidates;
                if (w_min <= 32u) {
                    candidates.push_back(32u);
                    if (w_min <= 24u) {
                        candidates.push_back(24u);
                    }
                } else if (w_min <= 48u) {
                    candidates.push_back(w_min);
                }

                // Shallow-attention (<= 16 KV layers, e.g., hybrid MoE like Qwen3-Next-80B) + disk spill:
                // prefer Stage 2A (Host F16 exact Warm LRU, 0 GPU VRAM, 0 expert crowding, bit-exact).
                const bool prefer_stage2a_shallow_spill =
                    in.disk_spill_enabled &&
                    in.n_kv_layers > 0u &&
                    in.n_kv_layers <= 16u &&
                    !in.explicit_warm_lag1.value_or(false);
                bool stage2a_blocked_uma = false;
                if (prefer_stage2a_shallow_spill) {
                    const bool uma_auth = (in.env_class == EnvClass::type_b && in.authorized_pool_cap_d_bytes.has_value());
                    const std::uint64_t uma_hard_cap = uma_hard_cap_for(v_avail, in.authorized_pool_cap_d_bytes.has_value());
                    for (std::uint32_t w : candidates) {
                        const std::uint64_t w_host_b = est_host_warm_bytes_for(w);
                        const bool host_ok = uma_auth
                            ? true
                            : ((in.host_avail_bytes == 0ULL) || (w_host_b <= in.host_avail_bytes / 10ULL));
                        const bool uma_ok = (in.env_class != EnvClass::type_b) ||
                            (sat_add(sat_add(gpu_b, host_b), w_host_b) <= uma_hard_cap &&
                             sat_add(gpu_b, w_host_b) <= sat_sub(v_avail, 256ULL * kMiB));
                        if (!uma_ok) {
                            stage2a_blocked_uma = true;
                        }
                        if (host_ok && uma_ok && w_host_b <= 256ULL * kMiB) {
                            res.warm_pages = w;
                            res.warm_lag1 = false;
                            res.est_warm_gpu_bytes = 0ULL;
                            res.est_host_kv_bytes = sat_add(res.est_host_kv_bytes, w_host_b);
                            res.warm_reason = "auto_r2_s2a_shallow_disk_spill";
                            break;
                        }
                    }
                    if (res.warm_pages > 0u) {
                        res.reason = std::move(why);
                        return res;
                    }
                    if (stage2a_blocked_uma) {
                        res.warm_reason = "blocked_uma_hard_cap";
                    }
                }

                std::uint64_t total_paged_exp_all_devs = in.paged_expert_bytes;
                if (in.per_gpu.size() >= 2) {
                    total_paged_exp_all_devs = 0ULL;
                    for (const auto & dev : in.per_gpu) {
                        total_paged_exp_all_devs = sat_add(total_paged_exp_all_devs, dev.paged_expert_bytes);
                    }
                }
                // True Upload-Bound regime (all paged experts fit in Host RAM, matching over_ram_disk_bound == 0).
                // Live RX 7900 XT GLM-4.5-Air verification confirmed:
                // - When over_ram_disk_bound == 0 (Upload-Bound), Stage 2B W=32 wins +21..+26 ms/tok;
                // - When over_ram_disk_bound == 1 (85% cap_residency, O_DIRECT NVMe active), W=0 (249.8 ms,
                //   819 slots) beats W=32 (261.3 ms, 783 slots) because 36 freed slots cut O_DIRECT NVMe reads.
                const bool paged_experts_fit_host_ram =
                    (in.host_avail_bytes > 0ULL) &&
                    (total_paged_exp_all_devs > 0ULL) &&
                    (total_paged_exp_all_devs <= in.host_avail_bytes);

                auto check_single_dev = [&](EnvClass d_env,
                                            bool d_has_authorized_d,
                                            std::uint64_t d_v_avail,
                                            std::uint64_t d_gpu_kv,
                                            std::uint64_t d_host_kv,
                                            std::uint64_t d_paged_exp,
                                            std::uint64_t d_warm_b,
                                            std::string & out_tag) -> bool {
                    const std::uint64_t min_margin = 256ULL * kMiB;
                    if (sat_add(d_gpu_kv, d_warm_b) > sat_sub(d_v_avail, min_margin)) {
                        out_tag = "blocked_vram_headroom";
                        return false;
                    }
                    if (d_env == EnvClass::type_b) {
                        const std::uint64_t uma_hard_cap = uma_hard_cap_for(d_v_avail, d_has_authorized_d);
                        if (sat_add(sat_add(d_gpu_kv, d_host_kv), d_warm_b) > uma_hard_cap) {
                            out_tag = "blocked_uma_hard_cap";
                            return false;
                        }
                    }
                    const std::uint64_t exp_avail = sat_sub(d_v_avail, d_gpu_kv);
                    // Non-frequent-paging regime: dense model or estimated expert residency >= 80%
                    if (d_paged_exp == 0ULL || exp_avail >= (d_paged_exp * 80ULL) / 100ULL) {
                        out_tag = (d_paged_exp == 0ULL) ? "auto_r2_dense" : "auto_r2_high_residency";
                        return true;
                    }
                    // Frequent-paging MoE regime:
                    // 1) In-RAM Upload-Bound discrete GPU (all paged experts fit in Host RAM, NOT over-RAM NVMe-bound):
                    //    empirical 4-model ablation (GLM-4.5-Air 16K–48K) proved Stage 2B saves +21..+26 ms/tok
                    //    while expert-slot cost is only 1.2..8.7 ms/tok -> allow crowding <= 6% & residency >= 10%.
                    // 2) General / over-RAM NVMe-bound regime (e.g., 235B on 96 GiB RAM):
                    //    keep strict guard (crowding <= 2% AND (residency >= 20% || disk_spill)).
                    if (exp_avail == 0ULL) {
                        out_tag = "blocked_expert_crowding";
                        return false;
                    }
                    const bool low_crowding = (d_warm_b * 100ULL <= exp_avail * 2ULL);
                    const bool not_starved = (exp_avail * 100ULL >= d_paged_exp * 20ULL) || in.disk_spill_enabled;
                    if (low_crowding && not_starved) {
                        out_tag = in.disk_spill_enabled ? "auto_r2_paged_disk_spill" : "auto_r2_paged_low_crowding";
                        return true;
                    }
                    // Stage 3B ultra-low crowding (<= 1% of expert VRAM, e.g. quant_ext ~80 MiB on 9+ GiB
                    // expert budget): slot cost is <= ~1% (~10 slots), while eliminating CPU cold-page
                    // decode + graph splits wins +17 ms/tok on GLM-4.5-Air 53K and +260 ms/tok on 235B 36K.
                    const bool ultra_low_crowding =
                        (d_warm_b * 100ULL <= exp_avail * 1ULL) &&
                        (exp_avail * 100ULL >= d_paged_exp * 5ULL);
                    if (ultra_low_crowding) {
                        out_tag = "auto_r2_paged_ultra_low_crowding";
                        return true;
                    }
                    const bool in_ram_low_crowding =
                        (d_env == EnvClass::type_c) &&
                        paged_experts_fit_host_ram &&
                        (d_warm_b * 100ULL <= exp_avail * 6ULL);
                    if (in_ram_low_crowding && (exp_avail * 100ULL >= d_paged_exp * 10ULL)) {
                        out_tag = "auto_r2_paged_in_ram_low_crowding";
                        return true;
                    }
                    out_tag = (!low_crowding && !in_ram_low_crowding) ? "blocked_expert_crowding" : "blocked_low_residency";
                    return false;
                };

                std::string last_block = "blocked_vram_headroom";
                for (std::uint32_t w : candidates) {
                    if (in.per_gpu.size() >= 2 && res.per_gpu.size() == in.per_gpu.size()) {
                        bool all_ok = true;
                        std::uint64_t total_warm = 0ULL;
                        std::string ok_tag = "auto_r2_multi_gpu";
                        for (std::size_t d = 0; d < in.per_gpu.size(); ++d) {
                            const auto & pg = res.per_gpu[d];
                            if (pg.cold_dtype != KvB3ColdDtype::q3_ppr && pg.cold_dtype != KvB3ColdDtype::q2_ppr) {
                                continue;
                            }
                            const auto & dev = in.per_gpu[d];
                            const std::uint64_t d_f16_kv = (dev.f16_equiv_kv_bytes > 0) ? dev.f16_equiv_kv_bytes : dev.full_kv_bytes;
                            const KvB3WarmDtype d_wdtype = resolve_kv_b3_warm_dtype(
                                in.requested_warm_dtype, dev.warm_quant_ext_supported, dev.warm_q8_0_eligible);
                            const std::uint64_t d_warm = est_warm_bytes_for(
                                d_f16_kv, dev.q8_0_equiv_kv_bytes, dev.n_kv_layers, dev.layer_kv_geoms, pg.cold_dtype, d_wdtype, w);
                            std::string d_tag;
                            if (!check_single_dev(dev.env_class, dev.authorized_pool_cap_d_bytes.has_value(),
                                                  pg.vram_avail_bytes, pg.est_gpu_kv_bytes,
                                                  pg.est_host_kv_bytes, dev.paged_expert_bytes, d_warm, d_tag)) {
                                all_ok = false;
                                last_block = d_tag;
                                break;
                            }
                            total_warm = sat_add(total_warm, d_warm);
                            ok_tag = d_tag;
                        }
                        if (all_ok && total_warm > 0ULL) {
                            const bool want_lag1 = in.explicit_warm_lag1.value_or(true);
                            const std::uint64_t host_warm_b = want_lag1 ? 0ULL : est_host_warm_bytes_for(w);
                            if (!want_lag1 && host_warm_b > 0ULL) {
                                const std::uint64_t new_host = sat_add(res.est_host_kv_bytes, host_warm_b);
                                bool any_dev_auth_d = in.authorized_pool_cap_d_bytes.has_value();
                                for (const auto & dev_i : in.per_gpu) {
                                    if (dev_i.authorized_pool_cap_d_bytes.has_value()) {
                                        any_dev_auth_d = true;
                                        break;
                                    }
                                }
                                const bool uma_auth_mode = (in.env_class == EnvClass::type_b && any_dev_auth_d);
                                const std::uint64_t uma_cap = uma_hard_cap_for(v_avail, any_dev_auth_d);
                                const bool uma_over = (in.env_class == EnvClass::type_b && uma_cap > 0ULL &&
                                                       sat_add(res.est_gpu_kv_bytes, new_host) > uma_cap);
                                const bool host_over = (!uma_auth_mode && in.host_avail_bytes > 0ULL &&
                                                        new_host > (in.host_avail_bytes * 4ULL) / 5ULL);
                                if (uma_over || host_over) {
                                    last_block = uma_over ? "blocked_host_warm_uma_cap" : "blocked_host_warm_ram_cap";
                                    continue;
                                }
                            }
                            res.warm_pages = w;
                            res.warm_lag1 = want_lag1;
                            if (res.warm_lag1) {
                                res.est_warm_gpu_bytes = total_warm;
                                res.est_gpu_kv_bytes = sat_add(res.est_gpu_kv_bytes, total_warm);
                                for (std::size_t d = 0; d < in.per_gpu.size(); ++d) {
                                    auto & pg = res.per_gpu[d];
                                    if (pg.cold_dtype == KvB3ColdDtype::q3_ppr || pg.cold_dtype == KvB3ColdDtype::q2_ppr) {
                                        const auto & dev = in.per_gpu[d];
                                        const std::uint64_t d_f16_kv = (dev.f16_equiv_kv_bytes > 0) ? dev.f16_equiv_kv_bytes : dev.full_kv_bytes;
                                        const KvB3WarmDtype d_wdtype = resolve_kv_b3_warm_dtype(
                                            in.requested_warm_dtype, dev.warm_quant_ext_supported, dev.warm_q8_0_eligible);
                                        pg.est_gpu_kv_bytes = sat_add(
                                            pg.est_gpu_kv_bytes,
                                            est_warm_bytes_for(d_f16_kv, dev.q8_0_equiv_kv_bytes, dev.n_kv_layers,
                                                               dev.layer_kv_geoms, pg.cold_dtype, d_wdtype, w));
                                    }
                                }
                            } else {
                                res.est_warm_gpu_bytes = 0ULL;
                                res.est_host_kv_bytes = sat_add(res.est_host_kv_bytes, host_warm_b);
                            }
                            res.warm_reason = ok_tag;
                            break;
                        }
                    } else {
                        const std::uint64_t w_b = est_warm_bytes_for(
                            f16_kv, q8_0_kv_bytes, in.n_kv_layers, in.layer_kv_geoms, cold, res.warm_dtype, w);
                        std::string tag;
                        if (check_single_dev(in.env_class, in.authorized_pool_cap_d_bytes.has_value(),
                                             v_avail, gpu_b, host_b, in.paged_expert_bytes, w_b, tag)) {
                            const bool want_lag1 = in.explicit_warm_lag1.value_or(true);
                            const std::uint64_t host_warm_b = want_lag1 ? 0ULL : est_host_warm_bytes_for(w);
                            if (!want_lag1 && host_warm_b > 0ULL) {
                                const std::uint64_t new_host = sat_add(res.est_host_kv_bytes, host_warm_b);
                                const bool uma_auth_mode =
                                    (in.env_class == EnvClass::type_b && in.authorized_pool_cap_d_bytes.has_value());
                                const std::uint64_t uma_cap = uma_hard_cap_for(
                                    v_avail, in.authorized_pool_cap_d_bytes.has_value());
                                const bool uma_over = (in.env_class == EnvClass::type_b && uma_cap > 0ULL &&
                                                       sat_add(res.est_gpu_kv_bytes, new_host) > uma_cap);
                                const bool host_over = (!uma_auth_mode && in.host_avail_bytes > 0ULL &&
                                                        new_host > (in.host_avail_bytes * 4ULL) / 5ULL);
                                if (uma_over || host_over) {
                                    last_block = uma_over ? "blocked_host_warm_uma_cap" : "blocked_host_warm_ram_cap";
                                    continue;
                                }
                            }
                            res.warm_pages = w;
                            res.warm_lag1 = want_lag1;
                            if (res.warm_lag1) {
                                res.est_warm_gpu_bytes = w_b;
                                res.est_gpu_kv_bytes = sat_add(res.est_gpu_kv_bytes, w_b);
                            } else {
                                res.est_warm_gpu_bytes = 0ULL;
                                res.est_host_kv_bytes = sat_add(res.est_host_kv_bytes, host_warm_b);
                            }
                            res.warm_reason = tag;
                            break;
                        }
                        last_block = tag;
                    }
                }
                if (res.warm_pages == 0u) {
                    res.warm_reason = last_block;
                }
            }
        }

        res.reason = std::move(why);
        return res;
    };

    const bool exact_only = in.kv_auto_exact || in.preset_exact;
    const bool b2_can_run = in.b2_eligible && !exact_only && !in.speculative_enabled &&
                            in.n_ctx >= 4096u && total_pages >= 32u && in.n_kv_layers > 0;
    const bool is_moe_paged = (in.paged_expert_bytes > 0);

    // Speculative decoding + explicit B3 cold dtype is an explicit user contradiction -> fail-closed.
    if (in.speculative_enabled && in.explicit_cold_dtype.has_value() && *in.explicit_cold_dtype != KvB3ColdDtype::off) {
        return make_fail_result(
            "auto_speculative_conflicts_explicit_cold_dtype",
            "Speculative decoding requires Exact Elastic KV and cannot be combined with explicit --kv-b3-cold-dtype "
            "(disable speculative decoding for Paged Tiered KV, or remove --kv-b3-cold-dtype)",
            can_auto_q8_0 ? "skipped_explicit_cold_conflict" : q8_0_block_reason);
    }

    // Fixed non-full-attention state (recurrent, conv, SWA, replay, PLE, indexer cache) MUST
    // satisfy device VRAM capacity before full-attention KV tiers can be admitted.
    if (in.per_gpu.size() < 2 &&
        in.env_class != EnvClass::cpu_fallback &&
        (in.authorized_pool_cap_d_bytes.has_value() || in.live_free_pre_kv_bytes > 0ULL) &&
        in.recurrent_ssm_est_bytes > 0ULL &&
        reserves > v_base) {
        return make_fail_result(
            "fixed_non_full_state_exceeds_vram",
            "Fixed non-full-attention state plus safety reserves exceeds available device VRAM before KV allocation",
            can_auto_q8_0 ? "blocked_fixed_state_over_vram" : q8_0_block_reason);
    }

    // 2.5 Direction 5: Multi-GPU Layer-Split Per-GPU Planner (NEVER sum free VRAM across GPUs!).
    if (in.per_gpu.size() >= 2) {
        if (in.is_row_split) {
            return make_fail_result(
                "multi_gpu_row_split_unsupported",
                "Multi-GPU KV offload requires layer-split (-sm layer); row/tensor split is not supported",
                can_auto_q8_0 ? "skipped_row_split" : q8_0_block_reason);
        }

        struct DevEval {
            const GpuDeviceKvBudget * dev = nullptr;
            std::uint64_t v_avail = 0;
            std::uint64_t kv_comfort = 0;
            std::uint64_t kv_tight = 0;
            std::uint64_t kv_hard = 0;
            std::uint64_t q8_0_kv = 0;
            std::uint64_t est_q4_gpu = 0;
            std::uint64_t est_q3k_gpu = 0;
            std::uint64_t est_m3_2_gpu = 0;
            std::uint64_t cold_q3 = 0;
            std::uint64_t cold_q2 = 0;
            bool q4_0_eligible = true;
            bool q3_k_eligible = false;
            KvB3ColdDtype chosen_cold = KvB3ColdDtype::off;
            KvAutoTier chosen_tier = KvAutoTier::l0_tier_a;
            std::string why;
        };

        std::vector<DevEval> evals(in.per_gpu.size());
        std::uint64_t min_v_avail = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t min_comfort = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t min_tight   = std::numeric_limits<std::uint64_t>::max();
        bool all_fit_l0_comfort = true;
        bool all_fit_l0_tight = true;
        bool all_fit_l0_hard = true;
        bool all_fit_q8_comfort = true;
        bool all_fit_q8_tight = true;
        bool all_fit_q8_hard = true;
        bool any_dev_paged = false;
        bool all_q4_eligible = true;
        bool all_q3k_eligible = true;
        std::string multi_q4_geom_err;
        std::uint32_t total_gpu_kv_layers = 0;

        for (std::size_t d = 0; d < in.per_gpu.size(); ++d) {
            const auto & dev = in.per_gpu[d];
            auto & ev = evals[d];
            ev.dev = &dev;
            const std::uint64_t d_reserves = dev.authorized_pool_cap_d_bytes.has_value()
                ? sat_add(dev.estimated_compute_workspace_bytes, dev.recurrent_ssm_est_bytes)
                : sat_add(
                      sat_add(dev.safety_headroom_bytes, dev.driver_misc_reserve_bytes),
                      sat_add(dev.estimated_compute_workspace_bytes, dev.recurrent_ssm_est_bytes));
            const std::uint64_t d_base = dev.authorized_pool_cap_d_bytes.has_value()
                ? *dev.authorized_pool_cap_d_bytes
                : dev.live_free_pre_kv_bytes;
            if ((dev.authorized_pool_cap_d_bytes.has_value() || dev.live_free_pre_kv_bytes > 0ULL) &&
                dev.recurrent_ssm_est_bytes > 0ULL &&
                d_reserves > d_base) {
                return make_fail_result(
                    "multi_gpu_fixed_non_full_state_exceeds_vram",
                    "Per-device fixed non-full-attention state plus safety reserves exceeds GPU VRAM",
                    can_auto_q8_0 ? "blocked_fixed_state_over_vram" : q8_0_block_reason);
            }
            ev.v_avail = sat_sub(d_base, d_reserves);
            const bool d_paged = (dev.paged_expert_bytes > 0);
            if (d_paged) any_dev_paged = true;
            if (dev.env_class == EnvClass::type_b) {
                ev.kv_comfort = d_paged ? ((ev.v_avail * 30ULL) / 100ULL) : ((ev.v_avail * 50ULL) / 100ULL);
                ev.kv_tight   = d_paged ? ((ev.v_avail * 55ULL) / 100ULL) : ((ev.v_avail * 75ULL) / 100ULL);
                ev.kv_hard    = uma_hard_cap_for(ev.v_avail, dev.authorized_pool_cap_d_bytes.has_value());
            } else {
                std::uint64_t d_floor = 0ULL;
                if (d_paged) {
                    const std::uint64_t want_f = std::clamp<std::uint64_t>(
                        (dev.paged_expert_bytes * 35ULL) / 100ULL, 512ULL * kMiB, 2ULL * kGiB);
                    d_floor = std::min<std::uint64_t>(dev.paged_expert_bytes, std::min<std::uint64_t>(want_f, ev.v_avail / 2ULL));
                }
                ev.kv_comfort = d_paged ? ((ev.v_avail * 25ULL) / 100ULL) : ((ev.v_avail * 65ULL) / 100ULL);
                const std::uint64_t t_ratio = d_paged ? ((ev.v_avail * 45ULL) / 100ULL) : ((ev.v_avail * 85ULL) / 100ULL);
                ev.kv_tight   = std::min<std::uint64_t>(t_ratio, sat_sub(ev.v_avail, d_floor));
                ev.kv_hard    = std::min<std::uint64_t>((ev.v_avail * 85ULL) / 100ULL, sat_sub(ev.v_avail, d_floor));
            }

            const std::uint64_t d_f16_kv = (dev.f16_equiv_kv_bytes > 0) ? dev.f16_equiv_kv_bytes : dev.full_kv_bytes;
            const std::uint64_t d_f16_k  = (dev.f16_equiv_k_bytes > 0) ? dev.f16_equiv_k_bytes : (d_f16_kv / 2ULL);
            ev.q8_0_kv = (dev.q8_0_equiv_kv_bytes > 0)
                ? dev.q8_0_equiv_kv_bytes
                : ((d_f16_kv * 34ULL + 63ULL) / 64ULL);
            const std::uint64_t d_hot = (total_pages > 0)
                ? ((dev.full_kv_bytes / total_pages) * hot_pages + ((dev.full_kv_bytes % total_pages) * hot_pages) / total_pages)
                : dev.full_kv_bytes;
            const std::uint64_t d_sum_f16 = (page_tokens > 0) ? ((d_f16_k * 2ULL) / page_tokens) : 0ULL;
            const std::uint64_t d_sum = (sum_dtype == KvB3SummaryDtype::q8_0)
                ? ((d_sum_f16 * 34ULL + 63ULL) / 64ULL)
                : d_sum_f16;
            const std::uint64_t d_cold_q4  = (d_f16_kv * 18ULL + 63ULL) / 64ULL;
            const std::uint64_t d_cold_q3k = (d_f16_kv * 110ULL + 511ULL) / 512ULL;
            const auto d_lp_q3 = build_layer_page_bytes(KvB3ColdDtype::q3_ppr, dev.layer_kv_geoms, dev.n_kv_layers, d_f16_kv);
            const auto d_lp_q2 = build_layer_page_bytes(KvB3ColdDtype::q2_ppr, dev.layer_kv_geoms, dev.n_kv_layers, d_f16_kv);
            std::uint64_t d_sum_q3 = 0ULL;
            for (std::uint64_t b : d_lp_q3) d_sum_q3 = sat_add(d_sum_q3, b);
            std::uint64_t d_sum_q2 = 0ULL;
            for (std::uint64_t b : d_lp_q2) d_sum_q2 = sat_add(d_sum_q2, b);
            ev.cold_q3 = (max_demotable_pages == 0ULL) ? 0ULL : (d_sum_q3 * max_demotable_pages);
            ev.cold_q2 = (max_demotable_pages == 0ULL) ? 0ULL : (d_sum_q2 * max_demotable_pages);
            ev.est_q4_gpu   = sat_add(sat_add(d_hot, d_cold_q4), d_sum);
            ev.est_q3k_gpu  = sat_add(sat_add(d_hot, d_cold_q3k), d_sum);
            ev.est_m3_2_gpu = sat_add(d_hot, d_sum);

            total_gpu_kv_layers += dev.n_kv_layers;
            min_v_avail = std::min(min_v_avail, ev.v_avail);
            min_comfort = std::min(min_comfort, ev.kv_comfort);
            min_tight   = std::min(min_tight, ev.kv_tight);
            if (dev.full_kv_bytes > ev.kv_comfort) all_fit_l0_comfort = false;
            if (dev.full_kv_bytes > ev.kv_tight)   all_fit_l0_tight = false;
            if (dev.full_kv_bytes > ev.kv_hard)    all_fit_l0_hard = false;
            if (ev.q8_0_kv > ev.kv_comfort)        all_fit_q8_comfort = false;
            if (ev.q8_0_kv > ev.kv_tight)          all_fit_q8_tight = false;
            if (ev.q8_0_kv > ev.kv_hard)           all_fit_q8_hard = false;
            std::string dev_q4_err;
            ev.q4_0_eligible = cold_dtype_geoms_supported(KvB3ColdDtype::q4_0, dev.layer_kv_geoms, &dev_q4_err);
            ev.q3_k_eligible =
                dev.q3_k_eligible && cold_dtype_geoms_supported(KvB3ColdDtype::q3_k, dev.layer_kv_geoms);
            if (dev.full_kv_bytes > 0 && !ev.q4_0_eligible) {
                all_q4_eligible = false;
                if (multi_q4_geom_err.empty()) {
                    multi_q4_geom_err = dev_q4_err;
                }
            }
            if (dev.full_kv_bytes > 0 && !ev.q3_k_eligible) all_q3k_eligible = false;
        }

        res.vram_avail_bytes = (min_v_avail == std::numeric_limits<std::uint64_t>::max()) ? 0ULL : min_v_avail;
        res.kv_comfort_bytes = (min_comfort == std::numeric_limits<std::uint64_t>::max()) ? 0ULL : min_comfort;
        res.kv_tight_bytes   = (min_tight   == std::numeric_limits<std::uint64_t>::max()) ? 0ULL : min_tight;

        auto cold_rank = [](KvB3ColdDtype c) noexcept -> int {
            switch (c) {
                case KvB3ColdDtype::off:    return 0;
                case KvB3ColdDtype::q4_0:   return 1;
                case KvB3ColdDtype::q3_k:   return 2;
                case KvB3ColdDtype::q3_ppr: return 3;
                case KvB3ColdDtype::q2_ppr: return 4;
            }
            return 0;
        };
        auto tier_for_cold = [](KvB3ColdDtype c) noexcept -> KvAutoTier {
            switch (c) {
                case KvB3ColdDtype::off:    return KvAutoTier::l0_tier_a;
                case KvB3ColdDtype::q4_0:   return KvAutoTier::l2_m3_1_q4;
                case KvB3ColdDtype::q3_k:   return KvAutoTier::l2_m3_1_q3k;
                case KvB3ColdDtype::q3_ppr: return KvAutoTier::l3_m3_2_q3;
                case KvB3ColdDtype::q2_ppr: return KvAutoTier::l4_m3_2_q2;
            }
            return KvAutoTier::l0_tier_a;
        };

        auto finalize_multi_b2 = [&](std::string why) -> KvAutoPlanResult {
            KvB3ColdDtype tightest = KvB3ColdDtype::q4_0;
            std::uint64_t sum_gpu = 0ULL;
            std::uint64_t sum_host = 0ULL;
            res.per_gpu.clear();
            res.per_gpu.reserve(evals.size());
            for (const auto & ev : evals) {
                if (cold_rank(ev.chosen_cold) > cold_rank(tightest)) {
                    tightest = ev.chosen_cold;
                }
                std::uint64_t g_b = 0ULL;
                std::uint64_t h_b = 0ULL;
                if (ev.chosen_cold == KvB3ColdDtype::q4_0) {
                    g_b = ev.est_q4_gpu;
                } else if (ev.chosen_cold == KvB3ColdDtype::q3_k) {
                    g_b = ev.est_q3k_gpu;
                } else if (ev.chosen_cold == KvB3ColdDtype::q3_ppr) {
                    g_b = ev.est_m3_2_gpu;
                    h_b = ev.cold_q3;
                } else if (ev.chosen_cold == KvB3ColdDtype::q2_ppr) {
                    g_b = ev.est_m3_2_gpu;
                    h_b = ev.cold_q2;
                } else {
                    g_b = ev.dev->full_kv_bytes;
                }
                sum_gpu  = sat_add(sum_gpu, g_b);
                sum_host = sat_add(sum_host, h_b);
                res.per_gpu.push_back(PerGpuKvPlan{
                    ev.dev->device_index,
                    tier_for_cold(ev.chosen_cold),
                    ev.chosen_cold,
                    ev.v_avail,
                    ev.kv_comfort,
                    ev.kv_tight,
                    g_b,
                    h_b,
                    ev.why,
                });
            }
            return apply_b2_tier(tier_for_cold(tightest), tightest, sum_gpu, sum_host, std::move(why));
        };

        // Explicit --kv-b3-cold-dtype override on multi-GPU
        if (in.explicit_cold_dtype.has_value() && *in.explicit_cold_dtype != KvB3ColdDtype::off) {
            if (!b2_can_run || total_gpu_kv_layers == 0) {
                return make_fail_result(
                    "multi_gpu_explicit_cold_dtype_ineligible",
                    "explicit --kv-b3-cold-dtype ineligible on multi-GPU (check -sm layer, -np 1, -fa on, n_ctx>=4096)",
                    "explicit_cold_dtype_ineligible");
            }
            const KvB3ColdDtype req = *in.explicit_cold_dtype;
            if (req == KvB3ColdDtype::q4_0 && !all_q4_eligible) {
                return make_fail_result(
                    "multi_gpu_explicit_cold_incompatible_geometry",
                    multi_q4_geom_err,
                    "explicit_cold_q4_0_ineligible");
            }
            if (req == KvB3ColdDtype::q3_k && !all_q3k_eligible) {
                return make_fail_result(
                    "auto_explicit_cold_q3_k_ineligible",
                    "explicit --kv-b3-cold-dtype=q3_k requires n_embd_k_gqa and n_embd_v_gqa divisible by 256 on all GPUs",
                    "explicit_cold_q3_k_ineligible");
            }
            for (auto & ev : evals) {
                ev.chosen_cold = req;
                ev.why = "multi_gpu_explicit_cold";
            }
            if (req == KvB3ColdDtype::q3_ppr || req == KvB3ColdDtype::q2_ppr) {
                std::vector<KvLayerGeometry> host_geoms;
                std::uint32_t host_cold_layers = 0u;
                std::uint64_t host_f16_kv = 0ULL;
                std::uint64_t total_host_req = 0ULL;
                for (const auto & ev : evals) {
                    if ((ev.dev->authorized_pool_cap_d_bytes.has_value() || ev.dev->live_free_pre_kv_bytes > 0ULL) &&
                        ev.est_m3_2_gpu > ev.kv_hard) {
                        return make_fail_result(
                            "multi_gpu_explicit_cold_insufficient_vram",
                            "Multi-GPU explicit cold dtype fail-closed: GPU " +
                            std::to_string(ev.dev->device_index) + " cannot fit hot+summary KV within safe VRAM",
                            can_auto_q8_0 ? "skipped_explicit_cold" : q8_0_block_reason);
                    }
                    total_host_req = sat_add(total_host_req, (req == KvB3ColdDtype::q3_ppr) ? ev.cold_q3 : ev.cold_q2);
                    host_cold_layers += ev.dev->n_kv_layers;
                    const std::uint64_t d_f16 = (ev.dev->f16_equiv_kv_bytes > 0ULL) ? ev.dev->f16_equiv_kv_bytes : ev.dev->full_kv_bytes;
                    host_f16_kv = sat_add(host_f16_kv, d_f16);
                    host_geoms.insert(host_geoms.end(), ev.dev->layer_kv_geoms.begin(), ev.dev->layer_kv_geoms.end());
                }
                std::optional<std::uint64_t> host_cap;
                if (in.host_avail_bytes > 0ULL) {
                    host_cap = (in.host_avail_bytes * 75ULL) / 100ULL;
                }
                const auto cand = evaluate_cold_candidate(req, host_cap, host_geoms, host_cold_layers, host_f16_kv);
                if (!cand.feasible) {
                    const char * fail_reason = cand.failed_geometry
                        ? "multi_gpu_explicit_cold_incompatible_geometry"
                        : (cand.failed_ram_workspace
                               ? "multi_gpu_explicit_cold_insufficient_host_ram"
                               : "multi_gpu_explicit_cold_insufficient_disk_budget");
                    return make_fail_result(
                        fail_reason,
                        cand.error,
                        can_auto_q8_0 ? "skipped_explicit_cold" : q8_0_block_reason);
                }
                auto r = finalize_multi_b2(
                    std::string("multi_gpu_explicit_cold_") + kv_b3_cold_dtype_name(req) +
                    (cand.needs_disk_spill ? "_disk_spill" : ""));
                const std::uint64_t warm_extra = sat_sub(r.est_host_kv_bytes, total_host_req);
                r.est_host_kv_bytes = sat_add(cand.host_resident_bytes, warm_extra);
                r.effective_cold_ram_cap_bytes = cand.cold_ram_cap_bytes;
                r.est_disk_staging_bytes = cand.staging_bytes;
                r.est_disk_spill_kv_bytes = cand.disk_spill_bytes;
                r.est_disk_arena_req_bytes = cand.disk_arena_req_bytes;
                return r;
            }
            return finalize_multi_b2(std::string("multi_gpu_explicit_cold_") + kv_b3_cold_dtype_name(req));
        }

        // All GPUs fit comfort L0 -> native full GPU KV across all cards (zero compression, zero splits)
        if (all_fit_l0_comfort || total_gpu_kv_layers == 0) {
            std::uint64_t sum_gpu = 0ULL;
            res.per_gpu.reserve(evals.size());
            for (const auto & ev : evals) {
                sum_gpu = sat_add(sum_gpu, ev.dev->full_kv_bytes);
                res.per_gpu.push_back(PerGpuKvPlan{
                    ev.dev->device_index, KvAutoTier::l0_tier_a, KvB3ColdDtype::off,
                    ev.v_avail, ev.kv_comfort, ev.kv_tight, ev.dev->full_kv_bytes, 0ULL, "gpu_fits_comfort_l0"
                });
            }
            return make_exact_result(false, sum_gpu, 0ULL, "multi_gpu_all_fit_comfort_l0", "not_needed_f16_fits_comfort");
        }

        auto finalize_multi_exact = [&](bool use_q8_0, std::string why, std::string q8_why, const char * dev_why) -> KvAutoPlanResult {
            std::uint64_t sum_gpu = 0ULL;
            res.per_gpu.clear();
            res.per_gpu.reserve(evals.size());
            for (const auto & ev : evals) {
                const std::uint64_t gb = use_q8_0 ? ev.q8_0_kv : ev.dev->full_kv_bytes;
                sum_gpu = sat_add(sum_gpu, gb);
                res.per_gpu.push_back(PerGpuKvPlan{
                    ev.dev->device_index, KvAutoTier::l0_tier_a, KvB3ColdDtype::off,
                    ev.v_avail, ev.kv_comfort, ev.kv_tight, gb, 0ULL, dev_why
                });
            }
            return make_exact_result(use_q8_0, sum_gpu, 0ULL, std::move(why), std::move(q8_why));
        };

        // Speculative decoding on Multi-GPU -> lock into Exact Elastic KV (F16 or finite auto q8_0; never B2/M3).
        if (in.speculative_enabled) {
            if (can_auto_q8_0 && all_fit_q8_hard && (any_dev_paged || !all_fit_l0_tight)) {
                return finalize_multi_exact(true, "multi_gpu_spec_exact_elastic_auto_q8_0",
                                            "auto_q8_0_spec_vram_pressure", "gpu_spec_auto_q8_0");
            }
            if (all_fit_l0_hard) {
                return finalize_multi_exact(false, "multi_gpu_spec_exact_elastic_f16",
                                            can_auto_q8_0 ? "not_needed_dense_f16_fits_tight" : q8_0_block_reason,
                                            "gpu_spec_f16");
            }
            return make_fail_result(
                "multi_gpu_spec_exact_infeasible",
                "Speculative decoding requires Exact Elastic KV (B2/M3 paged KV is incompatible), and even with auto q8_0 "
                "KV exceeds safe Multi-GPU VRAM. Try reducing -c, passing explicit -ctk q4_0 -ctv q4_0, or disabling speculative decoding to allow Paged Tiered KV.",
                can_auto_q8_0 ? "q8_0_exceeds_vram_hard_cap" : q8_0_block_reason);
        }

        // Non-speculative sweet spot: if auto q8_0 fits ALL GPUs comfortably, prefer Exact Elastic Q8_0 over lossy sparse B2/M3!
        if (can_auto_q8_0 && all_fit_q8_comfort) {
            return finalize_multi_exact(true, "multi_gpu_exact_elastic_auto_q8_0_comfort",
                                        "auto_q8_0_fits_comfort_exact", "gpu_auto_q8_0_comfort");
        }

        // B2 ineligible or --kv-auto-exact -> auto q8_0 if allowed & fits tight, else F16 tight, else per-GPU B1 exact offload
        if (!b2_can_run) {
            if (can_auto_q8_0 && all_fit_q8_tight) {
                return finalize_multi_exact(true, "multi_gpu_b2_ineligible_auto_q8_0_tight",
                                            "auto_q8_0_b2_ineligible_fits_tight", "gpu_auto_q8_0_tight");
            }
            if (all_fit_l0_tight) {
                return finalize_multi_exact(false,
                                            exact_only ? "multi_gpu_exact_fits_tight_l0" : "multi_gpu_b2_ineligible_fits_tight_l0",
                                            can_auto_q8_0 ? "q8_0_exceeds_tight_cap" : q8_0_block_reason,
                                            "gpu_fits_tight_l0");
            }
            if (in.b1_eligible) {
                std::uint64_t sum_gpu = 0ULL;
                std::uint64_t sum_host = 0ULL;
                bool any_uma_overflow = false;
                res.per_gpu.reserve(evals.size());
                for (const auto & ev : evals) {
                    const std::uint64_t ov = sat_sub(ev.dev->full_kv_bytes, ev.kv_tight);
                    if (ov > 0 && ev.dev->env_class == EnvClass::type_b) {
                        any_uma_overflow = true;
                    }
                    const std::uint64_t g_b = std::min(ev.dev->full_kv_bytes, ev.kv_tight);
                    sum_gpu  = sat_add(sum_gpu, g_b);
                    sum_host = sat_add(sum_host, ov);
                    res.per_gpu.push_back(PerGpuKvPlan{
                        ev.dev->device_index,
                        (ov > 0) ? KvAutoTier::b1_hybrid : KvAutoTier::l0_tier_a,
                        KvB3ColdDtype::off,
                        ev.v_avail, ev.kv_comfort, ev.kv_tight, g_b, ov,
                        (ov > 0) ? "gpu_overflow_b1_cpu_layers" : "gpu_fits_vram"
                    });
                }
                if (!any_uma_overflow && (in.host_avail_bytes == 0 || sum_host <= in.host_avail_bytes)) {
                    return make_b1_result(
                        sum_gpu, sum_host,
                        exact_only ? "multi_gpu_exact_fallback_b1_hybrid" : "multi_gpu_b2_ineligible_fallback_b1_hybrid",
                        can_auto_q8_0 ? "q8_0_exceeds_tight_cap" : q8_0_block_reason);
                }
            }
            return make_fail_result(
                "multi_gpu_b2_b1_infeasible",
                "Multi-GPU KV auto planner fail-closed: overflowing GPU cannot use B2 or B1 within safe VRAM + Host RAM",
                can_auto_q8_0 ? "q8_0_exceeds_tight_cap" : q8_0_block_reason);
        }

        // Per-GPU independent optimal cold tier selection (Regime A vs Regime B).
        // Two-pass selection:
        //   Pass 1 assigns mandatory GPUs (cannot fit L2 Q4_0/Q3_K within kv_tight) to q3_ppr.
        //   Pass 2 promotes optional paged-MoE GPUs from L2 M3-1 to L3 M3-2 ONLY when the resulting
        //   combined Host Q3 footprint fits cleanly inside eff_q3_cap without forcing disk spill,
        //   q2_ppr downgrade, or spurious fail-closed (respecting both Phase 5a uniform & Phase 5b hetero).
        const std::uint64_t host_q3_cap = (in.host_avail_bytes * 60ULL) / 100ULL;
        const std::uint64_t host_q2_cap = (in.host_avail_bytes * 75ULL) / 100ULL;
        const std::uint64_t eff_q3_cap = (in.disk_spill_enabled && in.disk_spill_ram_cap_bytes > 0ULL)
            ? std::min<std::uint64_t>(host_q3_cap, in.disk_spill_ram_cap_bytes)
            : host_q3_cap;

        std::uint64_t mandatory_q3_bytes = 0ULL;
        std::vector<bool> want_opt_m3_2(evals.size(), false);
        bool any_opt_m3_2 = false;
        for (std::size_t idx = 0; idx < evals.size(); ++idx) {
            auto & ev = evals[idx];
            if (ev.dev->full_kv_bytes == 0 || (ev.q4_0_eligible && ev.est_q4_gpu <= ev.kv_tight)) {
                ev.chosen_cold = KvB3ColdDtype::q4_0;
                ev.why = "gpu_l2_m3_1_q4_zero_splits";
                const std::uint64_t dev_m3_1_cold = sat_sub(ev.est_q4_gpu, ev.est_m3_2_gpu);
                if (ev.dev->full_kv_bytes > 0ULL &&
                    ev.dev->env_class == EnvClass::type_c &&
                    ev.dev->paged_expert_bytes > 0ULL &&
                    ev.v_avail > 0ULL &&
                    (ev.v_avail * 100ULL < ev.dev->paged_expert_bytes * 25ULL) &&
                    (dev_m3_1_cold * 100ULL > ev.v_avail * 15ULL) &&
                    (ev.est_m3_2_gpu <= ev.kv_hard) &&
                    (in.host_avail_bytes > 0ULL) &&
                    cold_dtype_geoms_supported(KvB3ColdDtype::q3_ppr, ev.dev->layer_kv_geoms)) {
                    want_opt_m3_2[idx] = true;
                    any_opt_m3_2 = true;
                }
            } else if (ev.q3_k_eligible && ev.est_q3k_gpu <= ev.kv_tight) {
                ev.chosen_cold = KvB3ColdDtype::q3_k;
                ev.why = "gpu_l2_m3_1_q3k_zero_splits";
                const std::uint64_t dev_m3_1_cold = sat_sub(ev.est_q3k_gpu, ev.est_m3_2_gpu);
                if (ev.dev->env_class == EnvClass::type_c &&
                    ev.dev->paged_expert_bytes > 0ULL &&
                    ev.v_avail > 0ULL &&
                    (ev.v_avail * 100ULL < ev.dev->paged_expert_bytes * 25ULL) &&
                    (dev_m3_1_cold * 100ULL > ev.v_avail * 15ULL) &&
                    (ev.est_m3_2_gpu <= ev.kv_hard) &&
                    (in.host_avail_bytes > 0ULL) &&
                    cold_dtype_geoms_supported(KvB3ColdDtype::q3_ppr, ev.dev->layer_kv_geoms)) {
                    want_opt_m3_2[idx] = true;
                    any_opt_m3_2 = true;
                }
            } else if (ev.est_m3_2_gpu <= ev.kv_hard) {
                ev.chosen_cold = KvB3ColdDtype::q3_ppr;
                ev.why = "gpu_l3_m3_2_q3_preserve_expert_vram";
                mandatory_q3_bytes = sat_add(mandatory_q3_bytes, ev.cold_q3);
            } else {
                return make_fail_result(
                    "multi_gpu_vram_insufficient_even_m3_2",
                    "Multi-GPU fail-closed: GPU " + std::to_string(ev.dev->device_index) +
                    " cannot fit even M3-2 hot+summary KV within safe VRAM",
                    can_auto_q8_0 ? "routed_to_paged_tiered" : q8_0_block_reason);
            }
        }

        if (any_opt_m3_2 && eff_q3_cap > 0ULL) {
            if (!in.allow_hetero_per_gpu_cold) {
                // Phase 5a uniform mode: promote only if ALL GPUs support q3_ppr geometry, fit est_m3_2_gpu,
                // and their combined cold_q3 fits cleanly inside eff_q3_cap (zero spill / zero q2 downgrade).
                bool all_ok_uniform = true;
                std::uint64_t all_q3_bytes = 0ULL;
                for (const auto & ev : evals) {
                    if (ev.est_m3_2_gpu > ev.kv_hard ||
                        !cold_dtype_geoms_supported(KvB3ColdDtype::q3_ppr, ev.dev->layer_kv_geoms)) {
                        all_ok_uniform = false;
                        break;
                    }
                    all_q3_bytes = sat_add(all_q3_bytes, ev.cold_q3);
                }
                if (all_ok_uniform && all_q3_bytes <= eff_q3_cap) {
                    for (std::size_t idx = 0; idx < evals.size(); ++idx) {
                        if (want_opt_m3_2[idx]) {
                            evals[idx].chosen_cold = KvB3ColdDtype::q3_ppr;
                            evals[idx].why = "gpu_l3_m3_2_q3_preserve_paged_experts";
                        }
                    }
                }
            } else {
                // Phase 5b hetero mode: promote optional GPUs only within remaining eff_q3_cap above mandatory GPUs.
                std::uint64_t used_q3 = mandatory_q3_bytes;
                for (std::size_t idx = 0; idx < evals.size(); ++idx) {
                    if (want_opt_m3_2[idx] && sat_add(used_q3, evals[idx].cold_q3) <= eff_q3_cap) {
                        evals[idx].chosen_cold = KvB3ColdDtype::q3_ppr;
                        evals[idx].why = "gpu_l3_m3_2_q3_preserve_paged_experts";
                        used_q3 = sat_add(used_q3, evals[idx].cold_q3);
                    }
                }
            }
        }

        // Phase 5a: uniform bottleneck mode when per-GPU heterogeneous cold pool is disabled
        if (!in.allow_hetero_per_gpu_cold) {
            KvB3ColdDtype bottleneck = KvB3ColdDtype::q4_0;
            for (const auto & ev : evals) {
                if (cold_rank(ev.chosen_cold) > cold_rank(bottleneck)) {
                    bottleneck = ev.chosen_cold;
                }
            }
            if (bottleneck == KvB3ColdDtype::q4_0 && !all_q4_eligible) {
                bottleneck = KvB3ColdDtype::q3_ppr;
            }
            if (bottleneck == KvB3ColdDtype::q3_k && !all_q3k_eligible) {
                bottleneck = KvB3ColdDtype::q3_ppr;
            }
            for (auto & ev : evals) {
                ev.chosen_cold = bottleneck;
                ev.why = std::string("phase5a_uniform_") + kv_b3_cold_dtype_name(bottleneck);
            }
        }

        // Iron Rule #2: Global Host RAM joint check across ALL GPUs using Host cold pages!
        std::uint64_t total_host_q3 = 0ULL;
        std::uint64_t total_host_q2 = 0ULL;
        bool any_gpu_cold = false;
        bool any_host_cold = false;
        for (const auto & ev : evals) {
            if (ev.chosen_cold == KvB3ColdDtype::q3_ppr) {
                any_host_cold = true;
                total_host_q3 = sat_add(total_host_q3, ev.cold_q3);
                total_host_q2 = sat_add(total_host_q2, ev.cold_q2);
            } else {
                any_gpu_cold = true;
            }
        }

        if (!any_host_cold) {
            bool all_q4 = true;
            for (const auto & ev : evals) {
                if (ev.chosen_cold != KvB3ColdDtype::q4_0) all_q4 = false;
            }
            return finalize_multi_b2(all_q4
                ? "multi_gpu_regime_a_all_q4_0_zero_splits"
                : "multi_gpu_regime_a_gpu_cold_zero_splits");
        }

        std::vector<KvLayerGeometry> host_cold_geoms;
        std::uint32_t host_cold_layers = 0u;
        std::uint64_t host_cold_f16_kv = 0ULL;
        for (const auto & ev : evals) {
            if (ev.chosen_cold == KvB3ColdDtype::q3_ppr) {
                host_cold_layers += ev.dev->n_kv_layers;
                const std::uint64_t d_f16 = (ev.dev->f16_equiv_kv_bytes > 0ULL) ? ev.dev->f16_equiv_kv_bytes : ev.dev->full_kv_bytes;
                host_cold_f16_kv = sat_add(host_cold_f16_kv, d_f16);
                host_cold_geoms.insert(host_cold_geoms.end(), ev.dev->layer_kv_geoms.begin(), ev.dev->layer_kv_geoms.end());
            }
        }
        const std::optional<std::uint64_t> opt_host_q3 = std::make_optional(host_q3_cap);
        const std::optional<std::uint64_t> opt_host_q2 = std::make_optional(host_q2_cap);
        const auto m_c3_ram = evaluate_cold_candidate(
            KvB3ColdDtype::q3_ppr, opt_host_q3, host_cold_geoms, host_cold_layers, host_cold_f16_kv);
        if (m_c3_ram.feasible && !m_c3_ram.needs_disk_spill) {
            return finalize_multi_b2(any_gpu_cold
                ? "multi_gpu_phase5b_hetero_gpu_and_host_cold"
                : "multi_gpu_regime_b_all_q3_ppr_preserve_vram");
        }
        const auto m_c2_ram = evaluate_cold_candidate(
            KvB3ColdDtype::q2_ppr, opt_host_q2, host_cold_geoms, host_cold_layers, host_cold_f16_kv);
        if (m_c2_ram.feasible && !m_c2_ram.needs_disk_spill) {
            for (auto & ev : evals) {
                if (ev.chosen_cold == KvB3ColdDtype::q3_ppr) {
                    ev.chosen_cold = KvB3ColdDtype::q2_ppr;
                    ev.why = "gpu_host_ram_tight_l4_q2_ppr";
                }
            }
            return finalize_multi_b2(any_gpu_cold
                ? "multi_gpu_phase5b_hetero_host_tight_l4_q2_ppr"
                : "multi_gpu_host_ram_tight_l4_q2_ppr");
        }

        if (in.disk_spill_enabled) {
            const std::optional<std::uint64_t> host_spill_cap =
                (in.host_avail_bytes > 0ULL) ? std::make_optional(host_q2_cap) : std::nullopt;
            const auto sp3 = evaluate_cold_candidate(
                KvB3ColdDtype::q3_ppr, host_spill_cap, host_cold_geoms, host_cold_layers, host_cold_f16_kv);
            if (sp3.feasible) {
                auto r = finalize_multi_b2("multi_gpu_disk_spill_l3_m3_2_q3");
                const std::uint64_t warm_extra = sat_sub(r.est_host_kv_bytes, total_host_q3);
                r.est_host_kv_bytes = sat_add(sp3.host_resident_bytes, warm_extra);
                r.effective_cold_ram_cap_bytes = sp3.cold_ram_cap_bytes;
                r.est_disk_staging_bytes = sp3.staging_bytes;
                r.est_disk_spill_kv_bytes = sp3.disk_spill_bytes;
                r.est_disk_arena_req_bytes = sp3.disk_arena_req_bytes;
                return r;
            }
            const auto sp2 = evaluate_cold_candidate(
                KvB3ColdDtype::q2_ppr, host_spill_cap, host_cold_geoms, host_cold_layers, host_cold_f16_kv);
            if (sp2.feasible) {
                for (auto & ev : evals) {
                    if (ev.chosen_cold == KvB3ColdDtype::q3_ppr) {
                        ev.chosen_cold = KvB3ColdDtype::q2_ppr;
                        ev.why = "gpu_disk_spill_l4_q2_ppr";
                    }
                }
                auto r = finalize_multi_b2("multi_gpu_disk_spill_l4_m3_2_q2");
                const std::uint64_t warm_extra = sat_sub(r.est_host_kv_bytes, total_host_q2);
                r.est_host_kv_bytes = sat_add(sp2.host_resident_bytes, warm_extra);
                r.effective_cold_ram_cap_bytes = sp2.cold_ram_cap_bytes;
                r.est_disk_staging_bytes = sp2.staging_bytes;
                r.est_disk_spill_kv_bytes = sp2.disk_spill_bytes;
                r.est_disk_arena_req_bytes = sp2.disk_arena_req_bytes;
                return r;
            }
            const char * fail_reason = sp2.failed_geometry
                ? "multi_gpu_cold_kv_incompatible_geometry"
                : (sp2.failed_ram_workspace
                       ? "multi_gpu_host_ram_insufficient_for_cold_kv"
                       : "multi_gpu_disk_spill_insufficient_disk_budget");
            return make_fail_result(
                fail_reason,
                sp2.error,
                can_auto_q8_0 ? "routed_to_paged_tiered" : q8_0_block_reason);
        }

        if (m_c2_ram.failed_geometry) {
            return make_fail_result(
                "multi_gpu_cold_kv_incompatible_geometry",
                m_c2_ram.error,
                can_auto_q8_0 ? "routed_to_paged_tiered" : q8_0_block_reason);
        }
        return make_fail_result(
            "multi_gpu_host_ram_insufficient_for_cold_kv",
            "Multi-GPU fail-closed: combined Host cold KV across GPUs exceeds safe Host RAM (set PPR_KV_DISK_DIR or reduce -c)",
            can_auto_q8_0 ? "routed_to_paged_tiered" : q8_0_block_reason);
    }

    // 3. Honor explicit --kv-b3-cold-dtype when paired with --kv-offload-mode auto.
    if (in.explicit_cold_dtype.has_value() && *in.explicit_cold_dtype != KvB3ColdDtype::off) {
        if (!b2_can_run) {
            return make_fail_result(
                "auto_explicit_cold_dtype_ineligible",
                "explicit --kv-b3-cold-dtype cannot run because B2 paged KV is ineligible (check -fa on, n_ctx>=4096, !kv_auto_exact)",
                can_auto_q8_0 ? "skipped_explicit_cold" : q8_0_block_reason);
        }
        const KvB3ColdDtype req = *in.explicit_cold_dtype;
        if (req == KvB3ColdDtype::q4_0) {
            if (!q4_0_eligible) {
                return make_fail_result(
                    "auto_explicit_cold_incompatible_geometry",
                    single_q4_geom_err,
                    can_auto_q8_0 ? "skipped_explicit_cold" : q8_0_block_reason);
            }
            return apply_b2_tier(KvAutoTier::l2_m3_1_q4, req, est_m3_1_gpu, 0ULL, "auto_explicit_cold_q4_0");
        }
        if (req == KvB3ColdDtype::q3_k) {
            if (!q3_k_eligible_eff) {
                return make_fail_result(
                    "auto_explicit_cold_q3_k_ineligible",
                    "explicit --kv-b3-cold-dtype=q3_k requires n_embd_k_gqa and n_embd_v_gqa divisible by 256 (QK_K)",
                    can_auto_q8_0 ? "skipped_explicit_cold" : q8_0_block_reason);
            }
            return apply_b2_tier(KvAutoTier::l2_m3_1_q3k, req, est_m3_q3k_gpu, 0ULL, "auto_explicit_cold_q3_k");
        }
        const KvAutoTier tier = (req == KvB3ColdDtype::q3_ppr) ? KvAutoTier::l3_m3_2_q3 : KvAutoTier::l4_m3_2_q2;
        const std::uint64_t gpu_b = (in.env_class == EnvClass::cpu_fallback) ? 0ULL : est_m3_2_gpu;
        // P2-1: Reserve explicit Warm Cache using exact effective pages & resolved dtype BEFORE
        // budgeting cold-page Host RAM / UMA ceiling so cold pages cannot starve or breach the hard cap.
        std::uint64_t exp_warm_gpu_b = 0ULL;
        std::uint64_t exp_warm_host_b = 0ULL;
        EffectiveWarmPagesResult exp_wres{};
        if (in.explicit_warm_pages.has_value()) {
            const bool sparse_eff = in.explicit_sparse.value_or(true);
            exp_wres = resolve_effective_warm_pages(
                *in.explicit_warm_pages,
                in.explicit_warm_lag1.value_or(false),
                sparse_eff,
                total_pages,
                topk_pages,
                sink_pages);
            const KvB3WarmDtype eff_wdtype = resolve_kv_b3_warm_dtype(
                in.requested_warm_dtype, in.warm_quant_ext_supported, in.warm_q8_0_eligible);
            if (exp_wres.lag1_enabled) {
                exp_warm_gpu_b = est_warm_bytes_for(
                    f16_kv, q8_0_kv_bytes, in.n_kv_layers, in.layer_kv_geoms, req, eff_wdtype, exp_wres.effective_pages);
            } else if (exp_wres.effective_pages > 0u) {
                exp_warm_host_b = est_host_warm_bytes_for(exp_wres.effective_pages);
            }
        }
        std::optional<std::uint64_t> max_host_ram;
        if (in.env_class == EnvClass::type_b) {
            if (in.authorized_pool_cap_d_bytes.has_value() || in.live_free_pre_kv_bytes > 0ULL) {
                const std::uint64_t uma_hard = uma_hard_cap_for(
                    v_avail, in.authorized_pool_cap_d_bytes.has_value());
                const std::uint64_t pre_cold_uma = sat_add(sat_add(est_m3_2_gpu, exp_warm_gpu_b), exp_warm_host_b);
                if (pre_cold_uma > uma_hard) {
                    const std::uint64_t deficit_b = pre_cold_uma - uma_hard;
                    return make_fail_result(
                        exp_warm_gpu_b > 0ULL || exp_warm_host_b > 0ULL
                            ? "explicit_warm_exceeds_uma_hard_cap"
                            : "auto_explicit_cold_insufficient_uma_ram",
                        "Explicit M3-2 hot+summary+warm KV (" + std::to_string((pre_cold_uma + kMiB - 1ULL) / kMiB) +
                        " MiB; warm_eff_pages=" + std::to_string(exp_wres.effective_pages) +
                        ", min_lag1_pages=" + std::to_string(exp_wres.min_lag1_pages) +
                        ") exceeds safe UMA ceiling (" + std::to_string(uma_hard / kMiB) + " MiB) by " +
                        std::to_string((deficit_b + kMiB - 1ULL) / kMiB) + " MiB",
                        can_auto_q8_0 ? "skipped_explicit_cold" : q8_0_block_reason);
                }
                max_host_ram = uma_hard - pre_cold_uma;
            }
        } else if (in.env_class == EnvClass::cpu_fallback) {
            if (in.host_avail_bytes > 0ULL) {
                const std::uint64_t cpu_hard = (in.host_avail_bytes * 80ULL) / 100ULL;
                const std::uint64_t pre_cold_cpu = sat_add(est_m3_2_gpu, exp_warm_host_b);
                if (pre_cold_cpu > cpu_hard) {
                    return make_fail_result(
                        exp_warm_host_b > 0ULL ? "explicit_warm_exceeds_host_hard_cap" : "auto_explicit_cold_insufficient_host_ram",
                        "Explicit M3-2 hot+summary+warm KV exceeds safe CPU host RAM ceiling",
                        can_auto_q8_0 ? "skipped_explicit_cold" : q8_0_block_reason);
                }
                max_host_ram = cpu_hard - pre_cold_cpu;
            }
        } else {
            if (in.authorized_pool_cap_d_bytes.has_value() || in.live_free_pre_kv_bytes > 0ULL) {
                std::uint64_t e_floor_ex = 0ULL;
                if (is_moe_paged) {
                    const std::uint64_t want_f = std::clamp<std::uint64_t>(
                        (in.paged_expert_bytes * 35ULL) / 100ULL, 512ULL * kMiB, 2ULL * kGiB);
                    e_floor_ex = std::min<std::uint64_t>(in.paged_expert_bytes, std::min<std::uint64_t>(want_f, v_avail / 2ULL));
                }
                const std::uint64_t kv_hard_ex = std::min<std::uint64_t>((v_avail * 85ULL) / 100ULL, sat_sub(v_avail, e_floor_ex));
                const std::uint64_t pre_cold_vram = sat_add(est_m3_2_gpu, exp_warm_gpu_b);
                if (pre_cold_vram > kv_hard_ex) {
                    const std::uint64_t deficit_b = pre_cold_vram - kv_hard_ex;
                    return make_fail_result(
                        exp_warm_gpu_b > 0ULL ? "explicit_warm_exceeds_vram_hard_cap" : "auto_explicit_cold_insufficient_vram",
                        "Explicit M3-2 hot+summary+warm KV (" + std::to_string((pre_cold_vram + kMiB - 1ULL) / kMiB) +
                        " MiB; warm_eff_pages=" + std::to_string(exp_wres.effective_pages) +
                        ", min_lag1_pages=" + std::to_string(exp_wres.min_lag1_pages) +
                        ") exceeds safe GPU VRAM ceiling (" + std::to_string(kv_hard_ex / kMiB) + " MiB) by " +
                        std::to_string((deficit_b + kMiB - 1ULL) / kMiB) + " MiB",
                        can_auto_q8_0 ? "skipped_explicit_cold" : q8_0_block_reason);
                }
            }
            if (in.host_avail_bytes > 0ULL) {
                const std::uint64_t host_lim = (in.host_avail_bytes * 75ULL) / 100ULL;
                if (exp_warm_host_b > host_lim) {
                    return make_fail_result(
                        "explicit_warm_exceeds_host_hard_cap",
                        "Explicit M3-2 host warm KV exceeds safe Host RAM ceiling",
                        can_auto_q8_0 ? "skipped_explicit_cold" : q8_0_block_reason);
                }
                max_host_ram = host_lim - exp_warm_host_b;
            }
        }
        const auto cand = evaluate_cold_candidate(req, max_host_ram, in.layer_kv_geoms, in.n_kv_layers, f16_kv);
        if (!cand.feasible) {
            const char * fail_reason = cand.failed_geometry
                ? "auto_explicit_cold_incompatible_geometry"
                : (cand.failed_ram_workspace
                       ? (in.env_class == EnvClass::type_b
                              ? "auto_explicit_cold_insufficient_uma_ram"
                              : "auto_explicit_cold_insufficient_host_ram")
                       : "auto_explicit_cold_insufficient_disk_budget");
            return make_fail_result(
                fail_reason,
                cand.error,
                can_auto_q8_0 ? "skipped_explicit_cold" : q8_0_block_reason);
        }
        const std::uint64_t host_b = (in.env_class == EnvClass::cpu_fallback)
            ? sat_add(est_m3_2_gpu, cand.host_resident_bytes)
            : cand.host_resident_bytes;
        return apply_b2_tier(tier, req, gpu_b, host_b,
                             std::string("auto_explicit_cold_") + kv_b3_cold_dtype_name(req) +
                             (cand.needs_disk_spill ? "_disk_spill" : ""),
                             cand.disk_spill_bytes, cand.disk_arena_req_bytes,
                             cand.cold_ram_cap_bytes, cand.staging_bytes);
    }

    // 4. Branch by hardware memory-domain class.
    if (in.env_class == EnvClass::cpu_fallback) {
        const std::uint64_t cpu_comfort_total = (in.host_avail_bytes * 35ULL) / 100ULL;
        const std::uint64_t cpu_tight_total   = (in.host_avail_bytes * 65ULL) / 100ULL;
        const std::uint64_t cpu_hard_total    = (in.host_avail_bytes * 80ULL) / 100ULL;
        if (in.host_avail_bytes > 0ULL && in.recurrent_ssm_est_bytes > cpu_hard_total) {
            return make_fail_result(
                "cpu_fixed_non_full_state_exceeds_host_ram",
                "CPU fixed non-full-attention state exceeds safe host RAM ceiling",
                can_auto_q8_0 ? "blocked_fixed_state_over_ram" : q8_0_block_reason);
        }
        const std::uint64_t cpu_comfort = sat_sub(cpu_comfort_total, in.recurrent_ssm_est_bytes);
        const std::uint64_t cpu_tight   = sat_sub(cpu_tight_total, in.recurrent_ssm_est_bytes);
        const std::uint64_t cpu_hard    = sat_sub(cpu_hard_total, in.recurrent_ssm_est_bytes);
        res.kv_comfort_bytes = cpu_comfort;
        res.kv_tight_bytes = cpu_tight;

        if (in.full_kv_bytes <= cpu_comfort) {
            return make_exact_result(false, 0ULL, in.full_kv_bytes, "cpu_fits_comfort_l0", "not_needed_f16_fits_comfort");
        }
        if (in.speculative_enabled) {
            if (can_auto_q8_0 && q8_0_kv_bytes <= cpu_tight) {
                return make_exact_result(true, 0ULL, q8_0_kv_bytes,
                                         "cpu_spec_exact_auto_q8_0", "auto_q8_0_spec_ram_pressure");
            }
            if (in.full_kv_bytes <= cpu_tight) {
                return make_exact_result(false, 0ULL, in.full_kv_bytes,
                                         "cpu_spec_exact_f16_tight",
                                         can_auto_q8_0 ? "q8_0_not_needed" : q8_0_block_reason);
            }
            return make_fail_result(
                "cpu_spec_exact_infeasible",
                "Speculative decoding requires Exact KV (B2/M3 paged KV is incompatible), and KV exceeds safe Host RAM. "
                "Try reducing -c, passing explicit -ctk q4_0 -ctv q4_0, or disabling speculative decoding to allow Paged Tiered KV.",
                can_auto_q8_0 ? "q8_0_exceeds_cpu_tight" : q8_0_block_reason);
        }
        if (can_auto_q8_0 && q8_0_kv_bytes <= cpu_comfort) {
            return make_exact_result(true, 0ULL, q8_0_kv_bytes,
                                     "cpu_exact_auto_q8_0_comfort", "auto_q8_0_fits_comfort_exact");
        }
        if (b2_can_run) {
            bool cpu_m3_2_geom_failed = false;
            std::string cpu_m3_2_geom_error;
            if (q4_0_eligible && est_m3_1_gpu <= cpu_tight) {
                return apply_b2_tier(KvAutoTier::l2_m3_1_q4, KvB3ColdDtype::q4_0, 0ULL, est_m3_1_gpu, "cpu_tight_ram_l2_m3_1_q4");
            }
            if (q3_k_eligible_eff && est_m3_q3k_gpu <= cpu_tight) {
                return apply_b2_tier(KvAutoTier::l2_m3_1_q3k, KvB3ColdDtype::q3_k, 0ULL, est_m3_q3k_gpu, "cpu_tight_ram_l2_m3_1_q3k");
            }
            if (est_m3_2_gpu <= cpu_tight) {
                const std::optional<std::uint64_t> cpu_rem_q3 = std::make_optional(cpu_tight - est_m3_2_gpu);
                const auto c3 = evaluate_cold_candidate(KvB3ColdDtype::q3_ppr, cpu_rem_q3, in.layer_kv_geoms, in.n_kv_layers, f16_kv);
                if (c3.feasible && !c3.needs_disk_spill) {
                    return apply_b2_tier(KvAutoTier::l3_m3_2_q3, KvB3ColdDtype::q3_ppr, 0ULL,
                                         sat_add(est_m3_2_gpu, c3.host_resident_bytes), "cpu_tight_ram_l3_m3_2_q3");
                }
                if (c3.failed_geometry) {
                    cpu_m3_2_geom_failed = true;
                    cpu_m3_2_geom_error = c3.error;
                }
            }
            if (est_m3_2_gpu <= cpu_hard) {
                const std::optional<std::uint64_t> cpu_rem_q2 = std::make_optional(cpu_hard - est_m3_2_gpu);
                const auto c2 = evaluate_cold_candidate(KvB3ColdDtype::q2_ppr, cpu_rem_q2, in.layer_kv_geoms, in.n_kv_layers, f16_kv);
                if (c2.feasible && !c2.needs_disk_spill) {
                    return apply_b2_tier(KvAutoTier::l4_m3_2_q2, KvB3ColdDtype::q2_ppr, 0ULL,
                                         sat_add(est_m3_2_gpu, c2.host_resident_bytes), "cpu_extreme_ram_l4_m3_2_q2");
                }
                if (c2.failed_geometry) {
                    cpu_m3_2_geom_failed = true;
                    cpu_m3_2_geom_error = c2.error;
                }
            }
            if (in.disk_spill_enabled && est_m3_2_gpu <= cpu_tight) {
                const std::optional<std::uint64_t> cpu_rem = std::make_optional(cpu_tight - est_m3_2_gpu);
                const auto sp3 = evaluate_cold_candidate(KvB3ColdDtype::q3_ppr, cpu_rem, in.layer_kv_geoms, in.n_kv_layers, f16_kv);
                if (sp3.feasible) {
                    return apply_b2_tier(KvAutoTier::l3_m3_2_q3, KvB3ColdDtype::q3_ppr, 0ULL,
                                         sat_add(est_m3_2_gpu, sp3.host_resident_bytes), "cpu_disk_spill_l3_m3_2_q3",
                                         sp3.disk_spill_bytes, sp3.disk_arena_req_bytes,
                                         sp3.cold_ram_cap_bytes, sp3.staging_bytes);
                }
                const auto sp2 = evaluate_cold_candidate(KvB3ColdDtype::q2_ppr, cpu_rem, in.layer_kv_geoms, in.n_kv_layers, f16_kv);
                if (sp2.feasible) {
                    return apply_b2_tier(KvAutoTier::l4_m3_2_q2, KvB3ColdDtype::q2_ppr, 0ULL,
                                         sat_add(est_m3_2_gpu, sp2.host_resident_bytes), "cpu_disk_spill_l4_m3_2_q2",
                                         sp2.disk_spill_bytes, sp2.disk_arena_req_bytes,
                                         sp2.cold_ram_cap_bytes, sp2.staging_bytes);
                }
                if (sp2.failed_geometry) {
                    // A1: Incompatible geometry is NOT a disk-budget shortfall; allow fallback to exact Q8_0 / L0.
                    cpu_m3_2_geom_failed = true;
                    cpu_m3_2_geom_error = sp2.error;
                } else {
                    return make_fail_result(
                        sp2.failed_ram_workspace
                            ? "cpu_insufficient_host_ram"
                            : "cpu_disk_spill_insufficient_disk_budget",
                        sp2.error,
                        can_auto_q8_0 ? "routed_to_paged_tiered" : q8_0_block_reason);
                }
            }
            if (cpu_m3_2_geom_failed) {
                if (can_auto_q8_0 && q8_0_kv_bytes <= cpu_tight) {
                    return make_exact_result(true, 0ULL, q8_0_kv_bytes,
                                             "cpu_m3_2_geom_fallback_auto_q8_0_tight", "auto_q8_0_m3_2_geom_fallback");
                }
                if (in.full_kv_bytes <= cpu_tight) {
                    return make_exact_result(false, 0ULL, in.full_kv_bytes, "cpu_m3_2_geom_fallback_tight_l0",
                                             can_auto_q8_0 ? "q8_0_exceeds_tight_cap" : q8_0_block_reason);
                }
                return make_fail_result("cpu_cold_kv_incompatible_geometry",
                                        cpu_m3_2_geom_error,
                                        can_auto_q8_0 ? "q8_0_exceeds_cpu_tight" : q8_0_block_reason);
            }
        }
        if (can_auto_q8_0 && q8_0_kv_bytes <= cpu_tight) {
            return make_exact_result(true, 0ULL, q8_0_kv_bytes,
                                     "cpu_b2_ineligible_auto_q8_0_tight", "auto_q8_0_b2_ineligible_fits_tight");
        }
        if (in.full_kv_bytes <= cpu_tight) {
            return make_exact_result(false, 0ULL, in.full_kv_bytes, "cpu_b2_ineligible_fits_tight_l0",
                                     can_auto_q8_0 ? "q8_0_exceeds_tight_cap" : q8_0_block_reason);
        }
        return make_fail_result("cpu_insufficient_host_ram",
                                "CPU KV auto planner fail-closed: KV exceeds safe host RAM",
                                can_auto_q8_0 ? "q8_0_exceeds_cpu_tight" : q8_0_block_reason);
    }

    if (in.env_class == EnvClass::type_b) {
        // Type B UMA: GPU and CPU share ONE physical RAM pool.
        // Single-application contract: consume authorized pool_cap_D ONCE when supplied by planner.
        const std::uint64_t u_avail = v_avail;
        const std::uint64_t uma_comfort = is_moe_paged ? ((u_avail * 30ULL) / 100ULL) : ((u_avail * 50ULL) / 100ULL);
        const std::uint64_t uma_tight   = is_moe_paged ? ((u_avail * 55ULL) / 100ULL) : ((u_avail * 75ULL) / 100ULL);
        const std::uint64_t uma_hard    = uma_hard_cap_for(u_avail, in.authorized_pool_cap_d_bytes.has_value());
        res.kv_comfort_bytes = uma_comfort;
        res.kv_tight_bytes = uma_tight;

        if (in.full_kv_bytes <= uma_comfort) {
            return make_exact_result(false, in.full_kv_bytes, 0ULL, "uma_fits_comfort_l0", "not_needed_f16_fits_comfort");
        }
        if (in.speculative_enabled) {
            // Speculative decoding on UMA -> lock into Exact Elastic KV (F16 or finite auto q8_0).
            if (can_auto_q8_0 && q8_0_kv_bytes <= uma_hard && (is_moe_paged || in.full_kv_bytes > uma_tight)) {
                return make_exact_result(true, q8_0_kv_bytes, 0ULL,
                                         "uma_spec_exact_elastic_auto_q8_0", "auto_q8_0_spec_vram_pressure");
            }
            // Explicit quantized KV (e.g. -ctk q8_0 -ctv q8_0 / q4_0)
            // shares the same uma_hard admission ceiling as auto q8_0; F16/BF16 stays conservative at uma_tight.
            const std::uint64_t uma_spec_cap = in.current_kv_is_fp16_or_bf16 ? uma_tight : uma_hard;
            if (in.full_kv_bytes <= uma_spec_cap) {
                return make_exact_result(false, in.full_kv_bytes, 0ULL,
                                         in.current_kv_is_fp16_or_bf16
                                             ? "uma_spec_exact_elastic_f16"
                                             : "uma_spec_exact_elastic_explicit_quant",
                                         can_auto_q8_0 ? "not_needed_dense_f16_fits_tight" : q8_0_block_reason);
            }
            return make_fail_result(
                "uma_spec_exact_infeasible",
                "Speculative decoding requires Exact Elastic KV (B2/M3 paged KV is incompatible), and even with auto q8_0 "
                "KV exceeds safe unified RAM. Try reducing -c, passing explicit -ctk q4_0 -ctv q4_0, or disabling speculative decoding to allow Paged Tiered KV.",
                can_auto_q8_0 ? "q8_0_exceeds_uma_hard_cap" : q8_0_block_reason);
        }
        if (can_auto_q8_0 && q8_0_kv_bytes <= uma_comfort) {
            // Sweet spot: Q8_0 fits comfortably inside unified RAM -> keep 100% exact attention + Elastic tail!
            return make_exact_result(true, q8_0_kv_bytes, 0ULL,
                                     "uma_exact_elastic_auto_q8_0_comfort", "auto_q8_0_fits_comfort_exact");
        }
        if (!b2_can_run) {
            if (can_auto_q8_0 && q8_0_kv_bytes <= uma_tight) {
                return make_exact_result(true, q8_0_kv_bytes, 0ULL,
                                         "uma_b2_ineligible_auto_q8_0_tight", "auto_q8_0_b2_ineligible_fits_tight");
            }
            if (in.full_kv_bytes <= uma_tight) {
                return make_exact_result(false, in.full_kv_bytes, 0ULL,
                                         exact_only ? "uma_exact_fits_tight_l0" : "uma_b2_ineligible_fits_tight_l0",
                                         can_auto_q8_0 ? "q8_0_exceeds_tight_cap" : q8_0_block_reason);
            }
            return make_fail_result(
                "uma_b2_ineligible_shortfall",
                "UMA KV auto planner fail-closed: KV exceeds safe unified RAM and B2/M3 is ineligible (try -fa on, -np 1, or -ctk q8_0)",
                can_auto_q8_0 ? "q8_0_exceeds_uma_tight" : q8_0_block_reason);
        }
        if (q4_0_eligible && est_m3_1_gpu <= uma_tight) {
            return apply_b2_tier(KvAutoTier::l2_m3_1_q4, KvB3ColdDtype::q4_0, est_m3_1_gpu, 0ULL,
                                 "uma_sweetspot_l2_m3_1_q4_zero_splits");
        }
        if (q3_k_eligible_eff && est_m3_q3k_gpu <= uma_tight) {
            return apply_b2_tier(KvAutoTier::l2_m3_1_q3k, KvB3ColdDtype::q3_k, est_m3_q3k_gpu, 0ULL,
                                 "uma_sweetspot_l2_m3_1_q3k_zero_splits");
        }
        bool uma_m3_2_geom_failed = false;
        std::string uma_m3_2_geom_error;
        if (est_m3_2_gpu <= uma_tight) {
            const std::optional<std::uint64_t> uma_rem_q3 = std::make_optional(uma_tight - est_m3_2_gpu);
            const auto c3 = evaluate_cold_candidate(KvB3ColdDtype::q3_ppr, uma_rem_q3, in.layer_kv_geoms, in.n_kv_layers, f16_kv);
            if (c3.feasible && !c3.needs_disk_spill) {
                return apply_b2_tier(KvAutoTier::l3_m3_2_q3, KvB3ColdDtype::q3_ppr, est_m3_2_gpu, c3.host_resident_bytes,
                                     "uma_tight_l3_m3_2_q3");
            }
            if (c3.failed_geometry) {
                uma_m3_2_geom_failed = true;
                uma_m3_2_geom_error = c3.error;
            }
        }
        if (est_m3_2_gpu <= uma_hard) {
            const std::optional<std::uint64_t> uma_rem_q2 = std::make_optional(uma_hard - est_m3_2_gpu);
            const auto c2 = evaluate_cold_candidate(KvB3ColdDtype::q2_ppr, uma_rem_q2, in.layer_kv_geoms, in.n_kv_layers, f16_kv);
            if (c2.feasible && !c2.needs_disk_spill) {
                return apply_b2_tier(KvAutoTier::l4_m3_2_q2, KvB3ColdDtype::q2_ppr, est_m3_2_gpu, c2.host_resident_bytes,
                                     "uma_extreme_l4_m3_2_q2");
            }
            if (c2.failed_geometry) {
                uma_m3_2_geom_failed = true;
                uma_m3_2_geom_error = c2.error;
            }
        }
        if (in.disk_spill_enabled && est_m3_2_gpu <= uma_tight) {
            // Disk-backed UMA cold pool caps resident cold pages in unified RAM to the tight
            // budget remainder (explicitly optional so 0 remaining is never treated as unknown).
            const std::optional<std::uint64_t> uma_rem = std::make_optional(uma_tight - est_m3_2_gpu);
            const auto sp3 = evaluate_cold_candidate(KvB3ColdDtype::q3_ppr, uma_rem, in.layer_kv_geoms, in.n_kv_layers, f16_kv);
            if (sp3.feasible) {
                return apply_b2_tier(KvAutoTier::l3_m3_2_q3, KvB3ColdDtype::q3_ppr, est_m3_2_gpu,
                                     sp3.host_resident_bytes, "uma_disk_spill_l3_m3_2_q3",
                                     sp3.disk_spill_bytes, sp3.disk_arena_req_bytes,
                                     sp3.cold_ram_cap_bytes, sp3.staging_bytes);
            }
            const auto sp2 = evaluate_cold_candidate(KvB3ColdDtype::q2_ppr, uma_rem, in.layer_kv_geoms, in.n_kv_layers, f16_kv);
            if (sp2.feasible) {
                return apply_b2_tier(KvAutoTier::l4_m3_2_q2, KvB3ColdDtype::q2_ppr, est_m3_2_gpu,
                                     sp2.host_resident_bytes, "uma_disk_spill_l4_m3_2_q2",
                                     sp2.disk_spill_bytes, sp2.disk_arena_req_bytes,
                                     sp2.cold_ram_cap_bytes, sp2.staging_bytes);
            }
            if (sp2.failed_geometry) {
                uma_m3_2_geom_failed = true;
                uma_m3_2_geom_error = sp2.error;
            } else {
                return make_fail_result(
                    sp2.failed_ram_workspace
                        ? "uma_insufficient_unified_ram"
                        : "uma_disk_spill_insufficient_disk_budget",
                    sp2.error,
                    can_auto_q8_0 ? "routed_to_paged_tiered" : q8_0_block_reason);
            }
        }
        if (uma_m3_2_geom_failed) {
            if (can_auto_q8_0 && q8_0_kv_bytes <= uma_tight) {
                return make_exact_result(true, q8_0_kv_bytes, 0ULL,
                                         "uma_m3_geom_fallback_auto_q8_0_tight", "auto_q8_0_m3_geom_fallback");
            }
            if (in.full_kv_bytes <= uma_tight) {
                return make_exact_result(false, in.full_kv_bytes, 0ULL, "uma_m3_geom_fallback_tight_l0",
                                         can_auto_q8_0 ? "q8_0_exceeds_tight_cap" : q8_0_block_reason);
            }
            return make_fail_result(
                "uma_cold_kv_incompatible_geometry",
                uma_m3_2_geom_error,
                can_auto_q8_0 ? "routed_to_paged_tiered" : q8_0_block_reason);
        }
        return make_fail_result(
            "uma_insufficient_unified_ram",
            "UMA KV auto planner fail-closed: even M3-2 q2_ppr exceeds safe unified RAM (set PPR_KV_DISK_DIR or reduce -c)",
            can_auto_q8_0 ? "routed_to_paged_tiered" : q8_0_block_reason);
    }

    // Discrete GPU: Type C (VRAM-constrained / paged MoE) or Type A (large VRAM / full resident).
    std::uint64_t e_floor = 0ULL;
    if (is_moe_paged) {
        const std::uint64_t want_floor = std::clamp<std::uint64_t>(
            (in.paged_expert_bytes * 35ULL) / 100ULL, 512ULL * kMiB, 2ULL * kGiB);
        e_floor = std::min<std::uint64_t>(in.paged_expert_bytes, std::min<std::uint64_t>(want_floor, v_avail / 2ULL));
    }
    const std::uint64_t kv_comfort = is_moe_paged ? ((v_avail * 25ULL) / 100ULL) : ((v_avail * 65ULL) / 100ULL);
    const std::uint64_t kv_tight_ratio = is_moe_paged ? ((v_avail * 45ULL) / 100ULL) : ((v_avail * 85ULL) / 100ULL);
    const std::uint64_t kv_tight = std::min<std::uint64_t>(kv_tight_ratio, sat_sub(v_avail, e_floor));
    const std::uint64_t kv_hard  = std::min<std::uint64_t>((v_avail * 85ULL) / 100ULL, sat_sub(v_avail, e_floor));
    res.kv_comfort_bytes = kv_comfort;
    res.kv_tight_bytes = kv_tight;

    if (in.full_kv_bytes <= kv_comfort) {
        return make_exact_result(false, in.full_kv_bytes, 0ULL,
                                 is_moe_paged ? "dgpu_moe_fits_comfort_l0" : "dgpu_dense_fits_comfort_l0",
                                 "not_needed_f16_fits_comfort");
    }

    if (in.speculative_enabled) {
        // Speculative decoding on dGPU -> lock into Exact Elastic KV (F16 or finite auto q8_0; never B2/M3).
        if (can_auto_q8_0 && q8_0_kv_bytes <= kv_hard && (is_moe_paged || in.full_kv_bytes > kv_tight)) {
            return make_exact_result(true, q8_0_kv_bytes, 0ULL,
                                     "dgpu_spec_exact_elastic_auto_q8_0", "auto_q8_0_spec_vram_pressure");
        }
        if (in.full_kv_bytes <= kv_hard) {
            return make_exact_result(false, in.full_kv_bytes, 0ULL,
                                     "dgpu_spec_exact_elastic_f16",
                                     can_auto_q8_0 ? "not_needed_dense_f16_fits_tight" : q8_0_block_reason);
        }
        return make_fail_result(
            "dgpu_spec_exact_infeasible",
            "Speculative decoding requires Exact Elastic KV (B2/M3 paged KV is incompatible), and even with auto q8_0 "
            "KV exceeds safe GPU VRAM. Try reducing -c, passing explicit -ctk q4_0 -ctv q4_0, or disabling speculative decoding to allow Paged Tiered KV (M3-1/M3-2).",
            can_auto_q8_0 ? "q8_0_exceeds_vram_hard_cap" : q8_0_block_reason);
    }

    // Non-speculative sweet spot: if auto q8_0 fits comfortably inside VRAM, prefer Exact Elastic Q8_0 over lossy sparse B2/M3!
    if (can_auto_q8_0 && q8_0_kv_bytes <= kv_comfort) {
        return make_exact_result(true, q8_0_kv_bytes, 0ULL,
                                 "dgpu_exact_elastic_auto_q8_0_comfort", "auto_q8_0_fits_comfort_exact");
    }

    if (!b2_can_run) {
        if (can_auto_q8_0 && q8_0_kv_bytes <= kv_tight) {
            return make_exact_result(true, q8_0_kv_bytes, 0ULL,
                                     "dgpu_b2_ineligible_auto_q8_0_tight", "auto_q8_0_b2_ineligible_fits_tight");
        }
        if (in.full_kv_bytes <= kv_tight) {
            return make_exact_result(false, in.full_kv_bytes, 0ULL,
                                     exact_only ? "dgpu_exact_fits_tight_l0" : "dgpu_b2_ineligible_fits_tight_l0",
                                     can_auto_q8_0 ? "q8_0_exceeds_tight_cap" : q8_0_block_reason);
        }
        if (in.b1_eligible) {
            return make_b1_result(
                std::min(in.full_kv_bytes, kv_tight),
                sat_sub(in.full_kv_bytes, kv_tight),
                exact_only ? "dgpu_exact_fallback_b1_hybrid" : "dgpu_b2_ineligible_fallback_b1_hybrid",
                can_auto_q8_0 ? "q8_0_exceeds_tight_cap" : q8_0_block_reason);
        }
        return make_fail_result(
            "dgpu_b2_b1_both_ineligible",
            "Discrete GPU KV auto planner fail-closed: KV exceeds safe VRAM and neither B2 nor B1 is eligible",
            can_auto_q8_0 ? "q8_0_exceeds_tight_cap" : q8_0_block_reason);
    }

    // v0.6.7 (Candidate 3): On VRAM-constrained discrete GPU (type_c) running heavily paged MoE
    // (< 25% estimated expert VRAM residency), keeping cold KV on GPU (L2 M3-1 Q4_0/Q3_K) when cold KV
    // alone consumes > 15% of v_avail severely starves expert VRAM slots (e.g., GLM-4.5-Air 53K:
    // 2.95 GiB L2 M3-1 halved expert slots 881 -> 491 and regressed decode 213 -> 295 ms/tok).
    // Prefer Host-RAM L3 M3-2 q3_ppr whenever it fits cleanly in Host RAM without disk spill.
    const std::uint64_t host_q3_cap = (in.host_avail_bytes * 60ULL) / 100ULL;
    const std::uint64_t host_q2_cap = (in.host_avail_bytes * 75ULL) / 100ULL;
    const std::uint64_t l2_target_gpu = q4_0_eligible
        ? est_m3_1_gpu
        : (q3_k_eligible_eff ? est_m3_q3k_gpu : est_m3_1_gpu);
    const std::uint64_t m3_1_cold_vram = sat_sub(l2_target_gpu, est_m3_2_gpu);
    const bool prefer_m3_2_for_paged_experts =
        is_moe_paged &&
        in.env_class == EnvClass::type_c &&
        (in.host_avail_bytes > 0ULL) &&
        (v_avail > 0ULL) &&
        (v_avail * 100ULL < in.paged_expert_bytes * 25ULL) &&
        (m3_1_cold_vram * 100ULL > v_avail * 15ULL) &&
        (est_m3_2_gpu <= kv_hard);
    if (prefer_m3_2_for_paged_experts) {
        const auto c3_pref = evaluate_cold_candidate(
            KvB3ColdDtype::q3_ppr, std::make_optional(host_q3_cap), in.layer_kv_geoms, in.n_kv_layers, f16_kv);
        if (c3_pref.feasible && !c3_pref.needs_disk_spill) {
            return apply_b2_tier(KvAutoTier::l3_m3_2_q3, KvB3ColdDtype::q3_ppr, est_m3_2_gpu,
                                 c3_pref.host_resident_bytes, "dgpu_l3_m3_2_q3_preserve_paged_experts");
        }
    }

    // L2: M3-1 GPU Q4_0 / Q3_K + Q8_0 summaries (preferred compressed tiers: pure GPU zero splits)
    if (q4_0_eligible && est_m3_1_gpu <= kv_tight) {
        return apply_b2_tier(KvAutoTier::l2_m3_1_q4, KvB3ColdDtype::q4_0, est_m3_1_gpu, 0ULL,
                             "dgpu_l2_m3_1_q4_zero_splits");
    }
    if (q3_k_eligible_eff && est_m3_q3k_gpu <= kv_tight) {
        return apply_b2_tier(KvAutoTier::l2_m3_1_q3k, KvB3ColdDtype::q3_k, est_m3_q3k_gpu, 0ULL,
                             "dgpu_l2_m3_1_q3k_zero_splits");
    }

    // L3 / L4: M3-2 Host 3-bit / 2-bit K/V (0 GPU cold VRAM) + Q8_0 summaries

    bool dgpu_m3_2_geom_failed = false;
    std::string dgpu_m3_2_geom_error;
    if (est_m3_2_gpu <= kv_hard) {
        const auto c3 = evaluate_cold_candidate(
            KvB3ColdDtype::q3_ppr, std::make_optional(host_q3_cap), in.layer_kv_geoms, in.n_kv_layers, f16_kv);
        if (c3.feasible && !c3.needs_disk_spill) {
            return apply_b2_tier(KvAutoTier::l3_m3_2_q3, KvB3ColdDtype::q3_ppr, est_m3_2_gpu, c3.host_resident_bytes,
                                 "dgpu_l3_m3_2_q3_preserve_expert_vram");
        }
        const auto c2 = evaluate_cold_candidate(
            KvB3ColdDtype::q2_ppr, std::make_optional(host_q2_cap), in.layer_kv_geoms, in.n_kv_layers, f16_kv);
        if (c2.feasible && !c2.needs_disk_spill) {
            return apply_b2_tier(KvAutoTier::l4_m3_2_q2, KvB3ColdDtype::q2_ppr, est_m3_2_gpu, c2.host_resident_bytes,
                                 "dgpu_host_ram_tight_l4_m3_2_q2");
        }
        if (c2.failed_geometry) {
            dgpu_m3_2_geom_failed = true;
            dgpu_m3_2_geom_error = c2.error;
        }
    }

    // L3 / L4 + disk spill when PPR_KV_DISK_DIR is configured (P1-2 / P1-3: reserve ONLY required
    // resident Host RAM + staging overhead, clamp runtime cold RAM cap, and verify cold disk arena).
    if (in.disk_spill_enabled && est_m3_2_gpu <= kv_hard) {
        const std::optional<std::uint64_t> host_spill_cap =
            (in.host_avail_bytes > 0ULL) ? std::make_optional(host_q2_cap) : std::nullopt;
        const auto sp3 = evaluate_cold_candidate(
            KvB3ColdDtype::q3_ppr, host_spill_cap, in.layer_kv_geoms, in.n_kv_layers, f16_kv);
        if (sp3.feasible) {
            return apply_b2_tier(KvAutoTier::l3_m3_2_q3, KvB3ColdDtype::q3_ppr, est_m3_2_gpu,
                                 sp3.host_resident_bytes, "dgpu_disk_spill_l3_m3_2_q3",
                                 sp3.disk_spill_bytes, sp3.disk_arena_req_bytes,
                                 sp3.cold_ram_cap_bytes, sp3.staging_bytes);
        }
        const auto sp2 = evaluate_cold_candidate(
            KvB3ColdDtype::q2_ppr, host_spill_cap, in.layer_kv_geoms, in.n_kv_layers, f16_kv);
        if (sp2.feasible) {
            return apply_b2_tier(KvAutoTier::l4_m3_2_q2, KvB3ColdDtype::q2_ppr, est_m3_2_gpu,
                                 sp2.host_resident_bytes, "dgpu_disk_spill_l4_m3_2_q2",
                                 sp2.disk_spill_bytes, sp2.disk_arena_req_bytes,
                                 sp2.cold_ram_cap_bytes, sp2.staging_bytes);
        }
        if (sp2.failed_geometry) {
            // A1: Incompatible geometry is NOT a disk-budget shortfall; fall through to B1 exact hybrid.
            dgpu_m3_2_geom_failed = true;
            dgpu_m3_2_geom_error = sp2.error;
        } else {
            return make_fail_result(
                sp2.failed_ram_workspace
                    ? "dgpu_insufficient_vram_and_host_ram"
                    : "dgpu_disk_spill_insufficient_disk_budget",
                sp2.error,
                can_auto_q8_0 ? "routed_to_paged_tiered" : q8_0_block_reason);
        }
    }

    // Last-resort B1 exact hybrid if Host RAM can absorb overflow
    if (in.b1_eligible && in.full_kv_bytes <= sat_add(kv_hard, in.host_avail_bytes)) {
        return make_b1_result(
            std::min(in.full_kv_bytes, kv_hard),
            sat_sub(in.full_kv_bytes, kv_hard),
            dgpu_m3_2_geom_failed ? "dgpu_m3_geom_incompatible_fallback_b1" : "dgpu_m3_ram_shortfall_fallback_b1",
            can_auto_q8_0 ? "routed_to_paged_tiered" : q8_0_block_reason);
    }

    if (dgpu_m3_2_geom_failed) {
        return make_fail_result(
            "dgpu_cold_kv_incompatible_geometry",
            dgpu_m3_2_geom_error,
            can_auto_q8_0 ? "routed_to_paged_tiered" : q8_0_block_reason);
    }
    return make_fail_result(
        "dgpu_insufficient_vram_and_host_ram",
        "Discrete GPU KV auto planner fail-closed: KV exceeds both VRAM and safe Host RAM (set PPR_KV_DISK_DIR or reduce -c)",
        can_auto_q8_0 ? "routed_to_paged_tiered" : q8_0_block_reason);
}

} // namespace ppr
