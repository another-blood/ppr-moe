#include "ppr/spec_adaptive_draft.hpp"
#include "ppr/runtime_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>

namespace ppr {
namespace {

constexpr std::uint32_t kHardMaxDraft = 15U;
constexpr double kAlphaVerify = 0.25;
constexpr double kAlphaAccept = 0.30;

bool eq_ci(const char * a, const char * b) noexcept {
    if (!a || !b) {
        return false;
    }
    while (*a && *b) {
        const char ca = (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a - 'A' + 'a') : *a;
        const char cb = (*b >= 'A' && *b <= 'Z') ? static_cast<char>(*b - 'A' + 'a') : *b;
        if (ca != cb) {
            return false;
        }
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

} // namespace

SpecAdaptiveDraftMode parse_spec_adaptive_draft_env() noexcept {
    const char * v = std::getenv("PPR_SPEC_ADAPTIVE_D");
    if (!v || !*v) {
        return SpecAdaptiveDraftMode::auto_select;
    }
    if (eq_ci(v, "off") || std::strcmp(v, "0") == 0 || eq_ci(v, "false")) {
        return SpecAdaptiveDraftMode::off;
    }
    if (eq_ci(v, "on") || std::strcmp(v, "1") == 0 || eq_ci(v, "true")) {
        return SpecAdaptiveDraftMode::on;
    }
    return SpecAdaptiveDraftMode::auto_select;
}

SpecAdaptiveDraftPolicy parse_spec_adaptive_policy_env() noexcept {
    const char * v = std::getenv("PPR_SPEC_ADAPTIVE_POLICY");
    if (!v || !*v) {
        return SpecAdaptiveDraftPolicy::rel_acc;
    }
    if (eq_ci(v, "legacy_bytes") || eq_ci(v, "legacy") || eq_ci(v, "bytes")) {
        return SpecAdaptiveDraftPolicy::legacy_bytes;
    }
    if (eq_ci(v, "exposed_ratio") || eq_ci(v, "exposed") || eq_ci(v, "ratio")) {
        return SpecAdaptiveDraftPolicy::exposed_ratio;
    }
    return SpecAdaptiveDraftPolicy::rel_acc;
}

SpecSleepMode parse_spec_sleep_mode_env() noexcept {
    const char * v = std::getenv("PPR_SPEC_SLEEP_MODE");
    if (!v || !*v) {
        return SpecSleepMode::auto_select;
    }
    if (eq_ci(v, "off") || std::strcmp(v, "0") == 0 || eq_ci(v, "false")) {
        return SpecSleepMode::off;
    }
    if (eq_ci(v, "on") || std::strcmp(v, "1") == 0 || eq_ci(v, "true")) {
        return SpecSleepMode::on;
    }
    return SpecSleepMode::auto_select;
}

std::uint32_t parse_spec_adaptive_cap_d_env() noexcept {
    const char * v = std::getenv("PPR_SPEC_ADAPTIVE_CAP_D");
    if (!v || !*v) {
        return 0U;
    }
    char * end = nullptr;
    const unsigned long val = std::strtoul(v, &end, 10);
    if (end == v || (end && *end != '\0')) {
        return 0U;
    }
    return static_cast<std::uint32_t>(std::min<unsigned long>(val, kHardMaxDraft));
}

SpecAdaptiveDraftPolicy resolve_spec_adaptive_policy(const ResolvedRuntimeConfig & rt) noexcept {
    if (rt.scattered.spec_adaptive_policy.is_explicit_value()) {
        const char * v = rt.scattered.spec_adaptive_policy.value.c_str();
        if (eq_ci(v, "legacy_bytes") || eq_ci(v, "legacy") || eq_ci(v, "bytes")) {
            return SpecAdaptiveDraftPolicy::legacy_bytes;
        }
        if (eq_ci(v, "exposed_ratio") || eq_ci(v, "exposed") || eq_ci(v, "ratio")) {
            return SpecAdaptiveDraftPolicy::exposed_ratio;
        }
        return SpecAdaptiveDraftPolicy::rel_acc;
    }
    if (rt.scattered.spec_adaptive_policy.is_explicit_auto()) {
        return SpecAdaptiveDraftPolicy::rel_acc;
    }
    return parse_spec_adaptive_policy_env();
}

SpecSleepMode resolve_spec_sleep_mode(const ResolvedRuntimeConfig & rt) noexcept {
    if (rt.scattered.spec_sleep_mode.is_explicit_value()) {
        const char * v = rt.scattered.spec_sleep_mode.value.c_str();
        if (eq_ci(v, "off") || std::strcmp(v, "0") == 0 || eq_ci(v, "false")) {
            return SpecSleepMode::off;
        }
        if (eq_ci(v, "on") || std::strcmp(v, "1") == 0 || eq_ci(v, "true")) {
            return SpecSleepMode::on;
        }
        return SpecSleepMode::auto_select;
    }
    if (rt.scattered.spec_sleep_mode.is_explicit_auto()) {
        return SpecSleepMode::auto_select;
    }
    return parse_spec_sleep_mode_env();
}

std::uint32_t resolve_spec_adaptive_cap_d(const ResolvedRuntimeConfig & rt) noexcept {
    if (rt.scattered.spec_adaptive_cap_d.is_explicit_value()) {
        return std::min<std::uint32_t>(rt.scattered.spec_adaptive_cap_d.value, kHardMaxDraft);
    }
    if (rt.scattered.spec_adaptive_cap_d.is_explicit_auto()) {
        return 0U;
    }
    return parse_spec_adaptive_cap_d_env();
}

bool SpecAdaptiveDraftController::compute_sleep_enabled() const noexcept {
    if (!active_ || cfg_.sleep_mode == SpecSleepMode::off) {
        return false;
    }
    if (cfg_.sleep_mode == SpecSleepMode::on) {
        return true;
    }
    // auto: enable D=0 sleep on paged models where residency < 70% (significant paging cost on misses)
    return cfg_.paged_layers > 0U && effective_residency_ < 0.70;
}

std::uint32_t SpecAdaptiveDraftController::compute_start_d() const noexcept {
    std::uint32_t start_d = cfg_.user_max_d;
    if (cfg_.paged_layers > 0U) {
        if (effective_residency_ < 0.35) {
            start_d = std::min<std::uint32_t>(cfg_.user_max_d, 4U);
        } else if (effective_residency_ < 0.70) {
            start_d = std::min<std::uint32_t>(cfg_.user_max_d, 6U);
        } else {
            start_d = std::min<std::uint32_t>(cfg_.user_max_d, 8U);
        }
    }
    return std::clamp<std::uint32_t>(start_d, cfg_.min_d, std::max<std::uint32_t>(1U, cfg_.user_max_d));
}

SpecAdaptiveDraftController::SlotState & SpecAdaptiveDraftController::ensure_slot(
        std::int32_t slot_id, SpecDrafterBucket bucket) noexcept {
    const std::uint64_t key = make_slot_bucket_key(slot_id, bucket);
    auto it = slots_.find(key);
    if (it == slots_.end()) {
        SlotState st{};
        st.current_d = initial_d_;
        st.sleep_interval = cfg_.sleep_initial_tokens;
        auto res = slots_.emplace(key, st);
        return res.first->second;
    }
    return it->second;
}

void SpecAdaptiveDraftController::configure(const SpecAdaptiveDraftConfig & cfg) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    cfg_ = cfg;
    cfg_.user_max_d = std::min<std::uint32_t>(cfg_.user_max_d, kHardMaxDraft);
    if (cfg_.max_d_cap > 0U) {
        cfg_.user_max_d = std::min<std::uint32_t>(cfg_.user_max_d, std::min<std::uint32_t>(cfg_.max_d_cap, kHardMaxDraft));
    }
    cfg_.min_d = std::clamp<std::uint32_t>(cfg_.min_d, 1U, std::max<std::uint32_t>(1U, cfg_.user_max_d));
    cfg_.top_k = std::max<std::size_t>(1U, cfg_.top_k);
    cfg_.sleep_initial_tokens = std::clamp<std::uint32_t>(cfg_.sleep_initial_tokens, 4U, 256U);
    cfg_.sleep_max_tokens = std::clamp<std::uint32_t>(cfg_.sleep_max_tokens, cfg_.sleep_initial_tokens, 512U);
    effective_residency_ = std::clamp(cfg_.initial_vram_residency, 0.0, 1.0);

    verify_steps_ = 0;
    accept_steps_ = 0;
    total_drafted_ = 0;
    total_accepted_ = 0;
    shrinks_ = 0;
    grows_ = 0;
    sleep_entries_ = 0;
    sleep_skipped_steps_ = 0;
    sleep_probes_ = 0;
    sleep_empty_probes_ = 0;
    sleep_wakes_ = 0;
    ema_accepted_ = 0.0;
    ema_accept_rate_ = 0.0;
    ema_miss_per_layer_ = 0.0;
    ema_h2d_mib_ = 0.0;
    ema_nvme_reads_ = 0.0;
    ema_exposed_copy_ratio_ = 0.0;
    slots_.clear();

    if (cfg_.mode == SpecAdaptiveDraftMode::off || cfg_.user_max_d <= 1U) {
        active_ = false;
        sleep_enabled_ = false;
        initial_d_ = cfg_.user_max_d;
        current_d_ = cfg_.user_max_d;
        min_d_seen_ = current_d_;
        max_d_seen_ = current_d_;
        return;
    }

    // All-resident models (paged_layers == 0): never restrict D in auto mode
    if (cfg_.mode == SpecAdaptiveDraftMode::auto_select && cfg_.paged_layers == 0U) {
        active_ = false;
        sleep_enabled_ = false;
        initial_d_ = cfg_.user_max_d;
        current_d_ = cfg_.user_max_d;
        min_d_seen_ = current_d_;
        max_d_seen_ = current_d_;
        return;
    }

    active_ = true;
    sleep_enabled_ = compute_sleep_enabled();
    const std::uint32_t start_d = compute_start_d();
    initial_d_ = start_d;
    current_d_ = start_d;
    min_d_seen_ = start_d;
    max_d_seen_ = start_d;
}

void SpecAdaptiveDraftController::update_residency(double effective_vram_residency) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    effective_residency_ = std::clamp(effective_vram_residency, 0.0, 1.0);
    sleep_enabled_ = compute_sleep_enabled();
    if (active_ && verify_steps_ == 0U && cfg_.paged_layers > 0U) {
        const std::uint32_t start_d = compute_start_d();
        initial_d_ = start_d;
        current_d_ = start_d;
        min_d_seen_ = start_d;
        max_d_seen_ = start_d;
        for (auto & [sid, st] : slots_) {
            (void) sid;
            if (st.accept_steps == 0U) {
                st.current_d = start_d;
            }
        }
    }
}

void SpecAdaptiveDraftController::observe_verify_batch(std::size_t verify_tokens,
                                                       std::uint64_t union_misses,
                                                       std::uint64_t h2d_bytes,
                                                       std::uint64_t nvme_reads,
                                                       double exposed_copy_ratio) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    if (!active_ || verify_tokens <= 1U) {
        return;
    }
    const double mpl = cfg_.paged_layers > 0U
        ? (static_cast<double>(union_misses) / static_cast<double>(cfg_.paged_layers))
        : 0.0;
    const double h2d_mib = static_cast<double>(h2d_bytes) / 1048576.0;
    const double nvme_d = static_cast<double>(nvme_reads);
    const double exp_r = std::clamp(exposed_copy_ratio, 0.0, 1.0);

    ++verify_steps_;
    if (verify_steps_ == 1U) {
        ema_miss_per_layer_ = mpl;
        ema_h2d_mib_ = h2d_mib;
        ema_nvme_reads_ = nvme_d;
        ema_exposed_copy_ratio_ = exp_r;
    } else {
        ema_miss_per_layer_     = (1.0 - kAlphaVerify) * ema_miss_per_layer_     + kAlphaVerify * mpl;
        ema_h2d_mib_            = (1.0 - kAlphaVerify) * ema_h2d_mib_            + kAlphaVerify * h2d_mib;
        ema_nvme_reads_         = (1.0 - kAlphaVerify) * ema_nvme_reads_         + kAlphaVerify * nvme_d;
        ema_exposed_copy_ratio_ = (1.0 - kAlphaVerify) * ema_exposed_copy_ratio_ + kAlphaVerify * exp_r;
    }

    // Recompute active awake slots against updated device paging pressure.
    if (slots_.empty()) {
        ensure_slot(0);
    }
    for (auto & [sid, st] : slots_) {
        (void) sid;
        if (!st.sleeping) {
            recompute_slot_d(st);
        }
    }
}

std::uint32_t SpecAdaptiveDraftController::compute_paging_ceiling(double slot_accept_rate,
                                                                  bool has_slot_accept) const noexcept {
    std::uint32_t d_paging = cfg_.user_max_d;
    if (cfg_.paged_layers == 0U || verify_steps_ < 2U) {
        return d_paging;
    }
    const double k_ref = static_cast<double>(cfg_.top_k);
    const double nvme_per_layer = ema_nvme_reads_ / static_cast<double>(cfg_.paged_layers);
    const double reject_rate = has_slot_accept
        ? std::clamp(1.0 - slot_accept_rate, 0.05, 1.0)
        : 0.50;

    if (cfg_.policy == SpecAdaptiveDraftPolicy::legacy_bytes) {
        if (nvme_per_layer >= 1.50) {
            d_paging = std::min<std::uint32_t>(d_paging, 2U);
        } else if (ema_miss_per_layer_ >= 1.75 * k_ref || ema_h2d_mib_ >= 256.0) {
            d_paging = std::min<std::uint32_t>(d_paging, 4U);
        } else if (ema_miss_per_layer_ >= 1.00 * k_ref || ema_h2d_mib_ >= 128.0) {
            d_paging = std::min<std::uint32_t>(d_paging, 6U);
        } else if (ema_miss_per_layer_ >= 0.50 * k_ref || ema_h2d_mib_ >= 48.0 || nvme_per_layer >= 0.25) {
            d_paging = std::min<std::uint32_t>(d_paging, 10U);
        }
    } else if (cfg_.policy == SpecAdaptiveDraftPolicy::rel_acc) {
        const double wasted_nvme = nvme_per_layer * reject_rate;
        const double wasted_miss_ratio = (ema_miss_per_layer_ / k_ref) * (0.35 + 0.65 * reject_rate);
        if (wasted_nvme >= 1.20) {
            d_paging = std::min<std::uint32_t>(d_paging, 2U);
        } else if (wasted_miss_ratio >= 1.50 || wasted_nvme >= 0.70) {
            d_paging = std::min<std::uint32_t>(d_paging, 4U);
        } else if (wasted_miss_ratio >= 0.90 || wasted_nvme >= 0.35) {
            d_paging = std::min<std::uint32_t>(d_paging, 6U);
        } else if (wasted_miss_ratio >= 0.50 || wasted_nvme >= 0.15) {
            d_paging = std::min<std::uint32_t>(d_paging, 10U);
        }
    } else {
        // exposed_ratio (callback_stall_ratio proxy): penalizes slot-map/copy callback wall-time
        // share (on_copy_slot_map copy_ns / verify wall_ns — covers routing prep, slot-map upload,
        // and cold dispatch without subtracting concurrent GPU execution) weighted by rejection rate,
        // combined with relative miss/K pressure.
        const double wasted_stall = ema_exposed_copy_ratio_ * reject_rate;
        const double wasted_nvme = nvme_per_layer * reject_rate;
        const double wasted_miss_ratio = (ema_miss_per_layer_ / k_ref) * (0.35 + 0.65 * reject_rate);
        if (wasted_stall >= 0.45 || wasted_nvme >= 1.20) {
            d_paging = std::min<std::uint32_t>(d_paging, 2U);
        } else if (wasted_stall >= 0.30 || wasted_miss_ratio >= 1.50) {
            d_paging = std::min<std::uint32_t>(d_paging, 4U);
        } else if (wasted_stall >= 0.18 || wasted_miss_ratio >= 0.90) {
            d_paging = std::min<std::uint32_t>(d_paging, 6U);
        } else if (wasted_stall >= 0.08 || wasted_miss_ratio >= 0.50) {
            d_paging = std::min<std::uint32_t>(d_paging, 10U);
        }
    }
    return d_paging;
}

void SpecAdaptiveDraftController::recompute_slot_d(SlotState & st) noexcept {
    if (!active_ || verify_steps_ < 2U) {
        return;
    }

    const bool has_acc = (st.accept_steps >= 2U);
    const std::uint32_t d_paging = compute_paging_ceiling(st.ema_accept_rate, has_acc);

    std::uint32_t d_acc = cfg_.user_max_d;
    if (has_acc) {
        const double headroom = (cfg_.policy != SpecAdaptiveDraftPolicy::legacy_bytes && st.ema_accept_rate >= 0.75)
            ? 3.0
            : ((cfg_.policy != SpecAdaptiveDraftPolicy::legacy_bytes && st.ema_accept_rate < 0.30) ? 1.0 : 2.0);
        const auto desired = static_cast<std::uint32_t>(std::lround(st.ema_accepted + headroom));
        d_acc = std::clamp<std::uint32_t>(desired, cfg_.min_d, cfg_.user_max_d);
    }

    const std::uint32_t target_d = std::clamp<std::uint32_t>(
        std::min(d_paging, d_acc), cfg_.min_d, cfg_.user_max_d);

    if (target_d < st.current_d) {
        st.current_d = target_d;
        st.hold_steps = 2U;
        ++shrinks_;
    } else if (target_d > st.current_d) {
        if (st.hold_steps > 0U) {
            --st.hold_steps;
            current_d_ = st.current_d;
            return;
        }
        const bool acc_supports_grow = (!has_acc) || (st.ema_accepted + 1.5 >= static_cast<double>(st.current_d));
        if (acc_supports_grow) {
            const std::uint32_t step = (target_d - st.current_d >= 4U) ? 2U : 1U;
            st.current_d = std::min<std::uint32_t>(target_d, st.current_d + step);
            ++grows_;
        }
    }

    current_d_ = st.current_d;
    if (st.current_d < min_d_seen_) {
        min_d_seen_ = st.current_d;
    }
    if (st.current_d > max_d_seen_) {
        max_d_seen_ = st.current_d;
    }
}

void SpecAdaptiveDraftController::observe_slot_accept_bucket(std::int32_t slot_id,
                                                             SpecDrafterBucket bucket,
                                                             std::uint32_t n_drafted,
                                                             std::uint32_t n_accepted) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    if (!active_ || n_drafted == 0U) {
        return;
    }
    const std::uint32_t clamped_acc = std::min(n_accepted, n_drafted);
    const double acc_d = static_cast<double>(clamped_acc);
    const double rate_d = acc_d / static_cast<double>(n_drafted);

    // Aggregate telemetry across all slots (for summary logs)
    ++accept_steps_;
    total_drafted_ += n_drafted;
    total_accepted_ += clamped_acc;
    if (accept_steps_ == 1U) {
        ema_accepted_ = acc_d;
        ema_accept_rate_ = rate_d;
    } else {
        ema_accepted_    = (1.0 - kAlphaAccept) * ema_accepted_    + kAlphaAccept * acc_d;
        ema_accept_rate_ = (1.0 - kAlphaAccept) * ema_accept_rate_ + kAlphaAccept * rate_d;
    }

    SlotState & st = ensure_slot(slot_id, bucket);
    ++st.accept_steps;
    st.total_drafted += n_drafted;
    st.total_accepted += clamped_acc;
    if (st.accept_steps == 1U) {
        st.ema_accepted = acc_d;
        st.ema_accept_rate = rate_d;
    } else {
        st.ema_accepted    = (1.0 - kAlphaAccept) * st.ema_accepted    + kAlphaAccept * acc_d;
        st.ema_accept_rate = (1.0 - kAlphaAccept) * st.ema_accept_rate + kAlphaAccept * rate_d;
    }

    if (rate_d <= 0.25) {
        ++st.low_acc_streak;
    } else {
        st.low_acc_streak = 0U;
    }

    // Wake-probe resolution for a previously sleeping slot
    if (st.probe_pending) {
        st.probe_pending = false;
        if (clamped_acc >= 1U || rate_d >= 0.40) {
            // Wake up cleanly (e.g., prose -> code transition!)
            st.sleeping = false;
            st.sleep_tokens_remaining = 0U;
            st.sleep_interval = cfg_.sleep_initial_tokens;
            st.low_acc_streak = 0U;
            st.hold_steps = 0U;
            ++sleep_wakes_;
            recompute_slot_d(st);
            return;
        }
        // Failed wake probe: re-sleep with exponential backoff up to sleep_max_tokens
        if (sleep_enabled_) {
            st.sleep_interval = std::min<std::uint32_t>(cfg_.sleep_max_tokens, st.sleep_interval * 2U);
            st.sleeping = true;
            st.sleep_tokens_remaining = st.sleep_interval;
            ++sleep_entries_;
            return;
        }
    }

    // Check entry into per-slot D=0 sleep when acceptance stays persistently low under paging pressure
    if (sleep_enabled_ && !st.sleeping && st.accept_steps >= 4U &&
        st.ema_accept_rate < 0.25 && st.low_acc_streak >= 3U) {
        const double nvme_per_layer = cfg_.paged_layers > 0U
            ? (ema_nvme_reads_ / static_cast<double>(cfg_.paged_layers))
            : 0.0;
        const double miss_ratio = cfg_.top_k > 0U
            ? (ema_miss_per_layer_ / static_cast<double>(cfg_.top_k))
            : 0.0;
        const bool paging_cost_present =
            (cfg_.sleep_mode == SpecSleepMode::on) ||
            (nvme_per_layer >= 0.15) ||
            (miss_ratio >= 0.35);
        if (paging_cost_present) {
            st.sleeping = true;
            st.sleep_tokens_remaining = st.sleep_interval;
            ++sleep_entries_;
            return;
        }
    }

    recompute_slot_d(st);
}

void SpecAdaptiveDraftController::observe_slot_probe_empty_bucket(std::int32_t slot_id,
                                                                  SpecDrafterBucket bucket) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    if (!active_) {
        return;
    }
    auto it = slots_.find(make_slot_bucket_key(slot_id, bucket));
    if (it == slots_.end()) {
        return;
    }
    SlotState & st = it->second;
    if (!st.probe_pending) {
        return;
    }
    st.probe_pending = false;
    ++sleep_empty_probes_;
    if (sleep_enabled_) {
        st.sleep_interval = std::min<std::uint32_t>(cfg_.sleep_max_tokens, st.sleep_interval * 2U);
        st.sleeping = true;
        st.sleep_tokens_remaining = st.sleep_interval;
        ++sleep_entries_;
    }
}

void SpecAdaptiveDraftController::observe_slot_committed_tokens(std::int32_t slot_id,
                                                                std::uint32_t n_committed) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    if (!active_ || n_committed == 0U) {
        return;
    }
    const SpecDrafterBucket buckets[3] = {
        SpecDrafterBucket::default_single,
        SpecDrafterBucket::ngram_zero_cost,
        SpecDrafterBucket::model_draft,
    };
    for (SpecDrafterBucket b : buckets) {
        auto it = slots_.find(make_slot_bucket_key(slot_id, b));
        if (it == slots_.end()) {
            continue;
        }
        SlotState & st = it->second;
        if (!st.sleeping) {
            continue;
        }
        if (n_committed >= st.sleep_tokens_remaining) {
            st.sleep_tokens_remaining = 0U;
            st.sleeping = false;
            st.probe_pending = true;
            ++sleep_probes_;
        } else {
            st.sleep_tokens_remaining -= n_committed;
        }
    }
}

void SpecAdaptiveDraftController::reset_slot(std::int32_t slot_id) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    slots_.erase(make_slot_bucket_key(slot_id, SpecDrafterBucket::default_single));
    slots_.erase(make_slot_bucket_key(slot_id, SpecDrafterBucket::ngram_zero_cost));
    slots_.erase(make_slot_bucket_key(slot_id, SpecDrafterBucket::model_draft));
}

SpecDraftDecision SpecAdaptiveDraftController::decide_slot_bucket(std::int32_t slot_id,
                                                                  SpecDrafterBucket bucket,
                                                                  std::uint32_t user_cap) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    std::uint32_t capped = std::min<std::uint32_t>(user_cap, kHardMaxDraft);
    const bool has_explicit_cap = (cfg_.max_d_cap > 0U);
    if (has_explicit_cap) {
        capped = std::min<std::uint32_t>(capped, std::min<std::uint32_t>(cfg_.max_d_cap, kHardMaxDraft));
    }

    if (!active_) {
        if (has_explicit_cap) {
            return SpecDraftDecision{SpecDraftAction::cap_d, capped};
        }
        return SpecDraftDecision{SpecDraftAction::inherit_upstream, 0U};
    }

    if (capped == 0U) {
        return SpecDraftDecision{SpecDraftAction::inherit_upstream, 0U};
    }

    SlotState & st = ensure_slot(slot_id, bucket);
    if (st.sleeping && st.sleep_tokens_remaining > 0U) {
        ++sleep_skipped_steps_;
        return SpecDraftDecision{SpecDraftAction::skip_draft, 0U};
    }
    if (st.probe_pending) {
        const std::uint32_t probe_d = std::min<std::uint32_t>(2U, capped);
        return SpecDraftDecision{SpecDraftAction::cap_d, std::max<std::uint32_t>(1U, probe_d)};
    }
    const std::uint32_t d = std::clamp<std::uint32_t>(st.current_d, 1U, capped);
    return SpecDraftDecision{SpecDraftAction::cap_d, d};
}

std::uint32_t SpecAdaptiveDraftController::recommended_d(std::uint32_t user_cap) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    std::uint32_t capped = std::min<std::uint32_t>(user_cap, kHardMaxDraft);
    if (cfg_.max_d_cap > 0U) {
        capped = std::min<std::uint32_t>(capped, std::min<std::uint32_t>(cfg_.max_d_cap, kHardMaxDraft));
    }
    if (!active_ || capped <= 1U) {
        return capped;
    }
    auto it = slots_.find(make_slot_bucket_key(0, SpecDrafterBucket::default_single));
    if (it != slots_.end()) {
        if (it->second.sleeping && it->second.sleep_tokens_remaining > 0U) {
            return 0U;
        }
        if (it->second.probe_pending) {
            return std::min<std::uint32_t>(2U, capped);
        }
        return std::clamp<std::uint32_t>(it->second.current_d, 1U, capped);
    }
    return std::clamp<std::uint32_t>(current_d_, 1U, capped);
}

SpecAdaptiveDraftStats SpecAdaptiveDraftController::stats() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    SpecAdaptiveDraftStats s{};
    s.mode = cfg_.mode;
    s.policy = cfg_.policy;
    s.sleep_mode = cfg_.sleep_mode;
    s.active = active_;
    s.sleep_enabled = sleep_enabled_;
    s.user_max_d = cfg_.user_max_d;
    s.initial_d = initial_d_;
    s.current_d = current_d_;
    s.min_d_seen = min_d_seen_;
    s.max_d_seen = max_d_seen_;
    s.verify_steps = verify_steps_;
    s.accept_steps = accept_steps_;
    s.total_drafted = total_drafted_;
    s.total_accepted = total_accepted_;
    s.shrinks = shrinks_;
    s.grows = grows_;
    s.sleep_entries = sleep_entries_;
    s.sleep_skipped_steps = sleep_skipped_steps_;
    s.sleep_probes = sleep_probes_;
    s.sleep_empty_probes = sleep_empty_probes_;
    s.sleep_wakes = sleep_wakes_;
    s.ema_accepted = ema_accepted_;
    s.ema_accept_rate = ema_accept_rate_;
    s.ema_miss_per_layer = ema_miss_per_layer_;
    s.ema_h2d_mib = ema_h2d_mib_;
    s.ema_nvme_reads = ema_nvme_reads_;
    s.ema_exposed_copy_ratio = ema_exposed_copy_ratio_;
    return s;
}

std::string SpecAdaptiveDraftController::summary_json() const {
    const auto s = stats();
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "{\"mode\":\"" << spec_adaptive_draft_mode_name(s.mode) << "\""
        << ",\"policy\":\"" << spec_adaptive_draft_policy_name(s.policy) << "\""
        << ",\"sleep_mode\":\"" << spec_sleep_mode_name(s.sleep_mode) << "\""
        << ",\"active\":" << (s.active ? "true" : "false")
        << ",\"sleep_enabled\":" << (s.sleep_enabled ? "true" : "false")
        << ",\"user_max_d\":" << s.user_max_d
        << ",\"initial_d\":" << s.initial_d
        << ",\"current_d\":" << s.current_d
        << ",\"min_d_seen\":" << s.min_d_seen
        << ",\"max_d_seen\":" << s.max_d_seen
        << ",\"verify_steps\":" << s.verify_steps
        << ",\"accept_steps\":" << s.accept_steps
        << ",\"total_drafted\":" << s.total_drafted
        << ",\"total_accepted\":" << s.total_accepted
        << ",\"shrinks\":" << s.shrinks
        << ",\"grows\":" << s.grows
        << ",\"sleep_entries\":" << s.sleep_entries
        << ",\"sleep_skipped_steps\":" << s.sleep_skipped_steps
        << ",\"sleep_probes\":" << s.sleep_probes
        << ",\"sleep_empty_probes\":" << s.sleep_empty_probes
        << ",\"sleep_wakes\":" << s.sleep_wakes
        << ",\"ema_accepted\":" << s.ema_accepted
        << ",\"ema_accept_rate\":" << s.ema_accept_rate
        << ",\"ema_miss_per_layer\":" << s.ema_miss_per_layer
        << ",\"ema_h2d_mib\":" << s.ema_h2d_mib
        << ",\"ema_nvme_reads\":" << s.ema_nvme_reads
        << ",\"ema_exposed_copy_ratio\":" << s.ema_exposed_copy_ratio
        << "}";
    return oss.str();
}

namespace {

constexpr std::uint64_t kMaxDraftVramBytes = (1ULL << 60);

std::uint64_t sat_add_u64(std::uint64_t a, std::uint64_t b) noexcept {
    if (a >= kMaxDraftVramBytes || b >= kMaxDraftVramBytes - a) {
        return kMaxDraftVramBytes;
    }
    return a + b;
}

std::uint64_t sat_mul_u64(std::uint64_t a, std::uint64_t b) noexcept {
    if (a == 0ULL || b == 0ULL) {
        return 0ULL;
    }
    if (a > kMaxDraftVramBytes / b) {
        return kMaxDraftVramBytes;
    }
    return a * b;
}

std::uint64_t mul_div_ceil_u64(std::uint64_t a, std::uint32_t num, std::uint32_t den) noexcept {
    if (a == 0ULL || num == 0U || den == 0U) {
        return 0ULL;
    }
    if (num >= den) {
        return std::min(a, kMaxDraftVramBytes);
    }
    const std::uint64_t q = a / den;
    const std::uint64_t r = a % den;
    // r < den <= UINT32_MAX and num < den <= UINT32_MAX, so r * num cannot overflow uint64_t.
    const std::uint64_t rn = r * static_cast<std::uint64_t>(num);
    const std::uint64_t rem_term = (rn / den) + ((rn % den) != 0ULL ? 1ULL : 0ULL);
    return sat_add_u64(sat_mul_u64(q, num), rem_term);
}

} // namespace

Eagle3CompatDecision validate_eagle3_draft_compat(const Eagle3DraftMeta & draft,
                                                  const Eagle3TargetMeta & target) {
    if (draft.metadata_invalid) {
        return { false, draft.metadata_error.empty() ? "invalid_draft_metadata" : draft.metadata_error, 0U };
    }
    if (!draft.is_eagle3) {
        return { false, "not_eagle3", 0U };
    }
    if (draft.block_count != 1U) {
        return { false, "bad_block_count", 0U };
    }
    if (draft.n_embd == 0U) {
        return { false, "bad_draft_n_embd", 0U };
    }
    // P1-02: Enforce positive attention head geometry, equal K/V head width (eagle3.cpp:155),
    // and valid even RoPE dimension count <= head_dim_k (ggml-cpu/ops.cpp:6516).
    if (draft.n_head == 0U || draft.n_head_kv == 0U || (draft.n_head % draft.n_head_kv) != 0U) {
        return { false, "invalid_head_count", 0U };
    }
    if (draft.head_dim_k == 0U || draft.head_dim_v == 0U) {
        return { false, "missing_head_dim", 0U };
    }
    if (draft.head_dim_k != draft.head_dim_v) {
        return { false, "head_dim_mismatch", 0U };
    }
    const std::uint32_t eff_rot = (draft.n_rot > 0U) ? draft.n_rot : draft.head_dim_k;
    if (eff_rot == 0U || eff_rot > draft.head_dim_k || (eff_rot % 2U) != 0U) {
        return { false, "invalid_rope_dim", 0U };
    }
    if (draft.target_layers.size() != 3U) {
        return { false, "bad_target_layers_count", 0U };
    }
    if (!draft.has_target_hidden_size || draft.target_hidden_size == 0U) {
        return { false, "missing_target_hidden_size", 0U };
    }
    if (target.n_layer == 0U || target.n_embd == 0U) {
        return { false, "invalid_target_meta", 0U };
    }
    if (target.has_pooling) {
        return { false, "target_pooling_unsupported", 0U };
    }
    if (target.n_layer_decision > 0U) {
        return { false, "target_decision_model_unsupported", 0U };
    }
    if (draft.target_hidden_size != target.n_embd) {
        return { false, "target_hidden_size_mismatch", 0U };
    }
    if (draft.n_vocab > 0U && target.n_vocab > 0U && draft.n_vocab != target.n_vocab) {
        return { false, "vocab_size_mismatch", 0U };
    }
    if (draft.fc_checked) {
        if (!draft.has_fc) {
            return { false, "missing_fc_tensor", 0U };
        }
        const std::uint64_t expected_fc_in = 3ULL * static_cast<std::uint64_t>(draft.target_hidden_size);
        if (static_cast<std::uint64_t>(draft.fc_dim0) != expected_fc_in ||
            draft.fc_dim1 != draft.n_embd) {
            return { false, "fc_shape_mismatch", 0U };
        }
    }
    if (!draft.has_own_tok_embd) {
        if (!target.target_has_tok_embd) {
            return { false, "missing_shared_tok_embd", 0U };
        }
        if (draft.n_embd != target.n_embd) {
            return { false, "shared_tok_embd_dim_mismatch", 0U };
        }
    } else if (draft.own_tok_embd_dim0 > 0U || draft.own_tok_embd_rows > 0U) {
        if (draft.own_tok_embd_dim0 != draft.n_embd ||
            (target.n_vocab > 0U && draft.own_tok_embd_rows < target.n_vocab)) {
            return { false, "own_tok_embd_shape_mismatch", 0U };
        }
    }
    if (draft.has_d2t) {
        if (!draft.d2t_valid_type_shape || draft.d2t_vocab_size == 0U) {
            return { false, "invalid_d2t_tensor", 0U };
        }
        if (!draft.has_own_output) {
            return { false, "shared_output_with_d2t_unsupported", 0U };
        }
    }
    if (!draft.has_own_output) {
        if (!target.target_has_output) {
            return { false, "missing_shared_output", 0U };
        }
        if (draft.n_embd != target.n_embd) {
            return { false, "shared_output_dim_mismatch", 0U };
        }
        if (!target.target_output_vocab_matches) {
            return { false, "shared_output_vocab_mismatch", 0U };
        }
    } else if (draft.own_output_dim0 > 0U || draft.own_output_rows > 0U) {
        const std::uint32_t expected_rows = draft.has_d2t ? draft.d2t_vocab_size : draft.n_vocab;
        if (draft.own_output_dim0 != draft.n_embd ||
            (expected_rows > 0U && draft.own_output_rows != expected_rows)) {
            return { false, "own_output_shape_mismatch", 0U };
        }
    }

    bool needs_layer_inp = false;
    bool needs_final_nextn = false;
    bool uses_layer_0 = false;
    std::int32_t seen[3] = { -1, -1, -1 };
    std::uint32_t distinct = 0U;
    for (std::int32_t lid : draft.target_layers) {
        if (lid < 0 || static_cast<std::uint64_t>(lid) > static_cast<std::uint64_t>(target.n_layer)) {
            return { false, "target_layer_out_of_range", 0U };
        }
        if (lid == 0) {
            uses_layer_0 = true;
        }
        if (static_cast<std::uint32_t>(lid) < target.n_layer) {
            needs_layer_inp = true;
        } else {
            needs_final_nextn = true;
        }
        bool dup = false;
        for (std::uint32_t i = 0U; i < distinct; ++i) {
            if (seen[i] == lid) {
                dup = true;
                break;
            }
        }
        if (!dup && distinct < 3U) {
            seen[distinct++] = lid;
        }
    }

    if (uses_layer_0 && target.n_deepstack_layers > 0U) {
        return { false, "target_deepstack_layer0_unsupported", 0U };
    }
    if (needs_layer_inp && !target.arch_supports_layer_inp) {
        return { false, "target_arch_layer_inp_unsupported", 0U };
    }
    if (needs_final_nextn) {
        if (!target.arch_supports_final_nextn) {
            return { false, "target_arch_final_nextn_unsupported", 0U };
        }
        if (target.n_embd_out > 0U && target.n_embd_out != target.n_embd) {
            return { false, "target_final_nextn_embd_out_mismatch", 0U };
        }
    }

    return { true, "ok", distinct };
}

ExternalDraftVramEstimate estimate_external_draft_vram(
    const ExternalDraftVramEstimateInput & input) noexcept {
    ExternalDraftVramEstimate out{};

    const std::uint32_t layers = (input.draft_n_layer > 0U) ? input.draft_n_layer : 28U;
    const std::uint32_t total_slots = (layers < UINT32_MAX) ? (layers + 1U) : UINT32_MAX;
    out.total_layers = layers;

    // P2-04: Match llama-model.cpp:2268 layer placement (n_layer_all repeating blocks + 1 output slot):
    //   n_gpu_layers == 0            -> output on CPU, 0 repeating blocks on GPU
    //   n_gpu_layers == 1            -> output on GPU, 0 repeating blocks (and 0 KV) on GPU
    //   1 < n_gpu_layers <= layers   -> output on GPU, (n_gpu_layers - 1) repeating blocks on GPU
    //   n_gpu_layers < 0 or >=+1     -> output + all repeating blocks on GPU
    std::uint32_t offloaded_blocks = layers;
    std::uint32_t offloaded_slots = total_slots;
    bool output_on_gpu = true;
    if (input.n_gpu_layers == 0) {
        output_on_gpu = false;
        offloaded_blocks = 0U;
        offloaded_slots = 0U;
    } else if (input.n_gpu_layers > 0 && static_cast<std::uint32_t>(input.n_gpu_layers) < total_slots) {
        output_on_gpu = true;
        offloaded_slots = static_cast<std::uint32_t>(input.n_gpu_layers);
        offloaded_blocks = offloaded_slots - 1U;
    }
    out.output_on_gpu = output_on_gpu;
    out.offloaded_layers = offloaded_blocks;

    const std::uint32_t dft_ub = (input.draft_n_ubatch > 0U)
        ? input.draft_n_ubatch
        : (input.target_n_ubatch > 0U ? input.target_n_ubatch : 512U);
    const std::uint64_t base_logits_bytes = (input.draft_n_vocab > 0U)
        ? sat_mul_u64(sat_mul_u64(input.draft_n_vocab, dft_ub), sizeof(float))
        : 0ULL;
    // P1-07: When d2t is present, eagle3.cpp:296-309 keeps [d2t_vocab_size, n_outputs] and
    // scatter output [1, n_vocab, n_outputs] live simultaneously during ggml_set_rows.
    const std::uint64_t d2t_proj_bytes = (input.has_d2t && input.d2t_vocab_size > 0U)
        ? sat_mul_u64(sat_mul_u64(input.d2t_vocab_size, dft_ub), sizeof(float))
        : 0ULL;
    const std::uint64_t eagle3_logits_bytes = sat_add_u64(base_logits_bytes, d2t_proj_bytes);

    if (output_on_gpu) {
        if (input.file_bytes > 0ULL) {
            if (offloaded_slots >= total_slots) {
                out.weight_bytes = std::min(input.file_bytes, kMaxDraftVramBytes);
            } else {
                out.weight_bytes = mul_div_ceil_u64(input.file_bytes, offloaded_slots, total_slots);
            }
        }

        if (offloaded_blocks > 0U && input.draft_n_ctx > 0ULL) {
            const std::uint64_t kv_dim_k = (input.draft_n_head_kv > 0U && input.draft_head_dim_k > 0U)
                ? sat_mul_u64(input.draft_n_head_kv, input.draft_head_dim_k)
                : 1024ULL;
            const std::uint64_t kv_dim_v = (input.draft_n_head_kv > 0U && input.draft_head_dim_v > 0U)
                ? sat_mul_u64(input.draft_n_head_kv, input.draft_head_dim_v)
                : kv_dim_k;
            const double kb = (std::isfinite(input.k_bytes_per_elem) && input.k_bytes_per_elem > 0.0)
                ? input.k_bytes_per_elem : 2.0;
            const double vb = (std::isfinite(input.v_bytes_per_elem) && input.v_bytes_per_elem > 0.0)
                ? input.v_bytes_per_elem : 2.0;
            const double kv_d = std::ceil(
                static_cast<double>(input.draft_n_ctx) *
                static_cast<double>(offloaded_blocks) *
                (static_cast<double>(kv_dim_k) * kb + static_cast<double>(kv_dim_v) * vb));
            if (kv_d > 0.0) {
                if (!std::isfinite(kv_d) || kv_d >= static_cast<double>(kMaxDraftVramBytes)) {
                    out.kv_bytes = kMaxDraftVramBytes;
                } else {
                    out.kv_bytes = static_cast<std::uint64_t>(kv_d);
                }
            }
        }

        if (input.is_eagle3) {
            // EAGLE-3 decoder graph does not crop via inp_out_ids before lm_head/d2t scatter, so
            // ctx_dft's sched_reserve allocates F32 logits (+ d2t projection) plus encoder/decoder
            // intermediates, backend allocator pool, and ctx_tgt re-reserve slack.
            out.compute_slack_bytes = sat_add_u64(320ULL << 20, eagle3_logits_bytes);
        } else {
            out.compute_slack_bytes = 128ULL << 20;
        }
        out.draft_device_bytes = sat_add_u64(sat_add_u64(out.weight_bytes, out.kv_bytes), out.compute_slack_bytes);
    }

    if (input.is_eagle3 && input.target_n_embd > 0U && input.target_n_ubatch > 0U) {
        const std::uint32_t distinct = (input.eagle3_distinct_target_layers > 0U)
            ? std::min<std::uint32_t>(3U, input.eagle3_distinct_target_layers)
            : 3U;
        out.target_extract_bytes = sat_mul_u64(
            sat_mul_u64(distinct, input.target_n_ubatch),
            sat_mul_u64(input.target_n_embd, sizeof(float)));
    }

    // P1-07: Shared target lm_head (!has_own_output) runs build_lora_mm(model_other->output, cur)
    // on the target GPU even when -ngld 0 (CPU draft) or -devd GPU1 (different GPU).
    if (input.is_eagle3 && !input.has_own_output && base_logits_bytes > 0ULL) {
        out.target_shared_output_bytes = output_on_gpu
            ? base_logits_bytes
            : sat_add_u64(64ULL << 20, base_logits_bytes);
    }

    out.target_other_device_bytes = sat_add_u64(out.target_extract_bytes, out.target_shared_output_bytes);
    out.total_same_device_bytes = output_on_gpu
        ? sat_add_u64(out.draft_device_bytes, out.target_extract_bytes)
        : out.target_other_device_bytes;
    return out;
}

SpecConcurrencyGateMode parse_spec_concurrency_gate_mode(
    const char * s,
    SpecConcurrencyGateMode fallback) noexcept {
    if (!s || s[0] == '\0') {
        return fallback;
    }
    if (std::strcmp(s, "auto") == 0 || std::strcmp(s, "AUTO") == 0) {
        return SpecConcurrencyGateMode::auto_select;
    }
    if (std::strcmp(s, "on") == 0 || std::strcmp(s, "ON") == 0 ||
        std::strcmp(s, "1") == 0 || std::strcmp(s, "true") == 0) {
        return SpecConcurrencyGateMode::on;
    }
    if (std::strcmp(s, "off") == 0 || std::strcmp(s, "OFF") == 0 ||
        std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0) {
        return SpecConcurrencyGateMode::off;
    }
    return fallback;
}

SpecConcurrencyGateDecision evaluate_spec_concurrency_gate(
    const SpecConcurrencyGateInput & in) noexcept {
    SpecConcurrencyGateDecision out{};
    out.n_max = in.user_n_max;
    out.n_max_ngram = in.user_n_max_ngram;
    out.n_max_model = in.user_n_max_model;

    if (in.mode == SpecConcurrencyGateMode::off || in.user_n_max <= 0 || in.active_gen_slots <= 1U) {
        return out;
    }
    if (in.mode == SpecConcurrencyGateMode::auto_select && in.n_expert < 32U) {
        // Dense models and tiny-expert MoEs reuse weights cleanly across small batches.
        return out;
    }

    auto cap_bucket = [](std::int32_t cur, std::int32_t lim) noexcept -> std::int32_t {
        if (cur == 0 || lim <= 0) {
            return 0;
        }
        return (cur > 0) ? std::min(cur, lim) : lim;
    };

    // High concurrency (S >= 3 on sparse MoE): bypass new speculative drafts completely so
    // verify batch stays at S tokens instead of S*(1+D) expert-fanout saturation.
    if (in.active_gen_slots >= 3U) {
        out.gated = true;
        out.skipped = true;
        out.n_max = 0;
        out.n_max_ngram = 0;
        out.n_max_model = 0;
        return out;
    }

    // Medium concurrency (S == 2 on sparse MoE):
    // Keep verify batch modest (<= 2*(1+2) = 6 tokens) while still amortizing any active
    // draft-mtp / draft-model catch-up cost instead of paying catch-up with 0 draft return.
    if (in.has_ngram && in.has_model_draft) {
        const std::int32_t eff_user_ng = (in.user_n_max_ngram >= 0) ? in.user_n_max_ngram : in.user_n_max;
        const std::int32_t eff_user_md = (in.user_n_max_model >= 0) ? in.user_n_max_model : in.user_n_max;
        const std::int32_t ng_lim = cap_bucket(eff_user_ng, 2);
        const std::int32_t md_lim = cap_bucket(eff_user_md, 2);
        const std::int32_t eff_lim = std::max(ng_lim, md_lim);
        const std::int32_t new_max = (eff_lim == 0) ? 0 : std::min(in.user_n_max, eff_lim);
        out.n_max_model = md_lim;
        out.n_max_ngram = ng_lim;
        out.n_max = new_max;
        out.gated = (out.n_max < in.user_n_max) ||
                    (out.n_max_model < eff_user_md) ||
                    (out.n_max_ngram < eff_user_ng);
        out.skipped = (out.n_max == 0);
        return out;
    }

    if (in.has_model_draft) {
        const std::int32_t eff_user_md = (in.user_n_max_model >= 0) ? in.user_n_max_model : in.user_n_max;
        const std::int32_t md_lim = cap_bucket(eff_user_md, 2);
        const std::int32_t new_max = (md_lim == 0) ? 0 : std::min(in.user_n_max, md_lim);
        out.n_max_model = md_lim;
        out.n_max = new_max;
        out.gated = (out.n_max < in.user_n_max) || (out.n_max_model < eff_user_md);
        out.skipped = (out.n_max == 0);
        return out;
    }

    // Zero-cost ngram only (or fallback non-model drafter).
    const std::int32_t eff_user_ng = (in.user_n_max_ngram >= 0) ? in.user_n_max_ngram : in.user_n_max;
    const std::int32_t ng_lim = cap_bucket(eff_user_ng, 2);
    const std::int32_t new_max = (ng_lim == 0) ? 0 : std::min(in.user_n_max, ng_lim);
    out.n_max_ngram = ng_lim;
    out.n_max = new_max;
    out.gated = (out.n_max < in.user_n_max) || (out.n_max_ngram < eff_user_ng);
    out.skipped = (out.n_max == 0);
    return out;
}

std::int32_t compute_mixed_batch_prefill_limit(
    const char * mode_str,
    std::int32_t n_batch,
    std::int32_t n_ubatch,
    std::int32_t current_batch_size,
    bool         has_active_decode) noexcept {
    if (n_batch <= 0) {
        return n_batch;
    }
    if (!has_active_decode || current_batch_size <= 0) {
        // Pure prefill iteration: preserve full n_batch.
        return n_batch;
    }
    if (!mode_str || mode_str[0] == '\0' ||
        std::strcmp(mode_str, "auto") == 0 || std::strcmp(mode_str, "AUTO") == 0) {
        if (n_ubatch > 0 && n_batch > n_ubatch) {
            if (current_batch_size < n_ubatch) {
                return n_ubatch;
            }
            const long long next_ub = static_cast<long long>(current_batch_size) + static_cast<long long>(n_ubatch);
            return (next_ub >= static_cast<long long>(n_batch)) ? n_batch : static_cast<std::int32_t>(next_ub);
        }
        return n_batch;
    }
    if (std::strcmp(mode_str, "off") == 0 || std::strcmp(mode_str, "OFF") == 0 ||
        std::strcmp(mode_str, "0") == 0 || std::strcmp(mode_str, "false") == 0) {
        return n_batch;
    }
    char * end = nullptr;
    const long long parsed = std::strtoll(mode_str, &end, 10);
    if (end == mode_str || *end != '\0' || parsed <= 0) {
        return n_batch;
    }
    const long long limit = static_cast<long long>(current_batch_size) + parsed;
    if (limit >= static_cast<long long>(n_batch)) {
        return n_batch;
    }
    return static_cast<std::int32_t>(limit);
}

std::int32_t compute_mixed_batch_prefill_limit_tighten_only(
    const char * mode_str,
    std::int32_t n_batch,
    std::int32_t n_ubatch,
    std::int32_t current_batch_size,
    bool         has_active_decode) noexcept {
    if (n_batch <= 0 || !has_active_decode || current_batch_size <= 0) {
        return n_batch;
    }
    if (!mode_str || mode_str[0] == '\0' ||
        eq_ci(mode_str, "auto") || eq_ci(mode_str, "off") ||
        std::strcmp(mode_str, "0") == 0 || eq_ci(mode_str, "false")) {
        return compute_mixed_batch_prefill_limit(
            mode_str, n_batch, n_ubatch, current_batch_size, has_active_decode);
    }
    const std::int32_t auto_lim = compute_mixed_batch_prefill_limit(
        "auto", n_batch, n_ubatch, current_batch_size, has_active_decode);
    char * end = nullptr;
    const long long parsed = std::strtoll(mode_str, &end, 10);
    if (end == mode_str || (end && *end != '\0') || parsed <= 0) {
        return auto_lim;
    }
    const std::int32_t num_lim = compute_mixed_batch_prefill_limit(
        mode_str, n_batch, n_ubatch, current_batch_size, has_active_decode);
    return std::min(auto_lim, num_lim);
}

SpecCatchupDeferDecision evaluate_spec_catchup_defer(
    SpecConcurrencyGateMode           mode,
    const SpecConcurrencySlotCounts & counts,
    std::uint32_t                     n_expert,
    bool                              slot_is_generating) noexcept {
    SpecCatchupDeferDecision out{};
    out.active_same_batch_gen_slots = counts.active_same_batch_gen_slots;
    out.catchup_all_gen_slots = counts.catchup_all_gen_slots;
    if (!slot_is_generating || mode == SpecConcurrencyGateMode::off) {
        out.defer_catchup = false;
        return out;
    }
    if (mode == SpecConcurrencyGateMode::auto_select && n_expert < 32U) {
        out.defer_catchup = false;
        return out;
    }
    out.defer_catchup = (counts.active_same_batch_gen_slots >= 3U);
    return out;
}

RecurrentRollbackDecision evaluate_recurrent_spec_rollback_boundary(
    const ModelTraits::RecurrentRollbackCaps & caps,
    std::uint32_t                              requested_max_draft,
    bool                                       requires_cross_ubatch_rollback,
    bool                                       has_multiple_slots) {
    RecurrentRollbackDecision out{};
    if (!caps.has_recurrent_layers) {
        out.action = RecurrentRollbackAction::Allow;
        out.allowed_max_draft = requested_max_draft;
        out.reason = "no_recurrent_layers";
        return out;
    }
    if (requested_max_draft == 0U) {
        out.action = RecurrentRollbackAction::Allow;
        out.allowed_max_draft = 0U;
        out.reason = "spec_disabled";
        return out;
    }
    if (has_multiple_slots && !caps.neighbor_slot_isolated) {
        out.action = RecurrentRollbackAction::DisableSpec;
        out.allowed_max_draft = 0U;
        out.reason = "recurrent_neighbor_slot_not_isolated";
        return out;
    }
    if (!caps.supports_snapshot_rollback &&
        !caps.supports_replay_rollback &&
        !caps.supports_full_checkpoint) {
        out.action = RecurrentRollbackAction::DisableSpec;
        out.allowed_max_draft = 0U;
        out.reason = "recurrent_rollback_mechanism_unavailable";
        return out;
    }

    // Align admission strictly with RecurrentSlotRollbackTracker::record_verify_ubatch() and
    // resolve_verify(): every admitted draft depth D must survive ALL accept counts 0..D
    // (including partial accept 0 < n_accepted < D whenever D >= 2).
    if (requires_cross_ubatch_rollback) {
        if (!caps.supports_cross_ubatch_rollback || !caps.supports_full_checkpoint) {
            out.action = RecurrentRollbackAction::DisableSpec;
            out.allowed_max_draft = 0U;
            out.reason = "recurrent_cross_ubatch_rollback_unsupported";
            return out;
        }
        out.uses_checkpoint = true;
        if (caps.supports_replay_rollback && caps.max_reject_depth > 0U) {
            out.uses_replay = true;
            if (requested_max_draft > caps.max_reject_depth) {
                out.action = RecurrentRollbackAction::ShrinkDepth;
                out.allowed_max_draft = caps.max_reject_depth;
                out.reason = "recurrent_cross_ubatch_depth_shrunk_to_replay_cap";
                return out;
            }
            out.action = RecurrentRollbackAction::RequireReplay;
            out.allowed_max_draft = requested_max_draft;
            out.reason = "recurrent_cross_ubatch_replay_rollback_required";
            return out;
        }
        // Without cross-ubatch replay rollback, partial accept (0 < n_accepted < D) is impossible
        // for D >= 2; only D == 1 (either full accept or full checkpoint reject) is safe.
        if (requested_max_draft > 1U) {
            out.action = RecurrentRollbackAction::ShrinkDepth;
            out.allowed_max_draft = 1U;
            out.reason = "recurrent_cross_ubatch_partial_accept_unsupported_clamp_1";
            return out;
        }
        out.action = RecurrentRollbackAction::Allow;
        out.allowed_max_draft = 1U;
        out.reason = "recurrent_cross_ubatch_checkpoint_depth_1";
        return out;
    }

    const bool has_per_token_rollback =
        (caps.supports_snapshot_rollback || caps.supports_replay_rollback) &&
        (caps.max_reject_depth > 0U);
    if (has_per_token_rollback) {
        const bool uses_replay = !caps.supports_snapshot_rollback && caps.supports_replay_rollback;
        out.uses_replay = uses_replay;
        if (requested_max_draft > caps.max_reject_depth) {
            out.action = RecurrentRollbackAction::ShrinkDepth;
            out.allowed_max_draft = caps.max_reject_depth;
            out.reason = "recurrent_draft_depth_shrunk_to_rollback_cap";
            return out;
        }
        if (uses_replay) {
            out.action = RecurrentRollbackAction::RequireReplay;
            out.allowed_max_draft = requested_max_draft;
            out.reason = "recurrent_replay_rollback_required";
            return out;
        }
        out.action = RecurrentRollbackAction::Allow;
        out.allowed_max_draft = requested_max_draft;
        out.reason = "ok";
        return out;
    }

    // Full-checkpoint-only mode (max_reject_depth == 0, no per-token snapshot or replay):
    // partial accept is unsupported for D >= 2; clamp to D == 1 (full accept or full restore).
    if (caps.supports_full_checkpoint) {
        out.uses_checkpoint = true;
        if (requested_max_draft > 1U) {
            out.action = RecurrentRollbackAction::ShrinkDepth;
            out.allowed_max_draft = 1U;
            out.reason = "recurrent_checkpoint_only_partial_accept_unsupported_clamp_1";
            return out;
        }
        out.action = RecurrentRollbackAction::Allow;
        out.allowed_max_draft = 1U;
        out.reason = "recurrent_checkpoint_only_depth_1";
        return out;
    }

    out.action = RecurrentRollbackAction::DisableSpec;
    out.allowed_max_draft = 0U;
    out.reason = "recurrent_zero_rollback_depth";
    return out;
}

void RecurrentSlotRollbackTracker::configure(const ModelTraits::RecurrentRollbackCaps & caps) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    caps_ = caps;
    slots_.clear();
}

void RecurrentSlotRollbackTracker::begin_slot(
    std::int32_t slot_id,
    std::uint64_t initial_state_hash,
    std::int32_t base_pos) {
    std::lock_guard<std::mutex> lock(mu_);
    SlotRollbackState st{};
    st.committed_pos = base_pos;
    st.committed_state_hash = initial_state_hash;
    slots_[slot_id] = std::move(st);
}

bool RecurrentSlotRollbackTracker::save_checkpoint(std::int32_t slot_id) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!caps_.supports_full_checkpoint) {
        return false;
    }
    auto it = slots_.find(slot_id);
    if (it == slots_.end()) {
        return false;
    }
    it->second.has_checkpoint = true;
    it->second.checkpoint_pos = it->second.committed_pos;
    it->second.checkpoint_state_hash = it->second.committed_state_hash;
    return true;
}

RecurrentSlotRollbackResult RecurrentSlotRollbackTracker::record_verify_ubatch(
    std::int32_t                       slot_id,
    std::uint32_t                      n_drafted,
    const std::vector<std::uint64_t> & step_state_hashes,
    bool                               crosses_ubatch) {
    std::lock_guard<std::mutex> lock(mu_);
    RecurrentSlotRollbackResult res{};
    auto it = slots_.find(slot_id);
    if (it == slots_.end()) {
        res.ok = false;
        res.error = "unknown_slot_id";
        return res;
    }
    if (step_state_hashes.size() != static_cast<std::size_t>(n_drafted)) {
        res.ok = false;
        res.error = "step_state_hash_count_mismatch";
        return res;
    }
    if (caps_.has_recurrent_layers && slots_.size() > 1U && !caps_.neighbor_slot_isolated) {
        res.ok = false;
        res.error = "recurrent_neighbor_slot_not_isolated";
        return res;
    }
    SlotRollbackState & st = it->second;
    if (st.pending_verify) {
        res.ok = false;
        res.committed_pos = st.committed_pos;
        res.state_hash = st.committed_state_hash;
        res.error = "pending_verify_already_active";
        return res;
    }
    if (caps_.has_recurrent_layers && n_drafted > 0U) {
        const bool has_fresh_checkpoint =
            st.has_checkpoint && (st.checkpoint_pos == st.committed_pos);
        if (crosses_ubatch &&
            (!caps_.supports_cross_ubatch_rollback || !caps_.supports_full_checkpoint || !has_fresh_checkpoint)) {
            res.ok = false;
            res.error = "recurrent_cross_ubatch_requires_checkpoint";
            return res;
        }
        if (!has_fresh_checkpoint && caps_.max_reject_depth > 0U && n_drafted > caps_.max_reject_depth) {
            res.ok = false;
            res.error = "draft_depth_exceeds_rollback_cap";
            return res;
        }
    }
    st.pending_verify = true;
    st.pending_crosses_ubatch = crosses_ubatch;
    st.pending_n_drafted = n_drafted;
    st.pre_draft_pos = st.committed_pos;
    st.pre_draft_state_hash = st.committed_state_hash;
    st.tail_state_hashes = step_state_hashes;

    res.ok = true;
    res.committed_pos = st.committed_pos;
    res.state_hash = st.committed_state_hash;
    return res;
}

RecurrentSlotRollbackResult RecurrentSlotRollbackTracker::resolve_verify(
    std::int32_t  slot_id,
    std::uint32_t n_accepted) {
    std::lock_guard<std::mutex> lock(mu_);
    RecurrentSlotRollbackResult res{};
    auto it = slots_.find(slot_id);
    if (it == slots_.end()) {
        res.ok = false;
        res.error = "unknown_slot_id";
        return res;
    }
    SlotRollbackState & st = it->second;
    if (!st.pending_verify) {
        res.ok = false;
        res.error = "no_pending_verify";
        return res;
    }
    if (n_accepted > st.pending_n_drafted) {
        st.pending_verify = false;
        st.tail_state_hashes.clear();
        res.ok = false;
        res.committed_pos = st.committed_pos;
        res.state_hash = st.committed_state_hash;
        res.error = "accepted_exceeds_drafted";
        return res;
    }

    const std::uint32_t n_rejected = st.pending_n_drafted - n_accepted;
    const bool crosses_ubatch = st.pending_crosses_ubatch;
    bool used_replay = false;
    bool used_checkpoint = false;

    if (n_rejected > 0U && caps_.has_recurrent_layers) {
        const bool can_checkpoint_restore =
            caps_.supports_full_checkpoint &&
            st.has_checkpoint &&
            n_accepted == 0U &&
            st.checkpoint_pos == st.pre_draft_pos;

        if (crosses_ubatch) {
            if (can_checkpoint_restore) {
                used_checkpoint = true;
            } else if (n_accepted > 0U) {
                // Cross-ubatch partial accept cannot restore to pre_draft_pos + n_accepted via
                // checkpoint or single-ubatch snapshot alone; require replay rollback within depth cap.
                if (caps_.supports_cross_ubatch_rollback &&
                    caps_.supports_replay_rollback &&
                    caps_.max_reject_depth > 0U &&
                    n_rejected <= caps_.max_reject_depth) {
                    used_replay = true;
                } else {
                    st.pending_verify = false;
                    st.tail_state_hashes.clear();
                    res.ok = false;
                    res.committed_pos = st.committed_pos;
                    res.state_hash = st.committed_state_hash;
                    res.error = "recurrent_cross_ubatch_partial_accept_unsupported";
                    return res;
                }
            } else if (!caps_.supports_cross_ubatch_rollback) {
                st.pending_verify = false;
                st.tail_state_hashes.clear();
                res.ok = false;
                res.committed_pos = st.committed_pos;
                res.state_hash = st.committed_state_hash;
                res.error = "recurrent_cross_ubatch_rollback_unsupported";
                return res;
            }
        }

        if (!used_checkpoint && !used_replay) {
            if (!caps_.supports_snapshot_rollback && !caps_.supports_replay_rollback) {
                if (can_checkpoint_restore) {
                    used_checkpoint = true;
                } else {
                    st.pending_verify = false;
                    st.tail_state_hashes.clear();
                    res.ok = false;
                    res.committed_pos = st.committed_pos;
                    res.state_hash = st.committed_state_hash;
                    res.error = "recurrent_rollback_mechanism_unavailable";
                    return res;
                }
            } else if (caps_.max_reject_depth == 0U || n_rejected > caps_.max_reject_depth) {
                if (can_checkpoint_restore) {
                    used_checkpoint = true;
                } else {
                    st.pending_verify = false;
                    st.tail_state_hashes.clear();
                    res.ok = false;
                    res.committed_pos = st.committed_pos;
                    res.state_hash = st.committed_state_hash;
                    res.error = "reject_depth_exceeds_rollback_cap";
                    return res;
                }
            } else if (!caps_.supports_snapshot_rollback && caps_.supports_replay_rollback) {
                used_replay = true;
            }
        }
    }

    if (used_checkpoint) {
        st.committed_pos = st.checkpoint_pos;
        st.committed_state_hash = st.checkpoint_state_hash;
    } else if (n_accepted == 0U) {
        st.committed_pos = st.pre_draft_pos;
        st.committed_state_hash = st.pre_draft_state_hash;
    } else {
        st.committed_pos = st.pre_draft_pos + static_cast<std::int32_t>(n_accepted);
        st.committed_state_hash = st.tail_state_hashes[static_cast<std::size_t>(n_accepted - 1U)];
    }
    st.pending_verify = false;
    st.pending_crosses_ubatch = false;
    st.pending_n_drafted = 0U;
    st.tail_state_hashes.clear();

    res.ok = true;
    res.used_replay = used_replay;
    res.used_checkpoint = used_checkpoint;
    res.committed_pos = st.committed_pos;
    res.state_hash = st.committed_state_hash;
    return res;
}

bool RecurrentSlotRollbackTracker::cancel_slot(std::int32_t slot_id) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return slots_.erase(slot_id) > 0U;
}

bool RecurrentSlotRollbackTracker::slot_state_hash(
    std::int32_t slot_id,
    std::uint64_t * out_hash) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = slots_.find(slot_id);
    if (it == slots_.end()) {
        return false;
    }
    if (out_hash) {
        *out_hash = it->second.committed_state_hash;
    }
    return true;
}

bool RecurrentSlotRollbackTracker::slot_committed_pos(
    std::int32_t slot_id,
    std::int32_t * out_pos) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = slots_.find(slot_id);
    if (it == slots_.end()) {
        return false;
    }
    if (out_pos) {
        *out_pos = it->second.committed_pos;
    }
    return true;
}

bool RecurrentSlotRollbackTracker::slot_has_pending_tail(std::int32_t slot_id) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = slots_.find(slot_id);
    if (it == slots_.end()) {
        return false;
    }
    return it->second.pending_verify;
}

std::size_t RecurrentSlotRollbackTracker::active_slot_count() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return slots_.size();
}

} // namespace ppr
