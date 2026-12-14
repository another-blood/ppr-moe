#include "ppr/spec_adaptive_draft.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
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

} // namespace ppr
