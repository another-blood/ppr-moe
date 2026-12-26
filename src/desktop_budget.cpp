#include "ppr/desktop_budget.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <aclapi.h>
#endif

namespace ppr {
namespace {

constexpr std::uint64_t kMiB = 1ULL << 20;
constexpr std::uint64_t kGiB = 1ULL << 30;
constexpr std::uint64_t k64MiB = 64ULL * kMiB;

constexpr std::uint64_t sat_sub(std::uint64_t a, std::uint64_t b) noexcept {
    return (a > b) ? (a - b) : 0ULL;
}

constexpr std::uint64_t sat_add(std::uint64_t a, std::uint64_t b) noexcept {
    return (a > std::numeric_limits<std::uint64_t>::max() - b)
        ? std::numeric_limits<std::uint64_t>::max()
        : (a + b);
}

// Deterministic overflow-safe nearest 64 MiB rounding of (total_bytes * permille / 1000).
constexpr std::uint64_t round_64mib_permille(std::uint64_t total_bytes, std::uint64_t permille) noexcept {
    constexpr std::uint64_t kDen = 1000ULL;
    const std::uint64_t blocks_q = total_bytes / k64MiB;
    const std::uint64_t rem_bytes = total_bytes % k64MiB;
    const std::uint64_t q_hi = blocks_q / kDen;
    const std::uint64_t q_lo = blocks_q % kDen;
    const std::uint64_t whole_blocks = q_hi * permille;
    const std::uint64_t frac_num = q_lo * permille * k64MiB + rem_bytes * permille;
    const std::uint64_t extra_blocks = (frac_num + (kDen * (k64MiB / 2ULL))) / (kDen * k64MiB);
    const std::uint64_t total_blocks = sat_add(whole_blocks, extra_blocks);
    constexpr std::uint64_t kMaxBlocks = std::numeric_limits<std::uint64_t>::max() / k64MiB;
    return (total_blocks >= kMaxBlocks) ? std::numeric_limits<std::uint64_t>::max() : (total_blocks * k64MiB);
}

constexpr std::uint64_t apply_signed_offset_and_clamp(std::uint64_t base_bytes,
                                                      std::int64_t offset_bytes,
                                                      std::uint64_t lo_bytes,
                                                      std::uint64_t hi_bytes) noexcept {
    std::uint64_t shifted = 0ULL;
    if (offset_bytes >= 0) {
        shifted = sat_add(base_bytes, static_cast<std::uint64_t>(offset_bytes));
    } else {
        const std::uint64_t mag = static_cast<std::uint64_t>(-offset_bytes);
        shifted = sat_sub(base_bytes, mag);
    }
    const std::uint64_t eff_lo = (lo_bytes < hi_bytes) ? lo_bytes : hi_bytes;
    if (shifted < eff_lo) {
        return eff_lo;
    }
    if (shifted > hi_bytes) {
        return hi_bytes;
    }
    return shifted;
}

constexpr UmaHeadroomTier normalize_effective_tier(UmaHeadroomTier tier) noexcept {
    return (tier == UmaHeadroomTier::Auto) ? UmaHeadroomTier::Medium : tier;
}

constexpr int uma_headroom_tier_strictness(UmaHeadroomTier tier) noexcept {
    switch (normalize_effective_tier(tier)) {
        case UmaHeadroomTier::Low:    return 1;
        case UmaHeadroomTier::Medium: return 2;
        case UmaHeadroomTier::High:   return 3;
        case UmaHeadroomTier::Auto:   return 2;
    }
    return 2;
}

constexpr int uma_platform_conservative_rank(UmaBudgetPlatform platform) noexcept {
    switch (platform) {
        case UmaBudgetPlatform::DiscreteGpu:       return 0;
        case UmaBudgetPlatform::AppleSiliconUma:   return 1;
        case UmaBudgetPlatform::LinuxDesktopUma:   return 2;
        case UmaBudgetPlatform::OtherUma:          return 3;
        case UmaBudgetPlatform::WindowsDesktopUma: return 4;
        case UmaBudgetPlatform::AndroidMobileUma:  return 5;
    }
    return 0;
}

const char * format_uma_ratio_tier_name(UmaBudgetPlatform platform, UmaHeadroomTier eff_tier) noexcept {
    switch (eff_tier) {
        case UmaHeadroomTier::Low:
            switch (platform) {
                case UmaBudgetPlatform::AppleSiliconUma:   return "uma_ratio_low_apple_silicon";
                case UmaBudgetPlatform::LinuxDesktopUma:   return "uma_ratio_low_linux_desktop";
                case UmaBudgetPlatform::WindowsDesktopUma: return "uma_ratio_low_windows_desktop";
                case UmaBudgetPlatform::AndroidMobileUma:  return "uma_ratio_low_android_mobile";
                case UmaBudgetPlatform::OtherUma:          return "uma_ratio_low_other";
                case UmaBudgetPlatform::DiscreteGpu:       return "discrete_gpu";
            }
            return "uma_ratio_low_other";
        case UmaHeadroomTier::High:
            switch (platform) {
                case UmaBudgetPlatform::AppleSiliconUma:   return "uma_ratio_high_apple_silicon";
                case UmaBudgetPlatform::LinuxDesktopUma:   return "uma_ratio_high_linux_desktop";
                case UmaBudgetPlatform::WindowsDesktopUma: return "uma_ratio_high_windows_desktop";
                case UmaBudgetPlatform::AndroidMobileUma:  return "uma_ratio_high_android_mobile";
                case UmaBudgetPlatform::OtherUma:          return "uma_ratio_high_other";
                case UmaBudgetPlatform::DiscreteGpu:       return "discrete_gpu";
            }
            return "uma_ratio_high_other";
        case UmaHeadroomTier::Auto:
        case UmaHeadroomTier::Medium:
            switch (platform) {
                case UmaBudgetPlatform::AppleSiliconUma:   return "uma_ratio_medium_apple_silicon";
                case UmaBudgetPlatform::LinuxDesktopUma:   return "uma_ratio_medium_linux_desktop";
                case UmaBudgetPlatform::WindowsDesktopUma: return "uma_ratio_medium_windows_desktop";
                case UmaBudgetPlatform::AndroidMobileUma:  return "uma_ratio_medium_android_mobile";
                case UmaBudgetPlatform::OtherUma:          return "uma_ratio_medium_other";
                case UmaBudgetPlatform::DiscreteGpu:       return "discrete_gpu";
            }
            return "uma_ratio_medium_other";
    }
    return "uma_ratio_medium_other";
}

bool ascii_eq_ci_local(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0u; i < a.size(); ++i) {
        char ca = a[i];
        char cb = b[i];
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
        if (ca != cb) {
            return false;
        }
    }
    return true;
}

void push_unique_code(std::vector<std::string> & dst, const std::string & code) {
    if (std::find(dst.begin(), dst.end(), code) == dst.end()) {
        dst.push_back(code);
    }
}

void apply_single_permission(PolicyPermissionState & slot,
                             bool requested_val,
                             PolicySourceTrust trust,
                             const std::string & source_label,
                             const std::string & field_desc,
                             std::vector<std::string> & denied_diags) {
    if (!requested_val) {
        // ExplicitDeny (false) is always permitted (tighten-only) and acts as an absorbing element.
        slot = PolicyPermissionState::ExplicitDeny;
        return;
    }
    if (trust == PolicySourceTrust::UntrustedUser) {
        push_unique_code(
            denied_diags,
            "policy_self_grant_denied:" + field_desc + ":" + source_label);
        return;
    }
    // Trusted grant cannot override an existing ExplicitDeny (false is absorbing).
    if (slot != PolicyPermissionState::ExplicitDeny) {
        slot = PolicyPermissionState::TrustedAllow;
    }
}

struct GuardResolution {
    bool gui_delta_active = true;
    bool guard_forced_on = false;
    bool headless_override_applied = false;
    bool legacy_compat_exemption_used = false;
    std::string reason;
    std::vector<std::string> warnings;
};

GuardResolution resolve_gui_delta_activation(
    DisplayProbeState display_state,
    const DeviceGuardUserRequest & req,
    PolicyPermissionState allow_headless_override,
    const std::string & stable_device_id) {
    GuardResolution g{};
    if (req.global_hard_lock_overrode_device_relax) {
        push_unique_code(g.warnings, "global_guard_lock_overrides_device_relax");
    }

    if (req.guard_mode == DesktopVramGuardMode::always_on) {
        g.gui_delta_active = true;
        if (display_state == DisplayProbeState::ConfirmedHeadless) {
            g.guard_forced_on = true;
            g.reason = "forced_on_headless";
        } else if (display_state == DisplayProbeState::Active) {
            g.reason = "explicit_on_active";
        } else {
            g.reason = "explicit_on_unknown";
        }
        return g;
    }

    if (req.guard_mode == DesktopVramGuardMode::auto_detect) {
        if (display_state == DisplayProbeState::ConfirmedHeadless) {
            g.gui_delta_active = false;
            g.reason = "confirmed_headless_no_gui_delta";
        } else if (display_state == DisplayProbeState::Active) {
            g.gui_delta_active = true;
            g.reason = "display_active_protected";
        } else {
            g.gui_delta_active = true;
            g.reason = "display_unknown_conservative_protected";
        }
        return g;
    }

    // req.guard_mode == DesktopVramGuardMode::off
    if (display_state == DisplayProbeState::ConfirmedHeadless) {
        g.gui_delta_active = false;
        g.reason = "confirmed_headless_guard_off";
        return g;
    }

    const std::string id_tag = stable_device_id.empty() ? std::string("unspecified") : stable_device_id;

    if (display_state == DisplayProbeState::Active) {
        if (allow_headless_override == PolicyPermissionState::TrustedAllow) {
            g.gui_delta_active = false;
            g.headless_override_applied = true;
            g.reason = "trusted_override_active_device(" + id_tag + ")";
            push_unique_code(g.warnings, "desktop_guard_overridden_active");
            return g;
        }
        if (allow_headless_override == PolicyPermissionState::ExplicitDeny) {
            g.gui_delta_active = true;
            g.reason = "active_override_blocked_by_policy(" + id_tag + ")";
            push_unique_code(g.warnings, "desktop_guard_override_blocked_by_policy");
            return g;
        }
        // Policy Unset:
        if (req.guard_from_legacy_entrypoint) {
            // Backward compatibility exemption ONLY on confirmed Active devices for legacy .cfg / env.
            g.gui_delta_active = false;
            g.legacy_compat_exemption_used = true;
            g.reason = "legacy_compat_override_active(" + id_tag + ")";
            push_unique_code(g.warnings, "legacy_compat_desktop_guard_override");
            return g;
        }
        g.gui_delta_active = true;
        g.reason = "active_override_requires_trusted_policy(" + id_tag + ")";
        push_unique_code(g.warnings, "desktop_guard_override_requires_policy");
        return g;
    }

    // display_state == DisplayProbeState::Unknown
    if (allow_headless_override == PolicyPermissionState::TrustedAllow) {
        g.gui_delta_active = false;
        g.headless_override_applied = true;
        g.reason = "trusted_override_unknown_device(" + id_tag + ")";
        push_unique_code(g.warnings, "unknown_device_guard_overridden");
        return g;
    }
    if (allow_headless_override == PolicyPermissionState::ExplicitDeny) {
        g.gui_delta_active = true;
        g.reason = "unknown_override_blocked_by_policy(" + id_tag + ")";
        push_unique_code(g.warnings, "desktop_guard_override_blocked_by_policy");
        return g;
    }
    // Policy Unset on Unknown: ALWAYS blocked across both new TOML and legacy entrypoints.
    g.gui_delta_active = true;
    g.reason = "unknown_device_protected_no_policy(" + id_tag + ")";
    push_unique_code(g.warnings, "unknown_device_guard_override_blocked");
    return g;
}

} // namespace

const char * policy_permission_state_name(PolicyPermissionState state) noexcept {
    switch (state) {
        case PolicyPermissionState::Unset:        return "unset";
        case PolicyPermissionState::ExplicitDeny: return "false";
        case PolicyPermissionState::TrustedAllow: return "true";
    }
    return "unset";
}

const char * policy_source_trust_name(PolicySourceTrust trust) noexcept {
    switch (trust) {
        case PolicySourceTrust::UntrustedUser: return "untrusted_user";
        case PolicySourceTrust::TrustedSystem: return "trusted_system";
        case PolicySourceTrust::TrustedHost:   return "trusted_host";
    }
    return "untrusted_user";
}

const char * uma_budget_platform_name(UmaBudgetPlatform platform) noexcept {
    switch (platform) {
        case UmaBudgetPlatform::LinuxDesktopUma:   return "linux_desktop_uma";
        case UmaBudgetPlatform::AppleSiliconUma:   return "apple_silicon_uma";
        case UmaBudgetPlatform::AndroidMobileUma:  return "android_mobile_uma";
        case UmaBudgetPlatform::WindowsDesktopUma: return "windows_desktop_uma";
        case UmaBudgetPlatform::OtherUma:          return "other_uma";
        case UmaBudgetPlatform::DiscreteGpu:       return "discrete_gpu";
    }
    return "discrete_gpu";
}

const char * uma_headroom_tier_name(UmaHeadroomTier tier) noexcept {
    switch (tier) {
        case UmaHeadroomTier::Auto:   return "auto";
        case UmaHeadroomTier::Low:    return "low";
        case UmaHeadroomTier::Medium: return "medium";
        case UmaHeadroomTier::High:   return "high";
    }
    return "auto";
}

bool parse_uma_headroom_tier(std::string_view raw, UmaHeadroomTier & out) noexcept {
    while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t' || raw.front() == '\r' || raw.front() == '\n')) {
        raw.remove_prefix(1u);
    }
    while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t' || raw.back() == '\r' || raw.back() == '\n')) {
        raw.remove_suffix(1u);
    }
    if (ascii_eq_ci_local(raw, "auto")) {
        out = UmaHeadroomTier::Auto;
        return true;
    }
    if (ascii_eq_ci_local(raw, "low")) {
        out = UmaHeadroomTier::Low;
        return true;
    }
    if (ascii_eq_ci_local(raw, "medium")) {
        out = UmaHeadroomTier::Medium;
        return true;
    }
    if (ascii_eq_ci_local(raw, "high")) {
        out = UmaHeadroomTier::High;
        return true;
    }
    return false;
}

const char * watermark_recovery_action_name(WatermarkRecoveryAction action) noexcept {
    switch (action) {
        case WatermarkRecoveryAction::Continue:              return "continue";
        case WatermarkRecoveryAction::PauseAndContextReload: return "pause_and_context_reload_g4";
        case WatermarkRecoveryAction::PauseAndModelReload:   return "pause_and_model_reload_g5";
        case WatermarkRecoveryAction::StopDeviceAndReclaim:  return "stop_device_and_reclaim_g5";
    }
    return "continue";
}

UmaCapacityTierSpec lookup_uma_capacity_tier(UmaBudgetPlatform platform,
                                             std::uint64_t total_bytes,
                                             UmaHeadroomTier tier) noexcept {
    if (platform == UmaBudgetPlatform::DiscreteGpu) {
        return UmaCapacityTierSpec{
            "discrete_gpu", false, 0.0, 0ULL, 0ULL, 0ULL, 0LL, 0LL, 0LL, "discrete_gpu"
        };
    }

    const UmaHeadroomTier eff_tier = normalize_effective_tier(tier);

    // Tier ratios (permille), bounds, and default total-RAM percentage cap (omitted when T >= 96 GiB).
    std::uint64_t floor_pm = 80ULL;
    std::uint64_t floor_lo = 1ULL * kGiB;
    std::uint64_t floor_hi = 3ULL * kGiB;
    std::uint64_t gui_pm   = 40ULL;
    std::uint64_t gui_lo   = 512ULL * kMiB;
    std::uint64_t gui_hi   = 2ULL * kGiB;
    std::uint64_t uma_pm   = 110ULL;
    std::uint64_t uma_lo   = 1536ULL * kMiB;
    std::uint64_t uma_hi   = 3584ULL * kMiB;
    double        pct_def  = 88.0;

    if (eff_tier == UmaHeadroomTier::Low) {
        floor_pm = 50ULL;  floor_lo = 1ULL * kGiB;    floor_hi = 2ULL * kGiB;
        gui_pm   = 25ULL;  gui_lo   = 256ULL * kMiB;  gui_hi   = 1ULL * kGiB;
        uma_pm   = 70ULL;  uma_lo   = 1280ULL * kMiB; uma_hi   = 2560ULL * kMiB;
        pct_def  = 92.0;
    } else if (eff_tier == UmaHeadroomTier::High) {
        floor_pm = 120ULL; floor_lo = 1536ULL * kMiB; floor_hi = 4ULL * kGiB;
        gui_pm   = 60ULL;  gui_lo   = 768ULL * kMiB;  gui_hi   = 3ULL * kGiB;
        uma_pm   = 160ULL; uma_lo   = 2ULL * kGiB;    uma_hi   = 4608ULL * kMiB;
        pct_def  = 82.0;
    }

    // Built-in signed platform offsets and non-breachable absolute lower bounds.
    std::int64_t  off_floor     = 0LL;
    std::int64_t  off_gui       = 0LL;
    std::int64_t  off_uma       = 0LL;
    std::uint64_t abs_min_floor = 1ULL * kGiB;
    std::uint64_t abs_min_gui   = 256ULL * kMiB;

    switch (platform) {
        case UmaBudgetPlatform::AppleSiliconUma:
            off_floor     = -static_cast<std::int64_t>(128ULL * kMiB);
            off_gui       = -static_cast<std::int64_t>(256ULL * kMiB);
            off_uma       = -static_cast<std::int64_t>(256ULL * kMiB);
            abs_min_floor = 1ULL * kGiB;
            abs_min_gui   = 256ULL * kMiB;
            break;
        case UmaBudgetPlatform::LinuxDesktopUma:
            off_floor     = 0LL;
            off_gui       = 0LL;
            off_uma       = 0LL;
            abs_min_floor = 1ULL * kGiB;
            abs_min_gui   = 256ULL * kMiB;
            break;
        case UmaBudgetPlatform::WindowsDesktopUma:
            off_floor     = static_cast<std::int64_t>(256ULL * kMiB);
            off_gui       = static_cast<std::int64_t>(256ULL * kMiB);
            off_uma       = static_cast<std::int64_t>(512ULL * kMiB);
            abs_min_floor = 1280ULL * kMiB;
            abs_min_gui   = 512ULL * kMiB;
            break;
        case UmaBudgetPlatform::AndroidMobileUma:
            off_floor     = static_cast<std::int64_t>(512ULL * kMiB);
            off_gui       = 0LL;
            off_uma       = static_cast<std::int64_t>(768ULL * kMiB);
            abs_min_floor = (eff_tier == UmaHeadroomTier::Low) ? (1280ULL * kMiB) : (1536ULL * kMiB);
            abs_min_gui   = 512ULL * kMiB;
            break;
        case UmaBudgetPlatform::OtherUma:
        case UmaBudgetPlatform::DiscreteGpu:
            off_floor     = static_cast<std::int64_t>(128ULL * kMiB);
            off_gui       = static_cast<std::int64_t>(128ULL * kMiB);
            off_uma       = static_cast<std::int64_t>(256ULL * kMiB);
            abs_min_floor = 1ULL * kGiB;
            abs_min_gui   = 512ULL * kMiB;
            break;
    }

    const std::uint64_t hard_floor = apply_signed_offset_and_clamp(
        round_64mib_permille(total_bytes, floor_pm),
        off_floor,
        std::max(floor_lo, abs_min_floor),
        floor_hi);
    const std::uint64_t gui_delta = apply_signed_offset_and_clamp(
        round_64mib_permille(total_bytes, gui_pm),
        off_gui,
        std::max(gui_lo, abs_min_gui),
        gui_hi);
    std::uint64_t uma_res = apply_signed_offset_and_clamp(
        round_64mib_permille(total_bytes, uma_pm),
        off_uma,
        uma_lo,
        uma_hi);
    if (uma_res < hard_floor) {
        uma_res = hard_floor;
    }

    const bool has_pct = (total_bytes < 96ULL * kGiB);
    return UmaCapacityTierSpec{
        format_uma_ratio_tier_name(platform, eff_tier),
        has_pct,
        has_pct ? pct_def : 0.0,
        hard_floor,
        uma_res,
        gui_delta,
        off_floor,
        off_gui,
        off_uma,
        kUmaTierFormulaVersion,
    };
}

std::uint64_t delta_from_total_pct(std::uint64_t total_bytes,
                                   std::uint64_t used_bytes,
                                   double pct) noexcept {
    if (total_bytes == 0ULL || !std::isfinite(pct) || pct <= 0.0) {
        return 0ULL;
    }
    if (pct >= 100.0) {
        return sat_sub(total_bytes, used_bytes);
    }
    // Exact scaled integer path for percentages with <= 2 decimal places (avoids double precision drift).
    const double scaled_100 = pct * 100.0;
    const double rounded_100 = std::llround(scaled_100);
    std::uint64_t target_total = 0ULL;
    if (std::fabs(scaled_100 - rounded_100) < 1e-9 && rounded_100 >= 0.0 && rounded_100 <= 10000.0) {
        const std::uint64_t bps = static_cast<std::uint64_t>(rounded_100);
        const std::uint64_t q = total_bytes / 10000ULL;
        const std::uint64_t r = total_bytes % 10000ULL;
        target_total = sat_add(q * bps, (r * bps) / 10000ULL);
    } else {
        const long double raw = std::floor(
            static_cast<long double>(total_bytes) * (static_cast<long double>(pct) / 100.0L));
        if (raw <= 0.0L) {
            target_total = 0ULL;
        } else if (raw >= static_cast<long double>(std::numeric_limits<std::uint64_t>::max())) {
            target_total = std::numeric_limits<std::uint64_t>::max();
        } else {
            target_total = static_cast<std::uint64_t>(raw);
        }
    }
    return sat_sub(target_total, used_bytes);
}

void DesktopPolicyLockTable::apply_policy_layer(
    PolicySourceTrust trust,
    const std::string & source_label,
    std::optional<bool> global_headless,
    std::optional<bool> global_uma_relax,
    const std::map<std::string, DesktopPolicyLockDeviceEntry> & per_device) {
    if (global_headless.has_value()) {
        apply_single_permission(
            global_allow_headless_override,
            *global_headless,
            trust,
            source_label,
            "allow_headless_override",
            self_grant_denied_diagnostics);
    }
    if (global_uma_relax.has_value()) {
        apply_single_permission(
            global_allow_uma_relax,
            *global_uma_relax,
            trust,
            source_label,
            "allow_uma_relax",
            self_grant_denied_diagnostics);
    }
    for (const auto & [raw_dev_id, entry] : per_device) {
        const std::string cid = canonicalize_stable_device_id(raw_dev_id);
        if (cid.empty()) {
            continue;
        }
        if (entry.allow_headless_override.has_value()) {
            if (*entry.allow_headless_override &&
                global_allow_headless_override == PolicyPermissionState::ExplicitDeny) {
                push_unique_code(
                    self_grant_denied_diagnostics,
                    "policy_global_false_dominates:device." + cid + ".allow_headless_override:" + source_label);
            }
            apply_single_permission(
                per_device_allow_headless_override[cid],
                *entry.allow_headless_override,
                trust,
                source_label,
                "device." + cid + ".allow_headless_override",
                self_grant_denied_diagnostics);
        }
        if (entry.allow_uma_relax.has_value()) {
            if (*entry.allow_uma_relax &&
                global_allow_uma_relax == PolicyPermissionState::ExplicitDeny) {
                push_unique_code(
                    self_grant_denied_diagnostics,
                    "policy_global_false_dominates:device." + cid + ".allow_uma_relax:" + source_label);
            }
            apply_single_permission(
                per_device_allow_uma_relax[cid],
                *entry.allow_uma_relax,
                trust,
                source_label,
                "device." + cid + ".allow_uma_relax",
                self_grant_denied_diagnostics);
        }
    }
}

PolicyPermissionState DesktopPolicyLockTable::effective_allow_headless_override(
    std::string_view stable_device_id) const noexcept {
    // Global false is an absorbing element dominating every per-device entry.
    if (global_allow_headless_override == PolicyPermissionState::ExplicitDeny) {
        return PolicyPermissionState::ExplicitDeny;
    }
    try {
        const std::string cid = canonicalize_stable_device_id(stable_device_id);
        if (!cid.empty()) {
            const auto it = per_device_allow_headless_override.find(cid);
            if (it != per_device_allow_headless_override.end()) {
                if (it->second == PolicyPermissionState::ExplicitDeny) {
                    return PolicyPermissionState::ExplicitDeny;
                }
                if (it->second == PolicyPermissionState::TrustedAllow) {
                    return PolicyPermissionState::TrustedAllow;
                }
            }
        }
    } catch (...) {
        return PolicyPermissionState::Unset;
    }
    return global_allow_headless_override;
}

PolicyPermissionState DesktopPolicyLockTable::effective_allow_uma_relax(
    std::string_view stable_device_id) const noexcept {
    // Global false is an absorbing element dominating every per-device entry.
    if (global_allow_uma_relax == PolicyPermissionState::ExplicitDeny) {
        return PolicyPermissionState::ExplicitDeny;
    }
    try {
        const std::string cid = canonicalize_stable_device_id(stable_device_id);
        if (!cid.empty()) {
            const auto it = per_device_allow_uma_relax.find(cid);
            if (it != per_device_allow_uma_relax.end()) {
                if (it->second == PolicyPermissionState::ExplicitDeny) {
                    return PolicyPermissionState::ExplicitDeny;
                }
                if (it->second == PolicyPermissionState::TrustedAllow) {
                    return PolicyPermissionState::TrustedAllow;
                }
            }
        }
    } catch (...) {
        return PolicyPermissionState::Unset;
    }
    return global_allow_uma_relax;
}

namespace {

#ifndef _WIN32
// Walks every component from "/" down to the final file using openat(..., O_NOFOLLOW)
// so neither the leaf nor any ancestor directory can be a symlink or user-writable.
// On success with TrustedSystem, if out_verified_fd != nullptr, transfers ownership of the
// verified open file descriptor to *out_verified_fd (eliminating TOCTOU races).
PolicySourceTrust open_and_verify_posix_policy_fd(const std::string & path,
                                                  int * out_verified_fd,
                                                  const char ** out_reason) noexcept {
    if (out_verified_fd) {
        *out_verified_fd = -1;
    }
    if (path.empty()) {
        *out_reason = "empty_policy_path";
        return PolicySourceTrust::UntrustedUser;
    }
    if (path.front() != '/') {
        *out_reason = "policy_relative_path_untrusted";
        return PolicySourceTrust::UntrustedUser;
    }

    std::vector<std::string> comps;
    try {
        std::size_t pos = 0u;
        while (pos < path.size()) {
            while (pos < path.size() && path[pos] == '/') {
                ++pos;
            }
            if (pos >= path.size()) {
                break;
            }
            const std::size_t next = path.find('/', pos);
            const std::string seg = (next == std::string::npos)
                ? path.substr(pos)
                : path.substr(pos, next - pos);
            if (seg == "." || seg == "..") {
                *out_reason = "policy_noncanonical_path_untrusted";
                return PolicySourceTrust::UntrustedUser;
            }
            comps.push_back(seg);
            if (next == std::string::npos) {
                break;
            }
            pos = next + 1u;
        }
    } catch (...) {
        *out_reason = "policy_path_parse_error";
        return PolicySourceTrust::UntrustedUser;
    }

    if (comps.empty() || path.back() == '/') {
        *out_reason = "policy_not_regular_file";
        return PolicySourceTrust::UntrustedUser;
    }

    int cur_dir_fd = ::open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (cur_dir_fd < 0) {
        *out_reason = "policy_root_open_failed";
        return PolicySourceTrust::UntrustedUser;
    }
    struct stat rst{};
    if (::fstat(cur_dir_fd, &rst) != 0 || !S_ISDIR(rst.st_mode) ||
        rst.st_uid != 0 || (rst.st_mode & (S_IWOTH | S_IWGRP)) != 0) {
        ::close(cur_dir_fd);
        *out_reason = "policy_ancestor_dir_untrusted";
        return PolicySourceTrust::UntrustedUser;
    }

    for (std::size_t i = 0u; i + 1u < comps.size(); ++i) {
        errno = 0;
        const int next_fd = ::openat(
            cur_dir_fd, comps[i].c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        if (next_fd < 0) {
            const int err = errno;
            if (err == ELOOP) {
                *out_reason = "policy_ancestor_symlink_untrusted";
            } else if (err == ENOTDIR) {
                // Linux returns ENOTDIR (POSIX allows ELOOP or ENOTDIR) for O_DIRECTORY|O_NOFOLLOW on symlinks.
                struct stat lst{};
                if (::fstatat(cur_dir_fd, comps[i].c_str(), &lst, AT_SYMLINK_NOFOLLOW) == 0 &&
                    S_ISLNK(lst.st_mode)) {
                    *out_reason = "policy_ancestor_symlink_untrusted";
                } else {
                    *out_reason = "policy_ancestor_not_dir";
                }
            } else {
                *out_reason = "policy_ancestor_open_failed";
            }
            ::close(cur_dir_fd);
            return PolicySourceTrust::UntrustedUser;
        }
        ::close(cur_dir_fd);
        struct stat dst{};
        if (::fstat(next_fd, &dst) != 0 || !S_ISDIR(dst.st_mode) ||
            dst.st_uid != 0 || (dst.st_mode & (S_IWOTH | S_IWGRP)) != 0) {
            ::close(next_fd);
            *out_reason = "policy_ancestor_dir_untrusted";
            return PolicySourceTrust::UntrustedUser;
        }
        cur_dir_fd = next_fd;
    }

    errno = 0;
    const int leaf_fd = ::openat(
        cur_dir_fd, comps.back().c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    ::close(cur_dir_fd);
    if (leaf_fd < 0) {
        const int err = errno;
        if (err == ELOOP) {
            *out_reason = "policy_symlink_untrusted";
        } else {
            *out_reason = "policy_stat_failed";
        }
        return PolicySourceTrust::UntrustedUser;
    }

    struct stat st{};
    if (::fstat(leaf_fd, &st) != 0) {
        ::close(leaf_fd);
        *out_reason = "policy_stat_failed";
        return PolicySourceTrust::UntrustedUser;
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(leaf_fd);
        *out_reason = "policy_not_regular_file";
        return PolicySourceTrust::UntrustedUser;
    }
    if (st.st_uid != 0) {
        ::close(leaf_fd);
        *out_reason = "policy_not_root_owned";
        return PolicySourceTrust::UntrustedUser;
    }
    if ((st.st_mode & (S_IWOTH | S_IWGRP)) != 0) {
        ::close(leaf_fd);
        *out_reason = "policy_group_or_world_writable";
        return PolicySourceTrust::UntrustedUser;
    }

    if (out_verified_fd) {
        *out_verified_fd = leaf_fd;
    } else {
        ::close(leaf_fd);
    }
    *out_reason = "posix_root_protected_system_policy";
    return PolicySourceTrust::TrustedSystem;
}
#else
bool verify_windows_handle_admin_acl(HANDLE hFile,
                                     const char ** out_reason,
                                     bool check_delete_only_ancestor = false) noexcept {
    PSID owner_sid = nullptr;
    PACL dacl = nullptr;
    PSECURITY_DESCRIPTOR sd = nullptr;
    const DWORD rc = ::GetSecurityInfo(
        hFile,
        SE_FILE_OBJECT,
        OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
        &owner_sid,
        nullptr,
        &dacl,
        nullptr,
        &sd);
    if (rc != ERROR_SUCCESS || sd == nullptr || owner_sid == nullptr || dacl == nullptr) {
        if (sd) {
            ::LocalFree(sd);
        }
        *out_reason = "windows_acl_query_failed";
        return false;
    }

    auto make_wk_sid = [](WELL_KNOWN_SID_TYPE type, BYTE (&buf)[SECURITY_MAX_SID_SIZE]) noexcept -> PSID {
        DWORD sz = SECURITY_MAX_SID_SIZE;
        return ::CreateWellKnownSid(type, nullptr, buf, &sz) ? reinterpret_cast<PSID>(buf) : nullptr;
    };

    BYTE admin_buf[SECURITY_MAX_SID_SIZE]{};
    BYTE system_buf[SECURITY_MAX_SID_SIZE]{};
    PSID admin_sid  = make_wk_sid(WinBuiltinAdministratorsSid, admin_buf);
    PSID system_sid = make_wk_sid(WinLocalSystemSid, system_buf);

    const bool owner_ok =
        (admin_sid != nullptr && ::EqualSid(owner_sid, admin_sid)) ||
        (system_sid != nullptr && ::EqualSid(owner_sid, system_sid));
    if (!owner_ok) {
        ::LocalFree(sd);
        *out_reason = "windows_policy_owner_untrusted";
        return false;
    }

    ACL_SIZE_INFORMATION acl_info{};
    if (!::GetAclInformation(dacl, &acl_info, sizeof(acl_info), AclSizeInformation)) {
        ::LocalFree(sd);
        *out_reason = "windows_acl_info_failed";
        return false;
    }

    constexpr DWORD kFullWriteMask =
        FILE_WRITE_DATA | FILE_APPEND_DATA | FILE_WRITE_EA | FILE_WRITE_ATTRIBUTES |
        FILE_ADD_SUBDIRECTORY | FILE_DELETE_CHILD | DELETE |
        WRITE_DAC | WRITE_OWNER | GENERIC_WRITE | GENERIC_ALL;
    constexpr DWORD kAncestorSwapMask =
        FILE_DELETE_CHILD | DELETE | WRITE_DAC | WRITE_OWNER | GENERIC_WRITE | GENERIC_ALL;
    const DWORD write_mask = check_delete_only_ancestor ? kAncestorSwapMask : kFullWriteMask;
    for (DWORD i = 0; i < acl_info.AceCount; ++i) {
        LPVOID ace_ptr = nullptr;
        if (!::GetAce(dacl, i, &ace_ptr) || ace_ptr == nullptr) {
            ::LocalFree(sd);
            *out_reason = "windows_acl_entry_read_failed";
            return false;
        }
        const auto * hdr = static_cast<const ACE_HEADER *>(ace_ptr);
        if (hdr->AceType == ACCESS_ALLOWED_ACE_TYPE) {
            const auto * allow_ace = static_cast<const ACCESS_ALLOWED_ACE *>(ace_ptr);
            if ((allow_ace->Mask & write_mask) != 0) {
                PSID ace_sid = reinterpret_cast<PSID>(const_cast<DWORD *>(&allow_ace->SidStart));
                const bool allowed_writer =
                    (admin_sid != nullptr && ::EqualSid(ace_sid, admin_sid)) ||
                    (system_sid != nullptr && ::EqualSid(ace_sid, system_sid));
                if (!allowed_writer) {
                    ::LocalFree(sd);
                    *out_reason = check_delete_only_ancestor
                        ? "windows_policy_ancestor_writable_by_non_admin"
                        : "windows_policy_writable_by_non_admin";
                    return false;
                }
            }
        }
    }

    ::LocalFree(sd);
    return true;
}

std::string windows_system_policy_dir_prefix() {
    char sys_dir[MAX_PATH]{};
    const UINT sys_len = ::GetSystemDirectoryA(sys_dir, static_cast<UINT>(sizeof(sys_dir)));
    if (sys_len >= 2u && sys_dir[1] == ':') {
        return std::string(1u, sys_dir[0]) + ":\\ProgramData\\ppr\\";
    }
    return std::string("C:\\ProgramData\\ppr\\");
}

PolicySourceTrust open_and_verify_windows_policy_handle(const std::string & path,
                                                        HANDLE * out_verified_handle,
                                                        const char ** out_reason) noexcept {
    if (out_verified_handle) {
        *out_verified_handle = INVALID_HANDLE_VALUE;
    }
    if (path.empty()) {
        *out_reason = "empty_policy_path";
        return PolicySourceTrust::UntrustedUser;
    }
    try {
        if (path.find("..") != std::string::npos) {
            *out_reason = "windows_noncanonical_path_untrusted";
            return PolicySourceTrust::UntrustedUser;
        }
        char full_buf[MAX_PATH * 4]{};
        const DWORD full_len = ::GetFullPathNameA(path.c_str(), static_cast<DWORD>(sizeof(full_buf)), full_buf, nullptr);
        if (full_len == 0 || full_len >= sizeof(full_buf)) {
            *out_reason = "windows_fullpath_failed";
            return PolicySourceTrust::UntrustedUser;
        }
        std::string norm_path(full_buf, full_len);
        // Reject Alternate Data Streams (e.g. "C:\ProgramData\ppr\policy.toml:stream").
        if (norm_path.size() > 2u && norm_path.find(':', 2u) != std::string::npos) {
            *out_reason = "windows_policy_ads_untrusted";
            return PolicySourceTrust::UntrustedUser;
        }

        // Derive system ProgramData root from OS system directory (never from user-spoofable env vars).
        const std::string pd_prefix = windows_system_policy_dir_prefix();

        auto to_lower_win = [](std::string s) {
            for (char & c : s) {
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
                if (c == '/') c = '\\';
            }
            return s;
        };
        const std::string lower_path = to_lower_win(norm_path);
        const std::string lower_prefix = to_lower_win(pd_prefix);
        if (lower_path.size() <= lower_prefix.size() ||
            lower_path.compare(0u, lower_prefix.size(), lower_prefix) != 0) {
            *out_reason = "windows_user_path_untrusted";
            return PolicySourceTrust::UntrustedUser;
        }

        // Verify no ancestor directory from drive root down to file is a reparse point,
        // prevent rename-swap on <SysDrive>\ProgramData, and enforce strict admin/SYSTEM ACL on
        // <SysDrive>\ProgramData\ppr and every subdirectory beneath it.
        std::size_t scan = 3u; // after "C:\"
        while (scan < norm_path.size()) {
            const std::size_t sep = norm_path.find('\\', scan);
            const std::string prefix = (sep == std::string::npos) ? norm_path : norm_path.substr(0u, sep);
            const DWORD attrs = ::GetFileAttributesA(prefix.c_str());
            if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
                *out_reason = "windows_policy_reparse_point_untrusted";
                return PolicySourceTrust::UntrustedUser;
            }
            if (sep == std::string::npos) {
                if ((attrs & FILE_ATTRIBUTE_DIRECTORY) != 0) {
                    *out_reason = "windows_policy_attr_untrusted";
                    return PolicySourceTrust::UntrustedUser;
                }
                break;
            }
            if ((attrs & FILE_ATTRIBUTE_DIRECTORY) == 0) {
                *out_reason = "windows_policy_ancestor_not_dir";
                return PolicySourceTrust::UntrustedUser;
            }
            const bool is_ppr_or_child = (prefix.size() + 1u >= pd_prefix.size());
            HANDLE hDir = ::CreateFileA(
                prefix.c_str(),
                READ_CONTROL,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                nullptr,
                OPEN_EXISTING,
                FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
                nullptr);
            if (hDir == INVALID_HANDLE_VALUE) {
                *out_reason = "windows_policy_ancestor_open_failed";
                return PolicySourceTrust::UntrustedUser;
            }
            BY_HANDLE_FILE_INFORMATION dfi{};
            const bool dir_ok =
                ::GetFileInformationByHandle(hDir, &dfi) &&
                (dfi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0 &&
                (dfi.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) == 0 &&
                verify_windows_handle_admin_acl(hDir, out_reason, /*check_delete_only_ancestor=*/!is_ppr_or_child);
            ::CloseHandle(hDir);
            if (!dir_ok) {
                return PolicySourceTrust::UntrustedUser;
            }
            scan = sep + 1u;
        }

        HANDLE hFile = ::CreateFileA(
            norm_path.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT,
            nullptr);
        if (hFile == INVALID_HANDLE_VALUE) {
            *out_reason = "windows_policy_open_failed";
            return PolicySourceTrust::UntrustedUser;
        }
        BY_HANDLE_FILE_INFORMATION fi{};
        if (!::GetFileInformationByHandle(hFile, &fi) ||
            (fi.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)) != 0) {
            ::CloseHandle(hFile);
            *out_reason = "windows_policy_attr_untrusted";
            return PolicySourceTrust::UntrustedUser;
        }
        if (!verify_windows_handle_admin_acl(hFile, out_reason)) {
            ::CloseHandle(hFile);
            return PolicySourceTrust::UntrustedUser;
        }
        if (out_verified_handle) {
            *out_verified_handle = hFile;
        } else {
            ::CloseHandle(hFile);
        }
        *out_reason = "windows_programdata_acl_protected_system_policy";
        return PolicySourceTrust::TrustedSystem;
    } catch (...) {
        *out_reason = "windows_policy_check_error";
        return PolicySourceTrust::UntrustedUser;
    }
}
#endif

} // namespace

std::string default_system_policy_path() noexcept {
    try {
#ifdef _WIN32
        return windows_system_policy_dir_prefix() + "policy.toml";
#else
        return std::string("/etc/ppr/policy.toml");
#endif
    } catch (...) {
        return {};
    }
}

PolicySourceTrust check_policy_file_trust(const std::string & path,
                                          std::string * reason_out) noexcept {
    const char * reason = "untrusted";
#ifndef _WIN32
    const PolicySourceTrust trust = open_and_verify_posix_policy_fd(path, nullptr, &reason);
#else
    const PolicySourceTrust trust = open_and_verify_windows_policy_handle(path, nullptr, &reason);
#endif
    if (reason_out) {
        try {
            *reason_out = reason;
        } catch (...) {
        }
    }
    return trust;
}

bool read_policy_file_with_trust_check(const std::string & path,
                                       std::string & out_text,
                                       PolicySourceTrust & out_trust,
                                       std::string * reason_out) noexcept {
    out_text.clear();
    out_trust = PolicySourceTrust::UntrustedUser;
    const char * reason = "untrusted";
    auto set_reason = [&](const char * r) {
        if (reason_out) {
            try {
                *reason_out = r;
            } catch (...) {
            }
        }
    };

    try {
#ifndef _WIN32
        int verified_fd = -1;
        const PolicySourceTrust trust = open_and_verify_posix_policy_fd(path, &verified_fd, &reason);
        set_reason(reason);
        if (trust == PolicySourceTrust::TrustedSystem && verified_fd >= 0) {
            std::string buf;
            char chunk[4096];
            bool read_ok = true;
            for (;;) {
                const ssize_t n = ::read(verified_fd, chunk, sizeof(chunk));
                if (n > 0) {
                    buf.append(chunk, static_cast<std::size_t>(n));
                } else if (n == 0) {
                    break;
                } else if (errno != EINTR) {
                    read_ok = false;
                    break;
                }
            }
            ::close(verified_fd);
            if (!read_ok) {
                return false;
            }
            out_text = std::move(buf);
            out_trust = PolicySourceTrust::TrustedSystem;
            return true;
        }
#else
        HANDLE verified_handle = INVALID_HANDLE_VALUE;
        const PolicySourceTrust trust = open_and_verify_windows_policy_handle(path, &verified_handle, &reason);
        set_reason(reason);
        if (trust == PolicySourceTrust::TrustedSystem && verified_handle != INVALID_HANDLE_VALUE) {
            std::string buf;
            char chunk[4096];
            DWORD got = 0;
            bool read_ok = true;
            for (;;) {
                if (!::ReadFile(verified_handle, chunk, static_cast<DWORD>(sizeof(chunk)), &got, nullptr)) {
                    read_ok = false;
                    break;
                }
                if (got == 0) {
                    break;
                }
                buf.append(chunk, static_cast<std::size_t>(got));
            }
            ::CloseHandle(verified_handle);
            if (!read_ok) {
                return false;
            }
            out_text = std::move(buf);
            out_trust = PolicySourceTrust::TrustedSystem;
            return true;
        }
#endif
        // Untrusted policy file: still readable as strictly tighten-only (UntrustedUser),
        // but MUST be a genuine regular file (never silently read a directory, FIFO, or device node!).
#ifndef _WIN32
        const int ufd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
        if (ufd < 0) {
            return false;
        }
        struct stat ust{};
        if (::fstat(ufd, &ust) != 0 || !S_ISREG(ust.st_mode)) {
            ::close(ufd);
            set_reason("policy_not_regular_file");
            return false;
        }
        std::string ubuf;
        char uchunk[4096];
        bool uread_ok = true;
        for (;;) {
            const ssize_t n = ::read(ufd, uchunk, sizeof(uchunk));
            if (n > 0) {
                ubuf.append(uchunk, static_cast<std::size_t>(n));
            } else if (n == 0) {
                break;
            } else if (errno != EINTR) {
                uread_ok = false;
                break;
            }
        }
        ::close(ufd);
        if (!uread_ok) {
            return false;
        }
        out_text = std::move(ubuf);
        out_trust = PolicySourceTrust::UntrustedUser;
        return true;
#else
        HANDLE uh = ::CreateFileA(
            path.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            nullptr);
        if (uh == INVALID_HANDLE_VALUE) {
            return false;
        }
        BY_HANDLE_FILE_INFORMATION ufi{};
        if (!::GetFileInformationByHandle(uh, &ufi) ||
            (ufi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0 ||
            ::GetFileType(uh) != FILE_TYPE_DISK) {
            ::CloseHandle(uh);
            set_reason("policy_not_regular_file");
            return false;
        }
        std::string ubuf;
        char uchunk[4096];
        DWORD ugot = 0;
        bool uread_ok = true;
        for (;;) {
            if (!::ReadFile(uh, uchunk, static_cast<DWORD>(sizeof(uchunk)), &ugot, nullptr)) {
                uread_ok = false;
                break;
            }
            if (ugot == 0) {
                break;
            }
            ubuf.append(uchunk, static_cast<std::size_t>(ugot));
        }
        ::CloseHandle(uh);
        if (!uread_ok) {
            return false;
        }
        out_text = std::move(ubuf);
        out_trust = PolicySourceTrust::UntrustedUser;
        return true;
#endif
    } catch (...) {
        out_text.clear();
        out_trust = PolicySourceTrust::UntrustedUser;
        return false;
    }
}

DeviceBudgetResult compute_device_budget(const DeviceBudgetInput & in) noexcept {
    DeviceBudgetResult res{};
    res.device_idx = in.device_idx;
    res.mem_pool_id = in.mem_pool_id;
    res.stable_device_id = in.stable_device_id;
    res.platform = in.platform;
    res.display_state = in.display_state;
    res.allow_headless_override = in.allow_headless_override;
    res.allow_uma_relax = in.allow_uma_relax;
    res.sample_epoch = in.sample_epoch;

    try {
        const GuardResolution guard = resolve_gui_delta_activation(
            in.display_state, in.user_req, in.allow_headless_override, in.stable_device_id);
        res.gui_delta_active = guard.gui_delta_active;
        res.guard_forced_on = guard.guard_forced_on;
        res.headless_override_applied = guard.headless_override_applied;
        res.legacy_compat_exemption_used = guard.legacy_compat_exemption_used;
        res.guard_decision_reason = guard.reason;
        res.warning_codes = guard.warnings;

        // Normalize headroom tier and trust state up front so even unknown-capacity audits stay accurate.
        res.headroom_tier_requested = in.user_req.headroom_tier_req;
        const UmaHeadroomTier resolved_req_tier = normalize_effective_tier(in.user_req.headroom_tier_req);
        UmaHeadroomTier eff_tier = resolved_req_tier;
        bool low_tier_applied = false;
        bool low_tier_blocked = false;
        if (in.platform == UmaBudgetPlatform::DiscreteGpu) {
            res.tier_name = "discrete_gpu";
            res.tier_formula_version = "discrete_gpu";
            res.headroom_tier_effective = UmaHeadroomTier::Auto;
        } else {
            res.tier_formula_version = kUmaTierFormulaVersion;
            if (in.user_req.global_headroom_tier_lock_overrode_device_relax) {
                push_unique_code(res.warning_codes, "global_headroom_tier_lock_overrides_device_relax");
            }
            if (resolved_req_tier == UmaHeadroomTier::Low) {
                if (in.allow_uma_relax == PolicyPermissionState::TrustedAllow) {
                    eff_tier = UmaHeadroomTier::Low;
                    low_tier_applied = true;
                } else {
                    eff_tier = UmaHeadroomTier::Medium;
                    low_tier_blocked = true;
                }
            }
            res.headroom_tier_effective = eff_tier;
            if (low_tier_blocked) {
                res.uma_relax_blocked_by_policy = true;
                push_unique_code(res.warning_codes, "uma_headroom_tier_low_blocked_by_policy");
            }
        }

        // Known 0 free bytes is distinct from unsampled unknown 0; NEVER fall back to total T!
        if (in.base_avail_bytes == 0ULL && !in.base_avail_known) {
            res.capacity_known = false;
            return res;
        }
        res.capacity_known = true;

        const std::uint64_t base_avail = in.base_avail_bytes;
        const std::uint64_t t_eff = (in.total_bytes > 0ULL) ? in.total_bytes : base_avail;
        const std::uint64_t u_eff = in.used_bytes_override.has_value()
            ? *in.used_bytes_override
            : sat_sub(t_eff, base_avail);
        const std::uint64_t os_cap = in.os_api_avail_cap_bytes.value_or(
            std::numeric_limits<std::uint64_t>::max());

        if (in.platform == UmaBudgetPlatform::DiscreteGpu) {
            // Requested driver_reserve can only tighten above the non-breachable driver floor, never weaken below it.
            const std::uint64_t driver_floor = std::max<std::uint64_t>(
                in.dgpu_driver_floor_bytes,
                in.user_req.driver_reserve_req_bytes.value_or(0ULL));
            res.hard_floor_bytes = driver_floor;
            res.gui_delta_bytes = res.gui_delta_active ? in.dgpu_gui_delta_bytes : 0ULL;

            res.h_raw_bytes = std::min<std::uint64_t>(sat_sub(base_avail, driver_floor), os_cap);
            res.h_eff_bytes = std::min<std::uint64_t>(
                res.h_raw_bytes, sat_sub(base_avail, sat_add(driver_floor, res.gui_delta_bytes)));
            res.recommended_r_bytes = res.h_eff_bytes;
            res.requested_c_bytes = res.h_eff_bytes;

            if (in.user_req.max_pct_req.has_value() && std::isfinite(*in.user_req.max_pct_req) &&
                *in.user_req.max_pct_req > 0.0) {
                double eff_pct = *in.user_req.max_pct_req;
                if (eff_pct > kHardPoolPctCeiling) {
                    res.max_pct_clamped_to_hard_cap = true;
                    push_unique_code(res.warning_codes, "max_pct_clamped_to_hard_cap");
                    eff_pct = kHardPoolPctCeiling;
                }
                res.effective_explicit_max_pct = eff_pct;
                const std::uint64_t pct_cap = delta_from_total_pct(t_eff, u_eff, eff_pct);
                res.requested_c_bytes = std::min<std::uint64_t>(res.requested_c_bytes, pct_cap);
            }

            res.pre_policy_q_bytes = std::min<std::uint64_t>(res.h_eff_bytes, res.requested_c_bytes);
            res.authorized_d_bytes = res.pre_policy_q_bytes;
            res.host_reserved_floor_bytes = sat_add(driver_floor, res.gui_delta_bytes);
            if (in.device_vram_cap_bytes > 0ULL) {
                res.authorized_d_bytes = std::min<std::uint64_t>(res.authorized_d_bytes, in.device_vram_cap_bytes);
            }
            return res;
        }

        // UMA path (AndroidMobileUma > WindowsDesktopUma > OtherUma > LinuxDesktopUma > AppleSiliconUma)
        std::uint64_t tier_t = (in.tier_capacity_bytes.has_value() && *in.tier_capacity_bytes > 0ULL)
            ? ((t_eff > 0ULL) ? std::min(t_eff, *in.tier_capacity_bytes) : *in.tier_capacity_bytes)
            : t_eff;
        for (const auto & lv : in.cgroup_v2_levels) {
            if (lv.limit_bytes > 0ULL) {
                tier_t = (tier_t > 0ULL) ? std::min(tier_t, lv.limit_bytes) : lv.limit_bytes;
            }
        }
        const bool has_cg_levels = !in.cgroup_v2_levels.empty();
        const bool has_cg_avail = in.cgroup_avail_bytes.has_value();
        const std::uint64_t cg_avail = has_cg_avail ? *in.cgroup_avail_bytes : 0ULL;
        const std::uint64_t cg_t = tier_t;
        const std::uint64_t cg_u = sat_sub(cg_t, cg_avail);

        const UmaCapacityTierSpec tier = lookup_uma_capacity_tier(in.platform, tier_t, eff_tier);
        // Anchor recommended_r_bytes to Medium (or High when tightening) so Low never masks relaxation audits.
        const UmaHeadroomTier ref_tier_kind =
            (resolved_req_tier == UmaHeadroomTier::High) ? UmaHeadroomTier::High : UmaHeadroomTier::Medium;
        const UmaCapacityTierSpec ref_tier = lookup_uma_capacity_tier(in.platform, tier_t, ref_tier_kind);

        res.tier_name = tier.tier_name;
        res.tier_formula_version = tier.tier_formula_version;
        res.platform_offset_floor_bytes = tier.platform_offset_floor_bytes;
        res.platform_offset_gui_bytes = tier.platform_offset_gui_bytes;
        res.platform_offset_uma_bytes = tier.platform_offset_uma_bytes;

        const std::uint64_t hard_floor = (in.platform == UmaBudgetPlatform::AndroidMobileUma)
            ? sat_add(tier.hard_floor_bytes, in.lmkd_pressure_reserve_bytes)
            : tier.hard_floor_bytes;
        const std::uint64_t gui_delta = res.gui_delta_active
            ? std::max<std::uint64_t>(tier.gui_delta_bytes, in.gui_delta_override_bytes.value_or(0ULL))
            : 0ULL;
        const std::uint64_t uma_res_def = (in.platform == UmaBudgetPlatform::AndroidMobileUma)
            ? sat_add(tier.uma_reserve_default_bytes, in.lmkd_pressure_reserve_bytes)
            : tier.uma_reserve_default_bytes;
        const std::uint64_t uma_res_req = in.user_req.uma_reserve_req_bytes.value_or(uma_res_def);

        res.hard_floor_bytes = hard_floor;
        res.gui_delta_bytes = gui_delta;
        res.uma_reserve_default_bytes = uma_res_def;
        res.uma_reserve_effective_bytes = uma_res_req;

        auto eval_domain_caps = [&](const UmaCapacityTierSpec & dom_tier,
                                    const UmaCapacityTierSpec & dom_ref_tier,
                                    std::uint64_t dom_t,
                                    std::uint64_t dom_u,
                                    std::uint64_t dom_avail,
                                    std::optional<double> explicit_pct,
                                    std::uint64_t & out_h_raw,
                                    std::uint64_t & out_h_eff,
                                    std::uint64_t & out_rec_r,
                                    std::uint64_t & out_req_c,
                                    std::uint64_t & out_min_hard_reserve) noexcept {
            const std::uint64_t dom_hf = (in.platform == UmaBudgetPlatform::AndroidMobileUma)
                ? sat_add(dom_tier.hard_floor_bytes, in.lmkd_pressure_reserve_bytes)
                : dom_tier.hard_floor_bytes;
            const std::uint64_t dom_gui = res.gui_delta_active
                ? std::max<std::uint64_t>(dom_tier.gui_delta_bytes, in.gui_delta_override_bytes.value_or(0ULL))
                : 0ULL;
            const std::uint64_t dom_uma_def = (in.platform == UmaBudgetPlatform::AndroidMobileUma)
                ? sat_add(dom_tier.uma_reserve_default_bytes, in.lmkd_pressure_reserve_bytes)
                : dom_tier.uma_reserve_default_bytes;
            const std::uint64_t dom_uma_req = in.user_req.uma_reserve_req_bytes.has_value()
                ? *in.user_req.uma_reserve_req_bytes
                : dom_uma_def;
            const std::uint64_t dom_ref_hf = (in.platform == UmaBudgetPlatform::AndroidMobileUma)
                ? sat_add(dom_ref_tier.hard_floor_bytes, in.lmkd_pressure_reserve_bytes)
                : dom_ref_tier.hard_floor_bytes;
            const std::uint64_t dom_ref_gui = res.gui_delta_active
                ? std::max<std::uint64_t>(dom_ref_tier.gui_delta_bytes, in.gui_delta_override_bytes.value_or(0ULL))
                : 0ULL;
            const std::uint64_t dom_ref_uma_def = (in.platform == UmaBudgetPlatform::AndroidMobileUma)
                ? sat_add(dom_ref_tier.uma_reserve_default_bytes, in.lmkd_pressure_reserve_bytes)
                : dom_ref_tier.uma_reserve_default_bytes;

            out_min_hard_reserve = sat_add(dom_hf, dom_gui);
            const std::uint64_t dom_hard_pct = delta_from_total_pct(dom_t, dom_u, kHardPoolPctCeiling);
            out_h_raw = std::min<std::uint64_t>(dom_hard_pct, sat_sub(dom_avail, dom_hf));
            out_h_eff = std::min<std::uint64_t>(out_h_raw, sat_sub(dom_avail, sat_add(dom_hf, dom_gui)));

            const std::uint64_t dom_ref_h_raw = std::min<std::uint64_t>(dom_hard_pct, sat_sub(dom_avail, dom_ref_hf));
            const std::uint64_t dom_ref_h_eff = std::min<std::uint64_t>(
                dom_ref_h_raw, sat_sub(dom_avail, sat_add(dom_ref_hf, dom_ref_gui)));
            out_rec_r = std::min<std::uint64_t>(
                dom_ref_h_eff, sat_sub(dom_avail, sat_add(dom_ref_gui, dom_ref_uma_def)));
            if (dom_ref_tier.has_pct_default) {
                out_rec_r = std::min<std::uint64_t>(out_rec_r, delta_from_total_pct(dom_t, dom_u, dom_ref_tier.pct_default));
            }

            out_req_c = sat_sub(dom_avail, sat_add(dom_gui, dom_uma_req));
            if (explicit_pct.has_value()) {
                out_req_c = std::min<std::uint64_t>(out_req_c, delta_from_total_pct(dom_t, dom_u, *explicit_pct));
            } else if (dom_tier.has_pct_default) {
                out_req_c = std::min<std::uint64_t>(out_req_c, delta_from_total_pct(dom_t, dom_u, dom_tier.pct_default));
            }
        };

        std::optional<double> eff_explicit_pct;
        if (in.user_req.max_pct_req.has_value() && std::isfinite(*in.user_req.max_pct_req) &&
            *in.user_req.max_pct_req > 0.0) {
            double eff_pct = *in.user_req.max_pct_req;
            if (eff_pct > kHardPoolPctCeiling) {
                res.max_pct_clamped_to_hard_cap = true;
                push_unique_code(res.warning_codes, "max_pct_clamped_to_hard_cap");
                eff_pct = kHardPoolPctCeiling;
            }
            eff_explicit_pct = eff_pct;
            res.effective_explicit_max_pct = eff_pct;
        }

        // 1. Evaluate physical host RAM domain independently first.
        //    When a separate cgroup domain is active, scale the host domain's reserve floor to physical
        //    host capacity t_eff so host_reserved_floor_bytes protects the physical host independently
        //    from the container's smaller cgroup_reserved_floor_bytes.
        const bool separate_cg_domain = has_cg_levels || has_cg_avail;
        const UmaCapacityTierSpec host_dom_tier = separate_cg_domain
            ? lookup_uma_capacity_tier(in.platform, t_eff, eff_tier)
            : tier;
        const UmaCapacityTierSpec host_dom_ref_tier = separate_cg_domain
            ? lookup_uma_capacity_tier(in.platform, t_eff, ref_tier_kind)
            : ref_tier;
        std::uint64_t host_h_raw = 0ULL;
        std::uint64_t host_h_eff = 0ULL;
        std::uint64_t host_rec_r = 0ULL;
        std::uint64_t host_req_c = 0ULL;
        std::uint64_t host_min_hard_reserve = sat_add(hard_floor, gui_delta);
        eval_domain_caps(host_dom_tier, host_dom_ref_tier, t_eff, u_eff, base_avail, eff_explicit_pct,
                         host_h_raw, host_h_eff, host_rec_r, host_req_c, host_min_hard_reserve);
        host_rec_r = std::min<std::uint64_t>(host_rec_r, host_h_eff);

        res.h_raw_bytes = std::min<std::uint64_t>(host_h_raw, os_cap);
        res.h_eff_bytes = std::min<std::uint64_t>(res.h_raw_bytes, host_h_eff);
        std::uint64_t rec_r = std::min<std::uint64_t>(host_rec_r, res.h_eff_bytes);
        std::uint64_t req_c = host_req_c;

        // 2. Intersect paired container cgroup v2 domain bounds (per limited ancestor level when
        //    hierarchy readings are available, else single paired (tier_t, cg_avail) bound).
        bool has_any_cg_domain = false;
        std::uint64_t cg_min_avail = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t cg_h_eff_min = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t cg_rec_r_min = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t cg_req_c_min = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t cg_min_hard_reserve = sat_add(hard_floor, gui_delta);
        auto intersect_cg_domain = [&](std::uint64_t dom_t, std::uint64_t dom_u, std::uint64_t dom_avail) noexcept {
            has_any_cg_domain = true;
            cg_min_avail = std::min(cg_min_avail, dom_avail);
            const UmaCapacityTierSpec cg_dom_tier = (dom_t > 0ULL)
                ? lookup_uma_capacity_tier(in.platform, dom_t, eff_tier)
                : tier;
            const UmaCapacityTierSpec cg_dom_ref_tier = (dom_t > 0ULL)
                ? lookup_uma_capacity_tier(in.platform, dom_t, ref_tier_kind)
                : ref_tier;
            std::uint64_t dh_raw = 0ULL, dh_eff = 0ULL, drec_r = 0ULL, dreq_c = 0ULL, dmin_hr = 0ULL;
            eval_domain_caps(cg_dom_tier, cg_dom_ref_tier, dom_t, dom_u, dom_avail, eff_explicit_pct,
                             dh_raw, dh_eff, drec_r, dreq_c, dmin_hr);
            res.h_raw_bytes = std::min<std::uint64_t>(res.h_raw_bytes, dh_raw);
            res.h_eff_bytes = std::min<std::uint64_t>(res.h_eff_bytes, dh_eff);
            rec_r = std::min<std::uint64_t>(rec_r, drec_r);
            req_c = std::min<std::uint64_t>(req_c, dreq_c);
            cg_h_eff_min = std::min(cg_h_eff_min, dh_eff);
            cg_rec_r_min = std::min(cg_rec_r_min, std::min(drec_r, dh_eff));
            cg_req_c_min = std::min(cg_req_c_min, dreq_c);
            cg_min_hard_reserve = std::max(cg_min_hard_reserve, dmin_hr);
        };
        if (has_cg_levels) {
            for (const auto & lv : in.cgroup_v2_levels) {
                intersect_cg_domain(lv.limit_bytes, lv.effective_used_bytes, lv.avail_bytes);
            }
            if (has_cg_avail && cg_avail < cg_min_avail) {
                intersect_cg_domain(cg_t, cg_u, cg_avail);
            }
        } else if (has_cg_avail) {
            intersect_cg_domain(cg_t, cg_u, cg_avail);
        }

        res.recommended_r_bytes = std::min<std::uint64_t>(rec_r, res.h_eff_bytes);
        res.requested_c_bytes = req_c;

        // 3. Q = min(H_eff, C); apply headroom_tier trust gate and allow_uma_relax policy authorization.
        res.pre_policy_q_bytes = std::min<std::uint64_t>(res.h_eff_bytes, res.requested_c_bytes);
        auto apply_policy_gate = [&](std::uint64_t dom_q, std::uint64_t dom_r) noexcept -> std::uint64_t {
            if (low_tier_applied) {
                return dom_q;
            }
            if (dom_q <= dom_r) {
                return dom_q;
            }
            return (in.allow_uma_relax == PolicyPermissionState::TrustedAllow) ? dom_q : dom_r;
        };

        if (low_tier_applied) {
            res.authorized_d_bytes = res.pre_policy_q_bytes;
            res.uma_relax_applied = true;
            push_unique_code(res.warning_codes, "uma_headroom_tier_low_applied");
            if (res.pre_policy_q_bytes > res.recommended_r_bytes) {
                push_unique_code(res.warning_codes, "uma_cap_relaxed_above_recommended");
            }
        } else if (res.pre_policy_q_bytes <= res.recommended_r_bytes) {
            res.authorized_d_bytes = res.pre_policy_q_bytes;
        } else if (in.allow_uma_relax == PolicyPermissionState::TrustedAllow) {
            res.authorized_d_bytes = res.pre_policy_q_bytes;
            res.uma_relax_applied = true;
            push_unique_code(res.warning_codes, "uma_cap_relaxed_above_recommended");
        } else {
            res.authorized_d_bytes = res.recommended_r_bytes;
            res.uma_relax_blocked_by_policy = true;
            push_unique_code(res.warning_codes, "uma_cap_relax_blocked_by_policy");
        }

        // Preserve domain-separated post-model floors so container-avail drops never bypass hard_floor + gui_delta.
        const std::uint64_t host_dom_q = std::min<std::uint64_t>(host_h_eff, host_req_c);
        const std::uint64_t host_dom_d = apply_policy_gate(host_dom_q, host_rec_r);
        res.host_reserved_floor_bytes = std::max<std::uint64_t>(sat_sub(base_avail, host_dom_d), host_min_hard_reserve);
        if (has_any_cg_domain) {
            const std::uint64_t cg_dom_q = std::min<std::uint64_t>(cg_h_eff_min, cg_req_c_min);
            const std::uint64_t cg_dom_d = apply_policy_gate(cg_dom_q, cg_rec_r_min);
            res.cgroup_reserved_floor_bytes =
                std::max<std::uint64_t>(sat_sub(cg_min_avail, cg_dom_d), cg_min_hard_reserve);
        }

        if (in.device_vram_cap_bytes > 0ULL) {
            res.authorized_d_bytes = std::min<std::uint64_t>(res.authorized_d_bytes, in.device_vram_cap_bytes);
        }
        return res;
    } catch (...) {
        res.capacity_known = false;
        res.authorized_d_bytes = 0ULL;
        return res;
    }
}

PoolBudgetResult compute_shared_pool_budget(const std::vector<DeviceBudgetInput> & pool_devices,
                                            std::uint64_t post_sample_committed_bytes) noexcept {
    PoolBudgetResult out{};
    out.committed_bytes = post_sample_committed_bytes;
    if (pool_devices.empty()) {
        out.capacity_known = false;
        return out;
    }

    try {
        // Canonical order independent of logical device index permutations.
        std::vector<DeviceBudgetInput> sorted = pool_devices;
        std::sort(sorted.begin(), sorted.end(), [](const DeviceBudgetInput & a, const DeviceBudgetInput & b) {
            if (a.stable_device_id != b.stable_device_id) return a.stable_device_id < b.stable_device_id;
            if (a.platform != b.platform) return a.platform < b.platform;
            if (a.display_state != b.display_state) return a.display_state < b.display_state;
            if (a.total_bytes != b.total_bytes) return a.total_bytes < b.total_bytes;
            if (a.base_avail_bytes != b.base_avail_bytes) return a.base_avail_bytes < b.base_avail_bytes;
            return a.device_idx < b.device_idx;
        });

        out.mem_pool_id = sorted.front().mem_pool_id;

        bool any_unknown_avail = false;
        bool any_uma = false;
        bool any_dgpu = false;
        UmaBudgetPlatform eff_uma_plat = UmaBudgetPlatform::DiscreteGpu;
        std::uint64_t min_avail = sorted.front().base_avail_bytes;
        std::uint64_t max_avail = sorted.front().base_avail_bytes;
        std::uint64_t min_total = 0ULL;
        std::uint64_t max_total = 0ULL;
        std::optional<std::uint64_t> min_os_cap;
        std::optional<std::uint64_t> min_tier_cap;
        std::optional<std::uint64_t> min_cgroup_avail;
        std::vector<CgroupV2LevelBound> merged_cg_levels;
        std::uint64_t max_lmkd_res = 0ULL;
        std::uint64_t max_dgpu_driver = 0ULL;
        std::uint64_t max_dgpu_gui = 0ULL;
        std::uint64_t min_sample_epoch = sorted.front().sample_epoch;
        std::uint64_t max_sample_epoch = sorted.front().sample_epoch;

        std::optional<double> strictest_max_pct;
        std::optional<std::uint64_t> strictest_uma_res;
        std::optional<std::uint64_t> strictest_drv_res;
        UmaHeadroomTier strictest_headroom_tier = UmaHeadroomTier::Low;
        bool all_headroom_auto = true;

        bool any_uma_relax_deny = false;
        bool all_uma_relax_allow = true;
        std::uint64_t merged_gui_delta = 0ULL;
        bool any_gui_active = false;

        auto is_pool_decision_relax_warning = [](std::string_view code) noexcept -> bool {
            return code == "uma_headroom_tier_low_applied" ||
                   code == "uma_headroom_tier_low_blocked_by_policy" ||
                   code == "uma_cap_relaxed_above_recommended" ||
                   code == "uma_cap_relax_blocked_by_policy";
        };

        out.per_device.reserve(sorted.size());
        for (const auto & d : sorted) {
            const DeviceBudgetResult dr = compute_device_budget(d);
            out.per_device.push_back(dr);
            for (const auto & w : dr.warning_codes) {
                if (sorted.size() == 1u || !is_pool_decision_relax_warning(w)) {
                    push_unique_code(out.warning_codes, w);
                }
            }

            if (d.base_avail_bytes == 0ULL && !d.base_avail_known) {
                any_unknown_avail = true;
            }
            if (d.base_avail_bytes != min_avail || d.base_avail_bytes != max_avail) {
                out.has_free_sample_conflict = true;
            }
            min_avail = std::min(min_avail, d.base_avail_bytes);
            max_avail = std::max(max_avail, d.base_avail_bytes);

            if (d.total_bytes > 0ULL) {
                if (min_total == 0ULL) {
                    min_total = d.total_bytes;
                    max_total = d.total_bytes;
                } else {
                    if (d.total_bytes != min_total || d.total_bytes != max_total) {
                        out.has_total_sample_conflict = true;
                    }
                    min_total = std::min(min_total, d.total_bytes);
                    max_total = std::max(max_total, d.total_bytes);
                }
            }
            if (d.os_api_avail_cap_bytes.has_value()) {
                min_os_cap = min_os_cap.has_value()
                    ? std::min(*min_os_cap, *d.os_api_avail_cap_bytes)
                    : *d.os_api_avail_cap_bytes;
            }
            if (d.tier_capacity_bytes.has_value() && *d.tier_capacity_bytes > 0ULL) {
                min_tier_cap = min_tier_cap.has_value()
                    ? std::min(*min_tier_cap, *d.tier_capacity_bytes)
                    : *d.tier_capacity_bytes;
            }
            if (d.cgroup_avail_bytes.has_value()) {
                min_cgroup_avail = min_cgroup_avail.has_value()
                    ? std::min(*min_cgroup_avail, *d.cgroup_avail_bytes)
                    : *d.cgroup_avail_bytes;
            }
            for (const auto & lv : d.cgroup_v2_levels) {
                merged_cg_levels.push_back(lv);
            }
            max_lmkd_res = std::max(max_lmkd_res, d.lmkd_pressure_reserve_bytes);
            max_dgpu_driver = std::max(max_dgpu_driver, d.dgpu_driver_floor_bytes);
            if (dr.gui_delta_active) {
                any_gui_active = true;
                merged_gui_delta = std::max(merged_gui_delta, dr.gui_delta_bytes);
                if (d.platform == UmaBudgetPlatform::DiscreteGpu) {
                    max_dgpu_gui = std::max(max_dgpu_gui, dr.gui_delta_bytes);
                }
            }
            min_sample_epoch = std::min(min_sample_epoch, d.sample_epoch);
            max_sample_epoch = std::max(max_sample_epoch, d.sample_epoch);

            if (d.platform == UmaBudgetPlatform::DiscreteGpu) {
                any_dgpu = true;
            } else {
                any_uma = true;
                if (uma_platform_conservative_rank(d.platform) > uma_platform_conservative_rank(eff_uma_plat)) {
                    eff_uma_plat = d.platform;
                }
            }

            if (d.user_req.headroom_tier_req != UmaHeadroomTier::Auto) {
                all_headroom_auto = false;
            }
            if (uma_headroom_tier_strictness(d.user_req.headroom_tier_req) >
                uma_headroom_tier_strictness(strictest_headroom_tier)) {
                strictest_headroom_tier = normalize_effective_tier(d.user_req.headroom_tier_req);
            }

            if (d.allow_uma_relax == PolicyPermissionState::ExplicitDeny) {
                any_uma_relax_deny = true;
                all_uma_relax_allow = false;
            } else if (d.allow_uma_relax != PolicyPermissionState::TrustedAllow) {
                all_uma_relax_allow = false;
            }

            if (d.user_req.driver_reserve_req_bytes.has_value() && *d.user_req.driver_reserve_req_bytes > 0ULL) {
                strictest_drv_res = strictest_drv_res.has_value()
                    ? std::max(*strictest_drv_res, *d.user_req.driver_reserve_req_bytes)
                    : *d.user_req.driver_reserve_req_bytes;
            }
        }

        out.has_topology_conflict = (any_uma && any_dgpu);
        out.has_epoch_skew = (sorted.size() > 1u && min_sample_epoch != max_sample_epoch);
        if (out.has_epoch_skew) {
            push_unique_code(out.warning_codes, "shared_pool_sample_epoch_skew");
        }
        out.any_gui_delta_active = any_gui_active;
        out.merged_gui_delta_bytes = merged_gui_delta;
        out.base_avail_bytes = min_avail;
        // Conservative oldest sample epoch across co-pool devices so allocations created after
        // the oldest sample are never falsely treated as reflected in every peer's baseline.
        out.sample_epoch = min_sample_epoch;

        // Platform precedence: AndroidMobileUma > WindowsDesktopUma > OtherUma > LinuxDesktopUma > AppleSiliconUma > DiscreteGpu
        const UmaBudgetPlatform eff_plat = any_uma ? eff_uma_plat : UmaBudgetPlatform::DiscreteGpu;
        out.platform = eff_plat;
        const UmaHeadroomTier pool_req_tier = all_headroom_auto ? UmaHeadroomTier::Auto : strictest_headroom_tier;
        const UmaHeadroomTier pool_norm_tier = normalize_effective_tier(pool_req_tier);

        // Combine per-device effective max_pct and uma_reserve conservatively AFTER resolving eff_plat,
        // strictest_headroom_tier, and max_lmkd_res so co-pool peers never manufacture fake Q > R relaxations.
        bool any_explicit_max_pct = false;
        bool any_explicit_uma_res = false;
        for (const auto & d : sorted) {
            if (d.user_req.max_pct_req.has_value() && std::isfinite(*d.user_req.max_pct_req) &&
                *d.user_req.max_pct_req > 0.0) {
                any_explicit_max_pct = true;
            }
            if (d.user_req.uma_reserve_req_bytes.has_value()) {
                any_explicit_uma_res = true;
            }
        }
        if (any_explicit_max_pct) {
            for (const auto & d : sorted) {
                std::optional<double> peer_eff_pct;
                if (d.user_req.max_pct_req.has_value() && std::isfinite(*d.user_req.max_pct_req) &&
                    *d.user_req.max_pct_req > 0.0) {
                    peer_eff_pct = *d.user_req.max_pct_req;
                } else if (d.platform != UmaBudgetPlatform::DiscreteGpu) {
                    const std::uint64_t peer_t = (d.total_bytes > 0ULL) ? d.total_bytes : d.base_avail_bytes;
                    const std::uint64_t peer_tier_t = (d.tier_capacity_bytes.has_value() && *d.tier_capacity_bytes > 0ULL)
                        ? ((peer_t > 0ULL) ? std::min(peer_t, *d.tier_capacity_bytes) : *d.tier_capacity_bytes)
                        : peer_t;
                    const UmaCapacityTierSpec peer_tier = lookup_uma_capacity_tier(eff_plat, peer_tier_t, pool_norm_tier);
                    if (peer_tier.has_pct_default) {
                        peer_eff_pct = peer_tier.pct_default;
                    }
                }
                if (peer_eff_pct.has_value()) {
                    strictest_max_pct = strictest_max_pct.has_value()
                        ? std::min(*strictest_max_pct, *peer_eff_pct)
                        : *peer_eff_pct;
                }
            }
        }
        if (any_explicit_uma_res) {
            for (const auto & d : sorted) {
                if (d.platform != UmaBudgetPlatform::DiscreteGpu) {
                    const std::uint64_t peer_t = (d.total_bytes > 0ULL) ? d.total_bytes : d.base_avail_bytes;
                    const std::uint64_t peer_tier_t = (d.tier_capacity_bytes.has_value() && *d.tier_capacity_bytes > 0ULL)
                        ? ((peer_t > 0ULL) ? std::min(peer_t, *d.tier_capacity_bytes) : *d.tier_capacity_bytes)
                        : peer_t;
                    const UmaCapacityTierSpec peer_tier = lookup_uma_capacity_tier(eff_plat, peer_tier_t, pool_norm_tier);
                    const std::uint64_t peer_uma_def = (eff_plat == UmaBudgetPlatform::AndroidMobileUma)
                        ? sat_add(peer_tier.uma_reserve_default_bytes, max_lmkd_res)
                        : peer_tier.uma_reserve_default_bytes;
                    const std::uint64_t peer_eff_uma_res =
                        d.user_req.uma_reserve_req_bytes.value_or(peer_uma_def);
                    strictest_uma_res = strictest_uma_res.has_value()
                        ? std::max(*strictest_uma_res, peer_eff_uma_res)
                        : peer_eff_uma_res;
                } else if (d.user_req.uma_reserve_req_bytes.has_value()) {
                    strictest_uma_res = strictest_uma_res.has_value()
                        ? std::max(*strictest_uma_res, *d.user_req.uma_reserve_req_bytes)
                        : *d.user_req.uma_reserve_req_bytes;
                }
            }
        }

        const PolicyPermissionState pool_uma_relax = any_uma_relax_deny
            ? PolicyPermissionState::ExplicitDeny
            : (all_uma_relax_allow ? PolicyPermissionState::TrustedAllow : PolicyPermissionState::Unset);

        if (any_unknown_avail) {
            out.capacity_known = false;
            out.headroom_tier_requested = pool_req_tier;
            if (eff_plat == UmaBudgetPlatform::DiscreteGpu) {
                out.headroom_tier_effective = UmaHeadroomTier::Auto;
                out.tier_formula_version = "discrete_gpu";
            } else {
                out.tier_formula_version = kUmaTierFormulaVersion;
                if (pool_norm_tier == UmaHeadroomTier::Low &&
                    pool_uma_relax != PolicyPermissionState::TrustedAllow) {
                    out.headroom_tier_effective = UmaHeadroomTier::Medium;
                    out.uma_relax_blocked_by_policy = true;
                    push_unique_code(out.warning_codes, "uma_headroom_tier_low_blocked_by_policy");
                } else {
                    out.headroom_tier_effective = pool_norm_tier;
                }
            }
            out.pool_cap_d_bytes = 0ULL;
            out.remaining_bytes = 0ULL;
            return out;
        }

        // Pool-level single-deduction evaluation (base reserves deducted strictly ONCE!).
        // Never splice min(T) with min(avail) across conflicting peer samples: evaluate EACH peer's
        // complete (T, U, base_avail, os_api_avail) tuple under the shared GUI + policy constraints
        // and take the strict minimum ceiling across all peer tuples!

        auto eval_peer_tuple_as = [&](const DeviceBudgetInput & peer,
                                      UmaBudgetPlatform plat,
                                      std::uint64_t gui_override_dgpu) -> DeviceBudgetResult {
            DeviceBudgetInput rep{};
            rep.device_idx = peer.device_idx;
            rep.mem_pool_id = out.mem_pool_id;
            rep.stable_device_id = !peer.stable_device_id.empty()
                ? peer.stable_device_id
                : ("pool:" + std::to_string(out.mem_pool_id));
            rep.platform = plat;
            rep.display_state = any_gui_active ? DisplayProbeState::Active : DisplayProbeState::ConfirmedHeadless;
            rep.total_bytes = (peer.total_bytes > 0ULL) ? peer.total_bytes : min_total;
            rep.base_avail_bytes = peer.base_avail_bytes;
            rep.base_avail_known = true;
            rep.tier_capacity_bytes = peer.tier_capacity_bytes.has_value() ? peer.tier_capacity_bytes : min_tier_cap;
            rep.cgroup_avail_bytes = min_cgroup_avail;
            rep.cgroup_v2_levels = merged_cg_levels;
            rep.used_bytes_override = peer.used_bytes_override;
            rep.os_api_avail_cap_bytes = min_os_cap;
            rep.lmkd_pressure_reserve_bytes = max_lmkd_res;
            rep.dgpu_driver_floor_bytes = max_dgpu_driver;
            rep.dgpu_gui_delta_bytes = gui_override_dgpu;
            if (any_gui_active) {
                rep.gui_delta_override_bytes = merged_gui_delta;
            }
            rep.sample_epoch = min_sample_epoch;
            rep.user_req.guard_mode = any_gui_active ? DesktopVramGuardMode::always_on : DesktopVramGuardMode::auto_detect;
            rep.user_req.headroom_tier_req = pool_req_tier;
            rep.user_req.headroom_tier_explicit = !all_headroom_auto;
            rep.user_req.max_pct_req = strictest_max_pct;
            rep.user_req.uma_reserve_req_bytes = strictest_uma_res;
            rep.user_req.driver_reserve_req_bytes = strictest_drv_res;
            rep.allow_headless_override = PolicyPermissionState::Unset;
            rep.allow_uma_relax = pool_uma_relax;
            return compute_device_budget(rep);
        };

        if (sorted.size() == 1u && !out.has_topology_conflict) {
            const auto & d0 = out.per_device.front();
            out.capacity_known = d0.capacity_known;
            out.headroom_tier_requested = d0.headroom_tier_requested;
            out.headroom_tier_effective = d0.headroom_tier_effective;
            out.platform_offset_floor_bytes = d0.platform_offset_floor_bytes;
            out.platform_offset_gui_bytes = d0.platform_offset_gui_bytes;
            out.platform_offset_uma_bytes = d0.platform_offset_uma_bytes;
            out.tier_formula_version = d0.tier_formula_version;
            out.hard_floor_bytes = d0.hard_floor_bytes;
            out.uma_reserve_default_bytes = d0.uma_reserve_default_bytes;
            out.uma_relax_applied = d0.uma_relax_applied;
            out.uma_relax_blocked_by_policy = d0.uma_relax_blocked_by_policy;
            out.h_raw_bytes = d0.h_raw_bytes;
            out.h_eff_bytes = d0.h_eff_bytes;
            out.recommended_r_bytes = d0.recommended_r_bytes;
            out.requested_c_bytes = d0.requested_c_bytes;
            out.pre_policy_q_bytes = d0.pre_policy_q_bytes;
            out.pool_cap_d_bytes = d0.authorized_d_bytes;
            out.host_reserved_floor_bytes = d0.host_reserved_floor_bytes;
            out.cgroup_reserved_floor_bytes = d0.cgroup_reserved_floor_bytes;
            out.remaining_bytes = sat_sub(out.pool_cap_d_bytes, post_sample_committed_bytes);
            return out;
        }

        DeviceBudgetResult pool_res{};
        bool have_pool_res = false;
        auto intersect_res = [&](const DeviceBudgetResult & cand) {
            if (!have_pool_res) {
                pool_res = cand;
                have_pool_res = true;
                return;
            }
            pool_res.capacity_known = pool_res.capacity_known && cand.capacity_known;
            pool_res.hard_floor_bytes = std::max(pool_res.hard_floor_bytes, cand.hard_floor_bytes);
            pool_res.gui_delta_bytes = std::max(pool_res.gui_delta_bytes, cand.gui_delta_bytes);
            pool_res.uma_reserve_default_bytes = std::max(pool_res.uma_reserve_default_bytes, cand.uma_reserve_default_bytes);
            pool_res.h_raw_bytes = std::min(pool_res.h_raw_bytes, cand.h_raw_bytes);
            pool_res.h_eff_bytes = std::min(pool_res.h_eff_bytes, cand.h_eff_bytes);
            pool_res.recommended_r_bytes = std::min(pool_res.recommended_r_bytes, cand.recommended_r_bytes);
            pool_res.requested_c_bytes = std::min(pool_res.requested_c_bytes, cand.requested_c_bytes);
            pool_res.pre_policy_q_bytes = std::min(pool_res.pre_policy_q_bytes, cand.pre_policy_q_bytes);
            pool_res.authorized_d_bytes = std::min(pool_res.authorized_d_bytes, cand.authorized_d_bytes);
            pool_res.host_reserved_floor_bytes =
                std::max(pool_res.host_reserved_floor_bytes, cand.host_reserved_floor_bytes);
            if (cand.cgroup_reserved_floor_bytes.has_value()) {
                pool_res.cgroup_reserved_floor_bytes = pool_res.cgroup_reserved_floor_bytes.has_value()
                    ? std::max(*pool_res.cgroup_reserved_floor_bytes, *cand.cgroup_reserved_floor_bytes)
                    : *cand.cgroup_reserved_floor_bytes;
            }
            pool_res.uma_relax_applied = pool_res.uma_relax_applied || cand.uma_relax_applied;
            pool_res.uma_relax_blocked_by_policy =
                pool_res.uma_relax_blocked_by_policy || cand.uma_relax_blocked_by_policy;
            if (eff_plat != UmaBudgetPlatform::DiscreteGpu &&
                cand.platform != UmaBudgetPlatform::DiscreteGpu &&
                uma_headroom_tier_strictness(cand.headroom_tier_effective) >
                uma_headroom_tier_strictness(pool_res.headroom_tier_effective)) {
                pool_res.headroom_tier_effective = cand.headroom_tier_effective;
            }
            for (const auto & w : cand.warning_codes) {
                push_unique_code(pool_res.warning_codes, w);
            }
        };

        for (const auto & peer : sorted) {
            intersect_res(eval_peer_tuple_as(peer, eff_plat, any_gui_active ? max_dgpu_gui : 0ULL));
            if (out.has_topology_conflict) {
                intersect_res(eval_peer_tuple_as(
                    peer,
                    UmaBudgetPlatform::DiscreteGpu,
                    any_gui_active ? std::max(max_dgpu_gui, merged_gui_delta) : 0ULL));
            }
        }
        // Preserve strict monotonicity after component-wise intersection across heterogeneous peer tuples.
        pool_res.h_eff_bytes = std::min(pool_res.h_eff_bytes, pool_res.h_raw_bytes);
        pool_res.recommended_r_bytes = std::min(pool_res.recommended_r_bytes, pool_res.h_eff_bytes);
        pool_res.pre_policy_q_bytes = std::min(pool_res.pre_policy_q_bytes, pool_res.h_eff_bytes);
        pool_res.authorized_d_bytes = std::min(pool_res.authorized_d_bytes, pool_res.h_eff_bytes);

        out.capacity_known = pool_res.capacity_known;
        out.headroom_tier_requested = pool_req_tier;
        out.headroom_tier_effective =
            (eff_plat == UmaBudgetPlatform::DiscreteGpu) ? UmaHeadroomTier::Auto : pool_res.headroom_tier_effective;
        out.platform_offset_floor_bytes = pool_res.platform_offset_floor_bytes;
        out.platform_offset_gui_bytes = pool_res.platform_offset_gui_bytes;
        out.platform_offset_uma_bytes = pool_res.platform_offset_uma_bytes;
        out.tier_formula_version = pool_res.tier_formula_version;
        out.hard_floor_bytes = pool_res.hard_floor_bytes;
        out.merged_gui_delta_bytes = pool_res.gui_delta_bytes;
        out.uma_reserve_default_bytes = pool_res.uma_reserve_default_bytes;
        out.uma_relax_applied = pool_res.uma_relax_applied;
        out.uma_relax_blocked_by_policy = pool_res.uma_relax_blocked_by_policy;
        out.h_raw_bytes = pool_res.h_raw_bytes;
        out.h_eff_bytes = pool_res.h_eff_bytes;
        out.recommended_r_bytes = pool_res.recommended_r_bytes;
        out.requested_c_bytes = pool_res.requested_c_bytes;
        out.pre_policy_q_bytes = pool_res.pre_policy_q_bytes;
        out.pool_cap_d_bytes = pool_res.authorized_d_bytes;
        out.host_reserved_floor_bytes = pool_res.host_reserved_floor_bytes;
        out.cgroup_reserved_floor_bytes = pool_res.cgroup_reserved_floor_bytes;
        out.remaining_bytes = sat_sub(out.pool_cap_d_bytes, post_sample_committed_bytes);
        for (const auto & w : pool_res.warning_codes) {
            push_unique_code(out.warning_codes, w);
        }
        return out;
    } catch (...) {
        out.capacity_known = false;
        out.pool_cap_d_bytes = 0ULL;
        out.remaining_bytes = 0ULL;
        return out;
    }
}

WatermarkRecheckDecision evaluate_os_watermark_recheck(const WatermarkRecheckInput & in) noexcept {
    WatermarkRecheckDecision dec{};
    dec.published_layout_mutated = false; // Invariant: NEVER silently mutate a published layout
    dec.remaining_bytes = sat_sub(in.current_cap_d_bytes, in.committed_bytes);
    dec.effective_peak_bytes = sat_add(
        in.committed_bytes,
        sat_add(in.pending_new_request_bytes, in.overlap_old_context_bytes));

    if (in.device_lost) {
        dec.action = WatermarkRecoveryAction::StopDeviceAndReclaim;
        dec.pause_new_reservations = true;
        dec.must_stop_device_first = true;
        dec.required_reload = MutabilityGranularity::G5_ModelReload;
        dec.reason = "device_lost_stop_work_reclaim_then_g5_reload";
        return dec;
    }
    if (in.topology_or_placement_changed) {
        dec.action = WatermarkRecoveryAction::PauseAndModelReload;
        dec.pause_new_reservations = true;
        dec.must_stop_device_first = false;
        dec.required_reload = MutabilityGranularity::G5_ModelReload;
        dec.reason = "topology_or_placement_changed_requires_g5_model_reload";
        return dec;
    }
    if (dec.effective_peak_bytes > in.current_cap_d_bytes) {
        dec.action = WatermarkRecoveryAction::PauseAndContextReload;
        dec.pause_new_reservations = true;
        dec.must_stop_device_first = false;
        dec.required_reload = MutabilityGranularity::G4_ContextReload;
        if (in.overlap_old_context_bytes > 0ULL &&
            sat_add(in.committed_bytes, in.pending_new_request_bytes) <= in.current_cap_d_bytes) {
            dec.reason = "overlapping_old_and_new_context_peak_exceeds_d_requires_g4_drain";
        } else if (in.current_cap_d_bytes < in.baseline_cap_d_bytes) {
            dec.reason = "os_watermark_dropped_below_demand_requires_g4_context_reload";
        } else {
            dec.reason = "demand_exceeds_authorized_pool_cap_d_requires_g4_context_reload";
        }
        return dec;
    }

    dec.action = WatermarkRecoveryAction::Continue;
    dec.pause_new_reservations = false;
    dec.must_stop_device_first = false;
    dec.required_reload = MutabilityGranularity::G4_ContextReload;
    dec.reason = "watermark_within_authorized_cap_d";
    return dec;
}

std::uint64_t compute_uma_post_model_remaining_bytes(
    std::uint64_t live_gpu_free_bytes,
    std::optional<std::uint64_t> live_host_phys_avail_bytes,
    std::optional<std::uint64_t> live_host_cgroup_avail_bytes,
    std::optional<std::uint64_t> uma_reserved_floor_bytes,
    std::optional<std::uint64_t> cgroup_reserved_floor_bytes) noexcept {
    std::uint64_t rem = live_gpu_free_bytes;
    if (live_host_cgroup_avail_bytes.has_value()) {
        const std::uint64_t cg_rem = cgroup_reserved_floor_bytes.has_value()
            ? sat_sub(*live_host_cgroup_avail_bytes, *cgroup_reserved_floor_bytes)
            : *live_host_cgroup_avail_bytes;
        rem = std::min(rem, cg_rem);
    }
    if (!uma_reserved_floor_bytes.has_value()) {
        if (live_host_phys_avail_bytes.has_value()) {
            rem = std::min(rem, *live_host_phys_avail_bytes);
        }
        return rem;
    }
    if (live_host_phys_avail_bytes.has_value()) {
        const std::uint64_t host_after_floor =
            sat_sub(*live_host_phys_avail_bytes, *uma_reserved_floor_bytes);
        return std::min(rem, host_after_floor);
    }
    return sat_sub(rem, *uma_reserved_floor_bytes);
}

} // namespace ppr
