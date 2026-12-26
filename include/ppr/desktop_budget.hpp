#pragma once

#include "ppr/device_backend.hpp"
#include "ppr/pass_registry.hpp"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ppr {

inline constexpr double kHardPoolPctCeiling = 98.0;

enum class PolicyPermissionState : std::uint8_t {
    Unset        = 0,
    ExplicitDeny = 1, // Absorbing element: global false dominates all lower/per-device true entries
    TrustedAllow = 2, // Grantable exclusively by TrustedSystem or TrustedHost policy sources
};

const char * policy_permission_state_name(PolicyPermissionState state) noexcept;

enum class PolicySourceTrust : std::uint8_t {
    UntrustedUser = 0, // User CLI/config/config-dir/rules/exported recipes: strictly tighten-only
    TrustedSystem = 1, // OS-protected system policy file (e.g. root-owned non-world-writable /etc/ppr/policy.toml)
    TrustedHost   = 2, // Trusted host orchestrator / router read-only policy handle
};

const char * policy_source_trust_name(PolicySourceTrust trust) noexcept;

// Platform precedence: AndroidMobileUma > WindowsDesktopUma > OtherUma > LinuxDesktopUma > AppleSiliconUma
// (DiscreteGpu is handled on an independent branch).
enum class UmaBudgetPlatform : std::uint8_t {
    LinuxDesktopUma   = 0,
    DesktopUma        = LinuxDesktopUma, // Compatibility alias for LinuxDesktopUma
    AppleSiliconUma   = 1,
    AndroidMobileUma  = 2,
    DiscreteGpu       = 3,
    WindowsDesktopUma = 4,
    OtherUma          = 5,
};

const char * uma_budget_platform_name(UmaBudgetPlatform platform) noexcept;

enum class UmaHeadroomTier : std::uint8_t {
    Auto   = 0, // Resolves to Medium
    Low    = 1, // Aggressive headroom (requires TrustedAllow allow_uma_relax)
    Medium = 2, // Balanced default headroom
    High   = 3, // Conservative tightening (no policy authorization required)
};

const char * uma_headroom_tier_name(UmaHeadroomTier tier) noexcept;
bool parse_uma_headroom_tier(std::string_view raw, UmaHeadroomTier & out) noexcept;

inline constexpr const char * kUmaTierFormulaVersion = "v2_clamped_ratio";

struct UmaCapacityTierSpec {
    const char *  tier_name = "";
    bool          has_pct_default = true;
    double        pct_default = 88.0;
    std::uint64_t hard_floor_bytes = 0;
    std::uint64_t uma_reserve_default_bytes = 0;
    std::uint64_t gui_delta_bytes = 0;
    std::int64_t  platform_offset_floor_bytes = 0;
    std::int64_t  platform_offset_gui_bytes = 0;
    std::int64_t  platform_offset_uma_bytes = 0;
    const char *  tier_formula_version = kUmaTierFormulaVersion;
};

// Proportional clamped capacity-tier lookup for UMA platforms (64 MiB aligned, offset applied before clamp).
UmaCapacityTierSpec lookup_uma_capacity_tier(UmaBudgetPlatform platform,
                                             std::uint64_t total_bytes,
                                             UmaHeadroomTier tier = UmaHeadroomTier::Medium) noexcept;

// Exact saturating total-percentage incremental allowance: sat_sub(floor(T * p / 100.0), U).
std::uint64_t delta_from_total_pct(std::uint64_t total_bytes,
                                   std::uint64_t used_bytes,
                                   double pct) noexcept;

struct DesktopPolicyLockDeviceEntry {
    std::optional<bool> allow_headless_override;
    std::optional<bool> allow_uma_relax;
};

// Dual-permission tighten-only policy lock lattice:
// - allow_headless_override controls ONLY gui_delta disabling (never touches H_raw or UMA relax).
// - allow_uma_relax controls ONLY relaxing Q > R up to H_eff (never breaches hard_floor + active gui_delta).
// - ExplicitDeny (false) is an absorbing element: global false beats any per-device or lower true.
// - UntrustedUser layers can ONLY tighten (true/unset -> false) and never self-grant true.
struct DesktopPolicyLockTable {
    PolicyPermissionState global_allow_headless_override = PolicyPermissionState::Unset;
    PolicyPermissionState global_allow_uma_relax         = PolicyPermissionState::Unset;
    std::map<std::string, PolicyPermissionState> per_device_allow_headless_override;
    std::map<std::string, PolicyPermissionState> per_device_allow_uma_relax;
    std::vector<std::string> self_grant_denied_diagnostics;

    void apply_policy_layer(
        PolicySourceTrust trust,
        const std::string & source_label,
        std::optional<bool> global_headless,
        std::optional<bool> global_uma_relax,
        const std::map<std::string, DesktopPolicyLockDeviceEntry> & per_device);

    PolicyPermissionState effective_allow_headless_override(std::string_view stable_device_id) const noexcept;
    PolicyPermissionState effective_allow_uma_relax(std::string_view stable_device_id) const noexcept;
};

// Canonical OS default system policy path:
// POSIX: "/etc/ppr/policy.toml"
// Windows: "<SystemDrive>\\ProgramData\\ppr\\policy.toml" derived from GetSystemDirectoryA.
std::string default_system_policy_path() noexcept;

// Evaluates OS-level trust boundary for a policy file path.
// POSIX: requires absolute canonical path, rejects symlinks anywhere in the ancestor chain,
//        requires regular file owned by uid 0, non-group-writable and non-world-writable,
//        with every ancestor directory owned by uid 0 and non-group/world-writable.
// Windows: requires canonical path under <SystemDrive>\ProgramData\PPR\ with no reparse points in the
//          ancestor chain, owned by Administrators/SYSTEM, and no non-admin write ACEs.
PolicySourceTrust check_policy_file_trust(const std::string & path,
                                          std::string * reason_out = nullptr) noexcept;

// Atomically opens, verifies OS-level trust on the opened handle (zero TOCTOU), and reads a policy file.
// Returns false only if the file cannot be opened or read; untrusted regular files still return true
// with out_trust = PolicySourceTrust::UntrustedUser (strictly tighten-only).
bool read_policy_file_with_trust_check(const std::string & path,
                                       std::string & out_text,
                                       PolicySourceTrust & out_trust,
                                       std::string * reason_out = nullptr) noexcept;

struct DeviceGuardUserRequest {
    DesktopVramGuardMode         guard_mode = DesktopVramGuardMode::auto_detect;
    bool                         guard_explicit = false;
    bool                         guard_from_legacy_entrypoint = false; // True only for legacy .cfg or env
    UmaHeadroomTier              headroom_tier_req = UmaHeadroomTier::Auto;
    bool                         headroom_tier_explicit = false;
    std::optional<double>        max_pct_req;
    std::optional<std::uint64_t> uma_reserve_req_bytes;
    std::optional<std::uint64_t> driver_reserve_req_bytes;
    bool                         global_hard_lock_overrode_device_relax = false;
    bool                         global_headroom_tier_lock_overrode_device_relax = false;
};

struct DeviceBudgetInput {
    std::int32_t                 device_idx = 0;
    std::uint32_t                mem_pool_id = 0;
    std::string                  stable_device_id;
    UmaBudgetPlatform            platform = UmaBudgetPlatform::DiscreteGpu;
    DisplayProbeState            display_state = DisplayProbeState::Unknown;
    std::uint64_t                total_bytes = 0;
    std::uint64_t                base_avail_bytes = 0;
    bool                         base_avail_known = false;
    std::optional<std::uint64_t> tier_capacity_bytes; // Container-bounded total capacity for ratio scaling
    std::optional<std::uint64_t> cgroup_avail_bytes;  // Container-scoped available bytes for paired floor bounds
    std::vector<CgroupV2LevelBound> cgroup_v2_levels; // Per-level nested cgroup v2 (limit, eff_used, avail) bounds
    std::optional<std::uint64_t> used_bytes_override;
    std::optional<std::uint64_t> os_api_avail_cap_bytes;
    std::uint64_t                lmkd_pressure_reserve_bytes = 0;
    std::uint64_t                dgpu_driver_floor_bytes = 0;
    std::uint64_t                dgpu_gui_delta_bytes = kDefaultVramSafetyHeadroomBytes;
    std::optional<std::uint64_t> gui_delta_override_bytes;
    std::uint64_t                device_vram_cap_bytes = 0;
    std::uint64_t                sample_epoch = 0;
    DeviceGuardUserRequest       user_req{};
    PolicyPermissionState        allow_headless_override = PolicyPermissionState::Unset;
    PolicyPermissionState        allow_uma_relax         = PolicyPermissionState::Unset;
};

struct DeviceBudgetResult {
    std::int32_t          device_idx = 0;
    std::uint32_t         mem_pool_id = 0;
    std::string           stable_device_id;
    UmaBudgetPlatform     platform = UmaBudgetPlatform::DiscreteGpu;
    DisplayProbeState     display_state = DisplayProbeState::Unknown;
    PolicyPermissionState allow_headless_override = PolicyPermissionState::Unset;
    PolicyPermissionState allow_uma_relax         = PolicyPermissionState::Unset;
    UmaHeadroomTier       headroom_tier_requested = UmaHeadroomTier::Auto;
    UmaHeadroomTier       headroom_tier_effective = UmaHeadroomTier::Medium;
    std::int64_t          platform_offset_floor_bytes = 0;
    std::int64_t          platform_offset_gui_bytes = 0;
    std::int64_t          platform_offset_uma_bytes = 0;
    std::string           tier_formula_version;
    bool                  capacity_known = false;
    bool                  gui_delta_active = true;
    bool                  guard_forced_on = false;
    bool                  headless_override_applied = false;
    bool                  legacy_compat_exemption_used = false;
    bool                  uma_relax_applied = false;
    bool                  uma_relax_blocked_by_policy = false;
    bool                  max_pct_clamped_to_hard_cap = false;
    std::uint64_t         hard_floor_bytes = 0;
    std::uint64_t         gui_delta_bytes = 0;
    std::uint64_t         uma_reserve_default_bytes = 0;
    std::uint64_t         uma_reserve_effective_bytes = 0;
    std::uint64_t         h_raw_bytes = 0;
    std::uint64_t         h_eff_bytes = 0;
    std::uint64_t         recommended_r_bytes = 0;
    std::uint64_t         requested_c_bytes = 0;
    std::uint64_t         pre_policy_q_bytes = 0;
    std::uint64_t         authorized_d_bytes = 0;
    std::uint64_t         host_reserved_floor_bytes = 0;
    std::optional<std::uint64_t> cgroup_reserved_floor_bytes;
    std::uint64_t         sample_epoch = 0;
    std::optional<double> effective_explicit_max_pct;
    std::string           tier_name;
    std::string           guard_decision_reason;
    std::vector<std::string> warning_codes;
};

// Pure single-source H_raw / H_eff / R / C / Q / D budget calculator for one device.
DeviceBudgetResult compute_device_budget(const DeviceBudgetInput & in) noexcept;

struct PoolBudgetResult {
    std::uint32_t         mem_pool_id = 0;
    UmaBudgetPlatform     platform = UmaBudgetPlatform::DiscreteGpu;
    UmaHeadroomTier       headroom_tier_requested = UmaHeadroomTier::Auto;
    UmaHeadroomTier       headroom_tier_effective = UmaHeadroomTier::Medium;
    std::int64_t          platform_offset_floor_bytes = 0;
    std::int64_t          platform_offset_gui_bytes = 0;
    std::int64_t          platform_offset_uma_bytes = 0;
    std::string           tier_formula_version;
    bool                  capacity_known = false;
    bool                  has_free_sample_conflict = false;
    bool                  has_total_sample_conflict = false;
    bool                  has_topology_conflict = false;
    bool                  has_epoch_skew = false;
    bool                  any_gui_delta_active = false;
    bool                  uma_relax_applied = false;
    bool                  uma_relax_blocked_by_policy = false;
    std::uint64_t         base_avail_bytes = 0;
    std::uint64_t         hard_floor_bytes = 0;
    std::uint64_t         merged_gui_delta_bytes = 0;
    std::uint64_t         uma_reserve_default_bytes = 0;
    std::uint64_t         h_raw_bytes = 0;
    std::uint64_t         h_eff_bytes = 0;
    std::uint64_t         recommended_r_bytes = 0;
    std::uint64_t         requested_c_bytes = 0;
    std::uint64_t         pre_policy_q_bytes = 0;
    std::uint64_t         pool_cap_d_bytes = 0;
    std::uint64_t         host_reserved_floor_bytes = 0;
    std::optional<std::uint64_t> cgroup_reserved_floor_bytes;
    std::uint64_t         committed_bytes = 0;
    std::uint64_t         remaining_bytes = 0;
    std::uint64_t         sample_epoch = 0;
    std::vector<DeviceBudgetResult> per_device;
    std::vector<std::string>        warning_codes;
};

// Logical-index-invariant physical pool merge:
// - Deducts shared pool base reserves (hard_floor, uma_reserve) ONCE per physical pool.
// - Takes merged gui_delta = max_i(gui_delta_i) across all devices in the pool.
// - Never lets a ConfirmedHeadless peer waive protection or leak relax/override permission to the pool.
PoolBudgetResult compute_shared_pool_budget(
    const std::vector<DeviceBudgetInput> & pool_devices,
    std::uint64_t post_sample_committed_bytes = 0ULL) noexcept;

// Computes remaining post-model UMA headroom without double-subtracting host OS reserves from
// OS/API working-set caps (e.g. Apple Silicon Metal recommendedMaxWorkingSetSize or AMDGPU GTT):
// applies uma_reserved_floor_bytes in the physical host RAM domain, applies cgroup_reserved_floor_bytes
// in the container cgroup v2 domain when present, and intersects with live GPU/API free bytes.
std::uint64_t compute_uma_post_model_remaining_bytes(
    std::uint64_t live_gpu_free_bytes,
    std::optional<std::uint64_t> live_host_phys_avail_bytes,
    std::optional<std::uint64_t> live_host_cgroup_avail_bytes,
    std::optional<std::uint64_t> uma_reserved_floor_bytes,
    std::optional<std::uint64_t> cgroup_reserved_floor_bytes = std::nullopt) noexcept;

// OS watermark re-check and hotplug / device-loss recovery contract.
enum class WatermarkRecoveryAction : std::uint8_t {
    Continue              = 0,
    PauseAndContextReload = 1, // G4: context-only budget change -> pause new reservations & reload context
    PauseAndModelReload   = 2, // G5: topology / device placement changed -> pause & reload model
    StopDeviceAndReclaim  = 3, // Device lost/removed -> stop device work & reclaim before G5 reload
};

const char * watermark_recovery_action_name(WatermarkRecoveryAction action) noexcept;

struct WatermarkRecheckInput {
    std::uint32_t mem_pool_id = 0;
    std::uint64_t baseline_cap_d_bytes = 0;
    std::uint64_t current_cap_d_bytes = 0;
    std::uint64_t committed_bytes = 0;
    std::uint64_t pending_new_request_bytes = 0;
    std::uint64_t overlap_old_context_bytes = 0; // Old context resident during overlapping G4 switch
    bool          device_lost = false;
    bool          topology_or_placement_changed = false;
};

struct WatermarkRecheckDecision {
    WatermarkRecoveryAction action = WatermarkRecoveryAction::Continue;
    bool                    pause_new_reservations = false;
    bool                    must_stop_device_first = false;
    bool                    published_layout_mutated = false; // Always false: never silently mutate published layout
    MutabilityGranularity   required_reload = MutabilityGranularity::G4_ContextReload;
    std::uint64_t           effective_peak_bytes = 0;
    std::uint64_t           remaining_bytes = 0;
    std::string             reason;
};

WatermarkRecheckDecision evaluate_os_watermark_recheck(const WatermarkRecheckInput & in) noexcept;

} // namespace ppr
