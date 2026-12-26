#pragma once

#include "ppr/expert_source.hpp"

#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace ppr {

inline constexpr std::uint64_t kDefaultMaxDeviceChunkBytes = 4ULL * 1024 * 1024 * 1024;
// Calibrated v0.6.12: sysfs_free already deducts live desktop VRAM and post-KV runtime pools
// are budgeted separately (compute + drv + streaming/MTP extra). 1.5 GiB headroom keeps all
// Full-KV, GLM, and Streaming-KV + MTP peaks strictly below desktop redline while reclaiming
// +512 MiB for MoE residency (stricter limits remain available via PPR_DESKTOP_VRAM_MAX_PCT).
inline constexpr std::uint64_t kDefaultVramSafetyHeadroomBytes = 1536ULL * 1024 * 1024;
// On macOS Metal UMA, MTLDevice.recommendedMaxWorkingSetSize already reserves OS/WindowServer memory
// (~33% of physical RAM, e.g. ~5.33 GiB on 16 GiB UMA); keep a 512 MiB buffer above the Metal cap
// rather than double-charging Linux's 1536 MiB discrete-GPU compositor reserve.
inline constexpr std::uint64_t kMacosUmaVramSafetyHeadroomBytes = 512ULL * 1024 * 1024;
inline constexpr std::uint64_t kHeadlessVramReserveBytes = 256ULL * 1024 * 1024;
inline constexpr std::uint64_t kDesktopMinFreeVramGuardBytes = 512ULL * 1024 * 1024;
inline constexpr std::uint64_t kHeadlessMinFreeVramGuardBytes = 128ULL * 1024 * 1024;

// Controls whether Type C reserves extra VRAM headroom to avoid crashing an active
// Wayland/X11 desktop compositor. In `auto_detect` (default), startup probes both
// session env and OS compositor/DRM display state (so SSH into a desktop host is
// still detected as desktop, while pure headless CLI reclaims the full headroom).
enum class DesktopVramGuardMode : std::uint8_t {
    auto_detect = 0,
    always_on = 1,
    off = 2,
};

const char * desktop_vram_guard_mode_name(DesktopVramGuardMode mode) noexcept;
DesktopVramGuardMode parse_desktop_vram_guard_mode(std::string_view raw);

struct DesktopEnvironmentProbe {
    bool desktop_active = false;
    bool env_gui_present = false;
    bool compositor_socket_present = false;
    bool drm_display_enabled = false;
    std::string reason = "headless_cli";

    std::string json() const;
};

DesktopEnvironmentProbe probe_desktop_environment() noexcept;

// Per-device 3-state display/render activity probe state.
// Unknown is ALWAYS conservatively protected unless authorized by a trusted policy.
enum class DisplayProbeState : std::uint8_t {
    Active            = 0,
    ConfirmedHeadless = 1,
    Unknown           = 2,
};

const char * display_probe_state_name(DisplayProbeState state) noexcept;

// Canonicalizes a stable physical device identifier (e.g. bare "0000:03:00.0" or "03:00.0" -> "pci:0000:03:00.0").
std::string canonicalize_stable_device_id(std::string_view raw_id);
bool stable_device_ids_match(std::string_view lhs, std::string_view rhs) noexcept;

struct DeviceDisplayProbe {
    std::string       stable_device_id;
    std::int32_t      logical_device_idx = -1;
    std::uint32_t     mem_pool_id = 0;
    DisplayProbeState display_state = DisplayProbeState::Unknown;
    bool              has_display_output_evidence = false;
    bool              has_render_activity_evidence = false;
    bool              is_wsl2_dxg = false;
    bool              is_tcc_mode = false;
    bool              is_session0_unavailable = false;
    std::uint64_t     probe_timestamp_ns = 0;
    std::string       probe_reason = "unprobed_unknown";
    std::optional<std::uint64_t> os_api_avail_cap_bytes;
    bool              drm_vram_telemetry_available = false;
    std::uint64_t     drm_vram_used_bytes = 0;
    std::uint64_t     drm_vram_total_bytes = 0;
    std::uint64_t     lmkd_pressure_reserve_bytes = 0;

    bool requires_default_protection() const noexcept {
        return display_state != DisplayProbeState::ConfirmedHeadless;
    }

    std::string json() const;
};

enum class LinuxRenderActivityProof : std::uint8_t {
    Unproven      = 0,
    ConfirmedIdle = 1,
    ActiveRender  = 2,
};

struct LinuxDrmProbeOptions {
    std::string drm_root = "/sys/class/drm";
    std::string dri_debug_root = "/sys/kernel/debug/dri";
    std::string wsl2_dxg_path = "/dev/dxg";
    std::optional<bool> env_gui_present;
    std::optional<bool> compositor_socket_present;
    std::optional<LinuxRenderActivityProof> render_activity_override;
};

// Linux per-device DRM display probe bound strictly via PCI_SLOT_NAME in cardN/device/uevent.
// Never assumes card0 or logical device 0 is the primary display.
DeviceDisplayProbe probe_linux_device_display_in_root(
    const std::string & pci_bus_id,
    const LinuxDrmProbeOptions & opts = {},
    std::int32_t logical_device_idx = -1,
    std::uint32_t mem_pool_id = 0) noexcept;

struct MacosMetalProbeInput {
    std::uint64_t registry_id = 0;
    bool          display_attachment_known = true; // False when live probe could not prove display attachment -> Unknown
    bool          is_headless = false; // MTLDevice.isHeadless (display attachment only; never waives UMA OS floor)
    std::optional<bool> has_gui_session;
    std::uint64_t recommended_max_working_set_bytes = 0;
    std::uint64_t current_allocated_bytes = 0;
    // Fixed Metal engine backend already computes sat_sub(recommendedMaxWorkingSetSize, currentAllocatedSize).
    // Keep true when consuming engine-reported free bytes to guarantee single subtraction.
    bool          engine_already_subtracted_allocated = true;
    std::uint64_t engine_reported_free_bytes = 0;
    std::uint64_t host_avail_bytes = 0;
    bool          host_avail_known = false;
};

DeviceDisplayProbe evaluate_macos_device_display(
    const MacosMetalProbeInput & in,
    std::int32_t logical_device_idx = -1,
    std::uint32_t mem_pool_id = 0) noexcept;

struct WindowsDxgiProbeInput {
    std::uint32_t luid_high = 0;
    std::uint32_t luid_low = 0;
    std::uint32_t adapter_index = 0;
    std::uint32_t node_index = 0;
    bool          non_local_segment = false;
    bool          is_tcc_mode = false;
    bool          session0_enum_outputs_unavailable = false;
    bool          enum_outputs_succeeded = false;
    bool          any_output_attached_to_desktop = false; // DXGI_OUTPUT_DESC::AttachedToDesktop
    bool          has_render_activity_evidence = false;
    bool          confirmed_no_render = false;
    bool          dxgi_query_ok = false; // IDXGIAdapter3::QueryVideoMemoryInfo succeeded
    std::uint64_t dxgi_budget_bytes = 0;
    std::uint64_t dxgi_current_usage_bytes = 0;
};

DeviceDisplayProbe evaluate_windows_device_display(
    const WindowsDxgiProbeInput & in,
    std::int32_t logical_device_idx = -1,
    std::uint32_t mem_pool_id = 0) noexcept;

struct AndroidMobileProbeInput {
    std::string   device_tag;
    bool          adb_shell_restricted = true;
    bool          surfaceflinger_known_active = true;
    std::uint64_t lmkd_pressure_reserve_bytes = 0;
};

DeviceDisplayProbe evaluate_android_device_display(
    const AndroidMobileProbeInput & in,
    std::int32_t logical_device_idx = -1,
    std::uint32_t mem_pool_id = 0) noexcept;

// Computes additional conservative lmkd pressure reserve bytes from Android MemTotal/MemAvailable
// and optional Linux PSI (/proc/pressure/memory) averages (0 when memory pressure is benign).
std::uint64_t compute_android_lmkd_pressure_reserve(
    std::uint64_t mem_total_bytes,
    std::uint64_t mem_avail_bytes,
    double psi_some_avg10 = 0.0,
    double psi_full_avg10 = 0.0) noexcept;

// Live OS probe for Android LMKD pressure reserve bytes (returns 0 on non-Android platforms).
std::uint64_t probe_live_android_lmkd_pressure_reserve_bytes() noexcept;

struct CgroupV2LevelBound {
    std::uint64_t limit_bytes = 0;
    std::uint64_t effective_used_bytes = 0;
    std::uint64_t avail_bytes = 0;
};

struct CgroupV2MemoryReading {
    bool                         observed = false;
    bool                         missing_current_at_limited_level = false;
    std::optional<std::uint64_t> limit_bytes;
    std::optional<std::uint64_t> current_bytes;
    std::optional<std::uint64_t> inactive_file_bytes;
    std::optional<std::uint64_t> incremental_avail_bytes;
    std::vector<CgroupV2LevelBound> limited_levels;
};

// Walks rel_group_path up to mount_root computing container incremental available RAM
// from cgroup v2 memory.max, memory.current, and memory.stat (inactive_file).
CgroupV2MemoryReading probe_cgroup_v2_memory_in_root(
    const std::string & mount_root,
    const std::string & rel_group_path) noexcept;

CgroupV2MemoryReading probe_live_cgroup_v2_memory() noexcept;

struct ResolvedDesktopVramGuard {
    DesktopVramGuardMode requested_mode = DesktopVramGuardMode::auto_detect;
    DesktopEnvironmentProbe probe;
    bool guard_active = true;
    std::uint64_t safety_headroom_bytes = kDefaultVramSafetyHeadroomBytes;
    std::uint64_t min_free_vram_guard_bytes = kDesktopMinFreeVramGuardBytes;
    bool unsafe_override_warning = false;

    std::string json() const;
};

ResolvedDesktopVramGuard resolve_desktop_vram_guard(
    DesktopVramGuardMode mode,
    const DesktopEnvironmentProbe & probe,
    std::uint64_t custom_headroom_bytes = 0);

ResolvedDesktopVramGuard resolve_device_desktop_vram_guard(
    DesktopVramGuardMode mode,
    const DeviceDisplayProbe & dev_probe,
    std::uint64_t custom_headroom_bytes = 0);

// Parses optional PPR_DESKTOP_VRAM_MAX_PCT (valid range [50.0, 99.5]; 0.0 if unset/off/auto/invalid).
// Strictly allocation-free to uphold noexcept without risking std::terminate on std::bad_alloc.
inline double parse_desktop_vram_max_pct_env() noexcept {
    if (const char * pct_env = std::getenv("PPR_DESKTOP_VRAM_MAX_PCT"); pct_env && *pct_env) {
        const char * start = pct_env;
        while (*start != '\0' && std::isspace(static_cast<unsigned char>(*start))) {
            ++start;
        }
        const char * stop = start;
        while (*stop != '\0') {
            ++stop;
        }
        while (stop > start && std::isspace(static_cast<unsigned char>(stop[-1]))) {
            --stop;
        }
        const std::string_view sv(start, static_cast<std::size_t>(stop - start));
        auto ieq = [](std::string_view a, std::string_view b) noexcept -> bool {
            if (a.size() != b.size()) return false;
            for (std::size_t i = 0; i < a.size(); ++i) {
                if (std::tolower(static_cast<unsigned char>(a[i])) !=
                    std::tolower(static_cast<unsigned char>(b[i]))) {
                    return false;
                }
            }
            return true;
        };
        if (sv.empty() || sv == "0" || ieq(sv, "off") || ieq(sv, "auto") || ieq(sv, "none")) {
            return 0.0;
        }
        char * end = nullptr;
        const double pv = std::strtod(start, &end);
        while (end && *end != '\0' && std::isspace(static_cast<unsigned char>(*end))) {
            ++end;
        }
        if (end != start && end && *end == '\0' && std::isfinite(pv) && pv >= 50.0 && pv <= 99.5) {
            return pv;
        }
        std::fprintf(stderr,
                     "[ppr-config] warning: ignoring invalid PPR_DESKTOP_VRAM_MAX_PCT='%s' "
                     "(expected 0|off|auto|none or numeric value in [50.0, 99.5])\n",
                     pct_env);
    }
    return 0.0;
}

// Single source of truth for per-device effective GUI VRAM headroom used by pre-KV planning,
// post-KV expert pool settlement (VramPlacementPlanner::settle_post_kv), and diagnostics.
// When max_pct_override < 0.0 (default for standalone callers without ResolvedRuntimeConfig),
// falls back to PPR_DESKTOP_VRAM_MAX_PCT env. When max_pct_override >= 0.0 (resolved 6-layer value,
// including explicit 0.0 from --desktop-vram-max-pct=off/0/auto), respects it authoritatively
// without re-reading lower-precedence env.
inline std::uint64_t compute_effective_desktop_headroom(
    const ResolvedDesktopVramGuard & guard,
    std::uint64_t total_vram_bytes,
    double max_pct_override = -1.0) noexcept {
    std::uint64_t eff = guard.safety_headroom_bytes;
    const double pct = (max_pct_override < 0.0)
        ? parse_desktop_vram_max_pct_env()
        : max_pct_override;
    if (guard.guard_active && pct >= 50.0 && pct <= 99.5 && total_vram_bytes > 0) {
        const double reserve_frac = (100.0 - pct) / 100.0;
        const auto pct_headroom = static_cast<std::uint64_t>(
            static_cast<double>(total_vram_bytes) * reserve_frac);
        if (pct_headroom > eff) {
            eff = pct_headroom;
        }
    }
    return eff;
}

enum class DeviceStreamKind : std::uint8_t {
    compute = 0,
    transfer_h2d = 1,
    transfer_d2h = 2,
};

const char * device_stream_kind_name(DeviceStreamKind stream) noexcept;

struct SysfsVramInfo {
    bool available = false;
    std::uint64_t total_vram_bytes = 0;
    std::uint64_t used_vram_bytes = 0;
    std::uint64_t free_vram_bytes = 0;
    bool gtt_available = false;
    std::uint64_t total_gtt_bytes = 0;
    std::uint64_t used_gtt_bytes = 0;
    std::uint64_t free_gtt_bytes = 0;
    std::string card_name;
    std::string pci_bus_id;
    bool matched_by_pci = false;
    bool identity_ambiguous = false;
};

// Queries Linux DRM sysfs (/sys/class/drm/card*/device/mem_info_{vram,gtt}_{total,used}) to capture
// true system-wide VRAM/GTT usage (including Wayland/X11 desktop compositors that ROCm hipMemGetInfo
// does not always subtract from process-local free VRAM).
// Prefer passing exact PCI bus ID (e.g. "0000:03:00.0") to avoid same-capacity multi-GPU ambiguity.
SysfsVramInfo query_linux_drm_vram_info(const std::string & pci_bus_id = "",
                                        std::uint64_t expected_total_bytes = 0) noexcept;

// Testable overload accepting a custom DRM sysfs root directory (defaults to "/sys/class/drm").
SysfsVramInfo query_linux_drm_vram_info_in_root(const std::string & drm_root,
                                                const std::string & pci_bus_id = "",
                                                std::uint64_t expected_total_bytes = 0) noexcept;

// Queries Linux ROCm KFD topology (/sys/class/kfd/kfd/topology/nodes/*/properties) for exact
// compute-unit count (simd_count / simd_per_cu) matching `pci_bus_id` via domain + location_id.
// Returns 0 when KFD topology is unavailable or pci_bus_id cannot be matched (zero model hardcoding).
std::uint32_t query_linux_kfd_cu_count(const std::string & pci_bus_id) noexcept;
std::uint32_t query_linux_kfd_cu_count_in_root(const std::string & kfd_nodes_root,
                                               const std::string & pci_bus_id) noexcept;

struct EffectiveUmaVram {
    std::uint64_t total_bytes = 0;
    std::uint64_t free_bytes = 0;
    bool used_gtt_pool = false;
};

// Single source of truth for ROCm/HIP integrated/UMA effective total/free memory resolution.
// Promotes a small BIOS carveout to kernel-reported GTT ONLY when matched by exact PCI bus ID
// AND compute units >= 8 AND GTT >= 4 GiB; never inflates above GTT or free_b and never promotes
// weak (< 8 CU) integrated GPUs.
EffectiveUmaVram resolve_rocm_uma_vram(
    std::uint64_t api_total_bytes,
    std::uint64_t api_free_bytes,
    std::uint32_t cu_count,
    const SysfsVramInfo & sysfs,
    std::optional<std::uint64_t> host_avail_bytes) noexcept;

enum class DeviceTopologyClass : std::uint8_t {
    unknown = 0,
    discrete_gpu = 1,   // Dedicated VRAM + PCIe (dual-tier VRAM CS + Host HS + optional ColdExpertExecutor)
    strong_uma_gpu = 2, // Unified memory + strong GPU (cu >= 8; single zero-copy pool, no CPU cold split)
    weak_igpu = 3,      // Unified memory + weak GPU (cu < 8, e.g. 2 CU iGPU; fail-closed rejected)
    cpu_only = 4,       // Host CPU-only execution (no GPU offload active)
};

const char * device_topology_name(DeviceTopologyClass topology) noexcept;
DeviceTopologyClass parse_device_topology_class(std::string_view raw);
DeviceTopologyClass classify_device_topology(bool is_integrated_or_uma,
                                             std::uint32_t compute_units,
                                             std::uint64_t total_vram_bytes) noexcept;

struct DeviceInfo {
    std::string backend_name;      // e.g. "hip", "cuda", "vulkan", "host_mock"
    std::string device_name;       // GPU device name reported by backend
    std::string arch_name;         // e.g. "gfx1100"
    std::string pci_bus_id;        // e.g. "0000:03:00.0"
    std::int32_t device_index = -1;
    std::uint32_t compute_units = 0;
    std::uint64_t total_vram_bytes = 0;
    std::uint64_t free_vram_bytes = 0;
    std::uint64_t max_chunk_bytes = kDefaultMaxDeviceChunkBytes;
    bool discrete_gpu = true;
    bool is_tcc_mode = false;
    bool supports_timeline_fence = true;
    bool supports_host_cached_d2h = true;
    DeviceTopologyClass topology = DeviceTopologyClass::unknown;
};

// Platform-dispatched per-device 3-state display probe (Linux / macOS / Windows / Android).
// Never assumes logical_device_idx == 0 is the primary display device.
DeviceDisplayProbe probe_device_display_for_device_info(
    const DeviceInfo & info,
    std::int32_t logical_device_idx = -1,
    std::uint32_t mem_pool_id = 0) noexcept;

// Opaque chunk handle for <= max_chunk_bytes device-local storage.
// On HIP/CUDA, base_ptr is a device pointer; on Vulkan it may be a mapped/opaque
// handle paired with backend_handle (VkBuffer / VkDeviceMemory).
struct DeviceChunk {
    void * base_ptr = nullptr;
    std::size_t bytes = 0;
    std::uint64_t backend_handle = 0;

    bool valid() const noexcept { return base_ptr != nullptr && bytes > 0; }
};

// Pre-allocated, page-aligned pinned host memory buffer for zero-overhead DMA H2D/D2H.
struct PinnedHostBuffer {
    void * host_ptr = nullptr;
    std::size_t bytes = 0;
    std::uint64_t backend_handle = 0;

    bool valid() const noexcept { return host_ptr != nullptr && bytes > 0; }
};

// Backend-agnostic GPU slot & transfer primitive interface.
// Core PPR (DeviceSlotPool, PinnedRing, schedulers) depends ONLY on this interface
// and never includes HIP, CUDA, or Vulkan headers.
class DeviceSlotBackend {
public:
    virtual ~DeviceSlotBackend() = default;

    virtual DeviceInfo query_device_info() const = 0;
    virtual std::uint64_t query_free_vram_bytes() const = 0;

    // Allocates one contiguous device-local chunk of `bytes` (must be > 0 and <= max_chunk_bytes).
    // Throws ppr::Error(Failure::allocation / Failure::insufficient_budget) on failure; never spills.
    virtual DeviceChunk alloc_device_chunk(std::size_t bytes) = 0;
    virtual void free_device_chunk(DeviceChunk & chunk) noexcept = 0;

    // Allocates page-aligned pinned host memory (startup-only; never called on hot token path).
    virtual PinnedHostBuffer alloc_pinned_host(std::size_t bytes, std::size_t alignment = 4096) = 0;
    virtual void free_pinned_host(PinnedHostBuffer & buf) noexcept = 0;

    // Asynchronous host <-> device copies on the specified stream.
    virtual void copy_h2d_async(const DeviceChunk & dst_chunk, std::size_t dst_offset,
                                const void * src_host, std::size_t bytes,
                                DeviceStreamKind stream = DeviceStreamKind::transfer_h2d) = 0;
    virtual void copy_d2h_async(void * dst_host, const DeviceChunk & src_chunk,
                                std::size_t src_offset, std::size_t bytes,
                                DeviceStreamKind stream = DeviceStreamKind::transfer_d2h) = 0;

    // Monotonic non-zero completion fence primitives mapping 1:1 to hipEvent / cudaEvent /
    // VK_KHR_timeline_semaphore.
    virtual std::uint64_t record_fence(DeviceStreamKind stream) = 0;
    virtual bool query_fence(std::uint64_t fence) const = 0;
    // Blocks host until fence completes or timeout_ns expires (0 = unbounded).
    virtual bool wait_fence_host(std::uint64_t fence, std::uint64_t timeout_ns = 0) = 0;
    // Enqueues non-blocking device-side dependency on `waiting_stream`.
    virtual bool wait_fence_stream(DeviceStreamKind waiting_stream, std::uint64_t fence) = 0;
    virtual void synchronize_stream(DeviceStreamKind stream) = 0;

    // Optional native stream handle for engine interop (e.g. hipStream_t / cudaStream_t).
    virtual void * native_stream(DeviceStreamKind) noexcept { return nullptr; }
};

struct HostMockDeviceConfig {
    std::uint64_t total_vram_bytes = 20ULL * 1024 * 1024 * 1024;
    std::uint64_t initial_used_vram_bytes = 2ULL * 1024 * 1024 * 1024;
    std::uint64_t max_chunk_bytes = kDefaultMaxDeviceChunkBytes;
    bool async_transfer_thread = true;
    std::uint64_t simulated_copy_delay_us = 0;
    std::string device_name = "HostMock Discrete GPU";
    std::string arch_name = "mock_gfx";
    std::string pci_bus_id = "0000:ff:00.0";
};

// Thread-safe CPU-backed mock implementation of DeviceSlotBackend for unit,
// concurrency (TSan), UBSan, and fault-injection testing without GPU hardware.
class HostMockDeviceBackend final : public DeviceSlotBackend {
public:
    explicit HostMockDeviceBackend(HostMockDeviceConfig config = {});
    ~HostMockDeviceBackend() override;

    HostMockDeviceBackend(const HostMockDeviceBackend &) = delete;
    HostMockDeviceBackend & operator=(const HostMockDeviceBackend &) = delete;

    DeviceInfo query_device_info() const override;
    std::uint64_t query_free_vram_bytes() const override;

    DeviceChunk alloc_device_chunk(std::size_t bytes) override;
    void free_device_chunk(DeviceChunk & chunk) noexcept override;

    PinnedHostBuffer alloc_pinned_host(std::size_t bytes, std::size_t alignment = 4096) override;
    void free_pinned_host(PinnedHostBuffer & buf) noexcept override;

    void copy_h2d_async(const DeviceChunk & dst_chunk, std::size_t dst_offset,
                        const void * src_host, std::size_t bytes,
                        DeviceStreamKind stream = DeviceStreamKind::transfer_h2d) override;
    void copy_d2h_async(void * dst_host, const DeviceChunk & src_chunk,
                        std::size_t src_offset, std::size_t bytes,
                        DeviceStreamKind stream = DeviceStreamKind::transfer_d2h) override;

    std::uint64_t record_fence(DeviceStreamKind stream) override;
    bool query_fence(std::uint64_t fence) const override;
    bool wait_fence_host(std::uint64_t fence, std::uint64_t timeout_ns = 0) override;
    bool wait_fence_stream(DeviceStreamKind waiting_stream, std::uint64_t fence) override;
    void synchronize_stream(DeviceStreamKind stream) override;

    // Fault-injection and introspection hooks for tests.
    void set_fail_alloc(bool fail) noexcept { fail_alloc_.store(fail, std::memory_order_release); }
    void set_fail_copy(bool fail) noexcept { fail_copy_.store(fail, std::memory_order_release); }
    void set_fail_stream_wait(bool fail) noexcept { fail_stream_wait_.store(fail, std::memory_order_release); }
    std::uint64_t allocated_device_bytes() const;
    std::uint64_t allocated_pinned_bytes() const;
    std::size_t live_chunk_count() const;
    std::uint64_t h2d_calls() const noexcept { return h2d_calls_.load(std::memory_order_relaxed); }
    std::uint64_t h2d_bytes() const noexcept { return h2d_bytes_.load(std::memory_order_relaxed); }
    std::uint64_t d2h_calls() const noexcept { return d2h_calls_.load(std::memory_order_relaxed); }
    std::uint64_t stream_wait_calls() const noexcept { return stream_wait_calls_.load(std::memory_order_relaxed); }
    std::uint64_t host_wait_calls() const noexcept { return host_wait_calls_.load(std::memory_order_relaxed); }

private:
    struct PendingOp {
        enum class Kind : std::uint8_t { h2d, d2h, fence };
        Kind kind = Kind::fence;
        void * dst = nullptr;
        const void * src = nullptr;
        std::size_t bytes = 0;
        std::uint64_t fence = 0;
    };

    void worker_loop();
    void validate_chunk_bounds(const DeviceChunk & chunk, std::size_t offset, std::size_t bytes) const;

    HostMockDeviceConfig config_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::uint64_t allocated_device_bytes_ = 0;
    std::uint64_t allocated_pinned_bytes_ = 0;
    std::size_t live_chunks_ = 0;
    std::uint64_t next_fence_ = 1;
    std::uint64_t completed_fence_ = 0;
    std::deque<PendingOp> queue_;
    bool stop_ = false;
    std::thread worker_;

    std::atomic<bool> fail_alloc_{false};
    std::atomic<bool> fail_copy_{false};
    std::atomic<bool> fail_stream_wait_{false};
    std::atomic<std::uint64_t> h2d_calls_{0};
    std::atomic<std::uint64_t> h2d_bytes_{0};
    std::atomic<std::uint64_t> d2h_calls_{0};
    std::atomic<std::uint64_t> stream_wait_calls_{0};
    std::atomic<std::uint64_t> host_wait_calls_{0};
};

} // namespace ppr
