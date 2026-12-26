#include "ppr/device_backend.hpp"
#include "ppr/startup_capacity.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#ifndef _WIN32
#include <dirent.h>
#include <unistd.h>
#ifdef __APPLE__
#include <dlfcn.h>
#endif
#else
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <malloc.h>
#include <windows.h>
#include <dxgi1_4.h>
#endif

namespace ppr {
namespace {

bool env_nonempty(const char * name) noexcept {
    const char * v = std::getenv(name);
    return v != nullptr && *v != '\0';
}

std::uint64_t now_steady_ns() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

std::uint64_t sat_sub_dev(std::uint64_t a, std::uint64_t b) noexcept {
    return (a > b) ? (a - b) : 0ULL;
}

bool is_pci_bdf_token(std::string_view s) noexcept {
    auto is_hex = [](char c) noexcept -> bool {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    };
    if (s.size() == 12u && s[4] == ':' && s[7] == ':' && s[10] == '.') {
        for (std::size_t i : {0u, 1u, 2u, 3u, 5u, 6u, 8u, 9u, 11u}) {
            if (!is_hex(s[i])) return false;
        }
        return true;
    }
    if (s.size() == 7u && s[2] == ':' && s[5] == '.') {
        for (std::size_t i : {0u, 1u, 3u, 4u, 6u}) {
            if (!is_hex(s[i])) return false;
        }
        return true;
    }
    return false;
}

std::string json_escape_dev(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2u);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

std::optional<std::uint64_t> parse_u64_strict_sv(std::string_view sv) noexcept {
    if (sv.empty()) {
        return std::nullopt;
    }
    std::uint64_t val = 0;
    const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), val);
    if (res.ec != std::errc{} || res.ptr != sv.data() + sv.size()) {
        return std::nullopt;
    }
    return val;
}

#if !defined(_WIN32) && !defined(__APPLE__) && !defined(__ANDROID__)
bool dir_has_prefix_entry(const std::string & dir_path, const char * prefix) noexcept {
    DIR * dir = ::opendir(dir_path.c_str());
    if (!dir) {
        return false;
    }
    const std::size_t plen = std::strlen(prefix);
    bool found = false;
    while (struct dirent * ent = ::readdir(dir)) {
        if (std::strncmp(ent->d_name, prefix, plen) == 0 && ent->d_name[plen] != '\0') {
            found = true;
            break;
        }
    }
    ::closedir(dir);
    return found;
}

bool probe_drm_display_enabled() noexcept {
    DIR * dir = ::opendir("/sys/class/drm");
    if (!dir) {
        return false;
    }
    bool enabled = false;
    while (struct dirent * ent = ::readdir(dir)) {
        const char * name = ent->d_name;
        if (std::strncmp(name, "card", 4) != 0 || std::strchr(name, '-') == nullptr) {
            continue;
        }
        std::ifstream f(std::string("/sys/class/drm/") + name + "/enabled");
        std::string val;
        if (f >> val && val == "enabled") {
            enabled = true;
            break;
        }
    }
    ::closedir(dir);
    return enabled;
}
#endif

bool read_sysfs_u64(const std::string & path, std::uint64_t & out) noexcept {
    std::ifstream f(path);
    unsigned long long v = 0;
    if (!(f >> v)) {
        return false;
    }
    out = static_cast<std::uint64_t>(v);
    return true;
}

std::string to_lower_ascii(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return s;
}

std::string normalize_pci_bus_id(std::string s) {
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ' || s.back() == '\t')) {
        s.pop_back();
    }
    std::size_t first = 0;
    while (first < s.size() && (s[first] == ' ' || s[first] == '\t')) {
        ++first;
    }
    if (first > 0) {
        s.erase(0, first);
    }
    s = to_lower_ascii(std::move(s));
    // Normalize short "bb:dd.f" form to canonical "0000:bb:dd.f".
    if (s.size() == 7 && s[2] == ':' && s[5] == '.') {
        s = "0000:" + s;
    }
    return s;
}

std::string read_sysfs_pci_slot_name(const std::string & card_dev_dir) noexcept {
    try {
        std::ifstream f(card_dev_dir + "/uevent");
        std::string line;
        constexpr const char * kPrefix = "PCI_SLOT_NAME=";
        const std::size_t plen = std::strlen(kPrefix);
        while (std::getline(f, line)) {
            if (line.compare(0, plen, kPrefix) == 0) {
                return normalize_pci_bus_id(line.substr(plen));
            }
        }
    } catch (...) {
        return {};
    }
    return {};
}

bool sysfs_card_matches_pci(const std::string & card_dev_dir, const std::string & pci_bus_id,
                            std::string * card_pci_out = nullptr) noexcept {
    const std::string card_pci = read_sysfs_pci_slot_name(card_dev_dir);
    if (card_pci_out) {
        *card_pci_out = card_pci;
    }
    if (pci_bus_id.empty() || card_pci.empty()) {
        return false;
    }
    return card_pci == normalize_pci_bus_id(pci_bus_id);
}

bool total_within_2pct(std::uint64_t a, std::uint64_t b) noexcept {
    if (a == 0 || b == 0) {
        return false;
    }
    const std::uint64_t hi = std::max(a, b);
    const std::uint64_t lo = std::min(a, b);
    return (hi - lo) <= (hi / 50); // <= 2%
}

#ifdef _WIN32
void * alloc_aligned_host(std::size_t bytes, std::size_t alignment) {
    if (alignment < sizeof(void *) || (alignment & (alignment - 1)) != 0) {
        throw Error(Failure::invalid_group, "pinned host alignment must be a power of two >= sizeof(void*)");
    }
    void * ptr = _aligned_malloc(bytes, alignment);
    if (!ptr) {
        throw Error(Failure::allocation, "_aligned_malloc failed for pinned host buffer", 0, ENOMEM);
    }
    return ptr;
}
#else
void * alloc_aligned_host(std::size_t bytes, std::size_t alignment) {
    if (alignment < sizeof(void *) || (alignment & (alignment - 1)) != 0) {
        throw Error(Failure::invalid_group, "pinned host alignment must be a power of two >= sizeof(void*)");
    }
    void * ptr = nullptr;
    const int rc = ::posix_memalign(&ptr, alignment, bytes);
    if (rc != 0 || !ptr) {
        throw Error(Failure::allocation, "posix_memalign failed for pinned host buffer", 0, rc);
    }
    return ptr;
}
#endif

} // namespace

const char * device_topology_name(DeviceTopologyClass topology) noexcept {
    switch (topology) {
        case DeviceTopologyClass::discrete_gpu: return "discrete_gpu";
        case DeviceTopologyClass::strong_uma_gpu: return "strong_uma_gpu";
        case DeviceTopologyClass::weak_igpu: return "weak_igpu";
        case DeviceTopologyClass::cpu_only: return "cpu_only";
        case DeviceTopologyClass::unknown: return "unknown";
    }
    return "unknown";
}

DeviceTopologyClass parse_device_topology_class(std::string_view raw) {
    if (raw == "cpu_only") {
        return DeviceTopologyClass::cpu_only;
    }
    if (raw == "discrete_gpu") {
        return DeviceTopologyClass::discrete_gpu;
    }
    if (raw == "strong_uma_gpu") {
        return DeviceTopologyClass::strong_uma_gpu;
    }
    throw Error(Failure::invalid_group,
                "invalid topology='" + std::string(raw) +
                "' (expected cpu_only, discrete_gpu, or strong_uma_gpu)");
}

DeviceTopologyClass classify_device_topology(bool is_integrated_or_uma,
                                             std::uint32_t compute_units,
                                             std::uint64_t total_vram_bytes) noexcept {
    if (!is_integrated_or_uma) {
        if (compute_units == 0 || compute_units >= 4) {
            return DeviceTopologyClass::discrete_gpu;
        }
        return DeviceTopologyClass::weak_igpu;
    }
    // Unified Memory / integrated GPU: only strong UMA GPUs (e.g. >= 8 CUs and >= 4 GiB)
    // qualify for zero-copy single-pool execution; small desktop iGPUs (e.g. 2 CU) fail closed.
    if (compute_units >= 8 && total_vram_bytes >= (4ULL << 30)) {
        return DeviceTopologyClass::strong_uma_gpu;
    }
    return DeviceTopologyClass::weak_igpu;
}

const char * desktop_vram_guard_mode_name(DesktopVramGuardMode mode) noexcept {
    switch (mode) {
        case DesktopVramGuardMode::auto_detect: return "auto";
        case DesktopVramGuardMode::always_on: return "on";
        case DesktopVramGuardMode::off: return "off";
    }
    return "auto";
}

DesktopVramGuardMode parse_desktop_vram_guard_mode(std::string_view raw) {
    if (raw == "auto") {
        return DesktopVramGuardMode::auto_detect;
    }
    if (raw == "on" || raw == "1" || raw == "true") {
        return DesktopVramGuardMode::always_on;
    }
    if (raw == "off" || raw == "0" || raw == "false") {
        return DesktopVramGuardMode::off;
    }
    throw Error(Failure::invalid_group,
                "invalid desktop-vram-guard='" + std::string(raw) + "' (expected auto, on, or off)");
}

std::string DesktopEnvironmentProbe::json() const {
    std::ostringstream oss;
    oss << "{\"desktop_active\":" << (desktop_active ? "true" : "false")
        << ",\"env_gui_present\":" << (env_gui_present ? "true" : "false")
        << ",\"compositor_socket_present\":" << (compositor_socket_present ? "true" : "false")
        << ",\"drm_display_enabled\":" << (drm_display_enabled ? "true" : "false")
        << ",\"reason\":\"" << reason << "\"}";
    return oss.str();
}

DesktopEnvironmentProbe probe_desktop_environment() noexcept {
    DesktopEnvironmentProbe p;
#ifdef __ANDROID__
    // Android always runs SurfaceFlinger + LMKD; reserve mobile UMA safety headroom under auto guard.
    p.desktop_active = true;
    p.compositor_socket_present = true;
    p.reason = "android_surfaceflinger_lmkd";
    return p;
#elif defined(__APPLE__) && (defined(__arm64__) || defined(__aarch64__))
    // Apple Silicon macOS desktop runs WindowServer on shared unified memory; reserve calibrated UMA headroom.
    p.desktop_active = true;
    p.compositor_socket_present = true;
    p.reason = "macos_windowserver_uma";
    return p;
#elif defined(__APPLE__)
    // Intel/non-arm64 macOS desktop (may use discrete GPU); keep full 1536 MiB desktop compositor headroom.
    p.desktop_active = true;
    p.compositor_socket_present = true;
    p.reason = "macos_windowserver_desktop";
    return p;
#elif defined(_WIN32)
    DWORD sess_id = 0;
    if (::ProcessIdToSessionId(::GetCurrentProcessId(), &sess_id) && sess_id == 0) {
        p.desktop_active = true;
        p.reason = "windows_session0_conservative_desktop";
    } else {
        p.desktop_active = true;
        p.compositor_socket_present = true;
        p.reason = "windows_wddm_desktop";
    }
    return p;
#else
    try {
        const char * xdg_type = std::getenv("XDG_SESSION_TYPE");
        const bool xdg_gui = xdg_type &&
            (std::strcmp(xdg_type, "wayland") == 0 || std::strcmp(xdg_type, "x11") == 0);
        p.env_gui_present = env_nonempty("WAYLAND_DISPLAY") || env_nonempty("DISPLAY") || xdg_gui;

        std::string runtime_dir;
        if (const char * env_rt = std::getenv("XDG_RUNTIME_DIR"); env_rt && *env_rt != '\0') {
            runtime_dir = env_rt;
        } else {
            runtime_dir = "/run/user/" + std::to_string(static_cast<unsigned long>(::geteuid()));
        }
        const bool wayland_sock = dir_has_prefix_entry(runtime_dir, "wayland-");
        const bool x11_sock = dir_has_prefix_entry("/tmp/.X11-unix", "X");
        p.compositor_socket_present = wayland_sock || x11_sock;

        p.drm_display_enabled = probe_drm_display_enabled();
        p.desktop_active = p.env_gui_present || p.compositor_socket_present || p.drm_display_enabled;

        if (!p.desktop_active) {
            p.reason = "headless_cli";
        } else {
            std::string parts;
            auto append = [&](const char * tag) {
                if (!parts.empty()) parts += ',';
                parts += tag;
            };
            if (p.env_gui_present) append("env_gui");
            if (p.compositor_socket_present) append("compositor_socket");
            if (p.drm_display_enabled) append("drm_display");
            p.reason = "desktop_detected(" + parts + ")";
        }
    } catch (...) {
        // Fail safe on probe exception: assume desktop is active to protect compositor.
        p.desktop_active = true;
        p.reason = "probe_error_fail_safe_desktop";
    }
    return p;
#endif
}

std::string ResolvedDesktopVramGuard::json() const {
    std::ostringstream oss;
    oss << "{\"requested\":\"" << desktop_vram_guard_mode_name(requested_mode) << "\""
        << ",\"guard_active\":" << (guard_active ? "true" : "false")
        << ",\"safety_headroom_bytes\":" << safety_headroom_bytes
        << ",\"min_free_vram_guard_bytes\":" << min_free_vram_guard_bytes
        << ",\"unsafe_override_warning\":" << (unsafe_override_warning ? "true" : "false")
        << ",\"probe\":" << probe.json() << '}';
    return oss.str();
}

ResolvedDesktopVramGuard resolve_desktop_vram_guard(DesktopVramGuardMode mode,
                                                    const DesktopEnvironmentProbe & probe,
                                                    std::uint64_t custom_headroom_bytes) {
    ResolvedDesktopVramGuard r;
    r.requested_mode = mode;
    r.probe = probe;
    switch (mode) {
        case DesktopVramGuardMode::auto_detect:
            r.guard_active = probe.desktop_active;
            break;
        case DesktopVramGuardMode::always_on:
            r.guard_active = true;
            break;
        case DesktopVramGuardMode::off:
            r.guard_active = false;
            r.unsafe_override_warning = probe.desktop_active;
            break;
    }
    if (r.guard_active) {
        const std::uint64_t default_headroom = (probe.reason == "macos_windowserver_uma")
            ? kMacosUmaVramSafetyHeadroomBytes
            : kDefaultVramSafetyHeadroomBytes;
        const std::uint64_t base = custom_headroom_bytes > 0
            ? custom_headroom_bytes
            : default_headroom;
        r.safety_headroom_bytes = std::max(base, kDesktopMinFreeVramGuardBytes);
        r.min_free_vram_guard_bytes = kDesktopMinFreeVramGuardBytes;
    } else {
        const std::uint64_t base = custom_headroom_bytes > 0
            ? custom_headroom_bytes
            : kHeadlessVramReserveBytes;
        r.safety_headroom_bytes = std::max(base, kHeadlessMinFreeVramGuardBytes);
        r.min_free_vram_guard_bytes = kHeadlessMinFreeVramGuardBytes;
    }
    return r;
}

const char * display_probe_state_name(DisplayProbeState state) noexcept {
    switch (state) {
        case DisplayProbeState::Active:            return "active";
        case DisplayProbeState::ConfirmedHeadless: return "confirmed_headless";
        case DisplayProbeState::Unknown:           return "unknown";
    }
    return "unknown";
}

std::string canonicalize_stable_device_id(std::string_view raw_id) {
    std::string s(raw_id);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.pop_back();
    }
    std::size_t lead = 0;
    while (lead < s.size() && (s[lead] == ' ' || s[lead] == '\t')) {
        ++lead;
    }
    if (lead > 0) {
        s.erase(0, lead);
    }
    if (s.empty()) {
        return {};
    }
    s = to_lower_ascii(std::move(s));
    if (s.compare(0, 4, "pci:") == 0) {
        const std::string rest = normalize_pci_bus_id(s.substr(4));
        return rest.empty() ? std::string{} : ("pci:" + rest);
    }
    if (is_pci_bdf_token(s)) {
        return "pci:" + normalize_pci_bus_id(s);
    }
    return s;
}

bool stable_device_ids_match(std::string_view lhs, std::string_view rhs) noexcept {
    try {
        const std::string a = canonicalize_stable_device_id(lhs);
        const std::string b = canonicalize_stable_device_id(rhs);
        return !a.empty() && a == b;
    } catch (...) {
        return false;
    }
}

std::string DeviceDisplayProbe::json() const {
    std::ostringstream oss;
    oss << "{\"stable_device_id\":" << json_escape_dev(stable_device_id)
        << ",\"logical_device_idx\":" << logical_device_idx
        << ",\"mem_pool_id\":" << mem_pool_id
        << ",\"display_state\":" << json_escape_dev(display_probe_state_name(display_state))
        << ",\"has_display_output_evidence\":" << (has_display_output_evidence ? "true" : "false")
        << ",\"has_render_activity_evidence\":" << (has_render_activity_evidence ? "true" : "false")
        << ",\"is_wsl2_dxg\":" << (is_wsl2_dxg ? "true" : "false")
        << ",\"is_tcc_mode\":" << (is_tcc_mode ? "true" : "false")
        << ",\"is_session0_unavailable\":" << (is_session0_unavailable ? "true" : "false")
        << ",\"probe_timestamp_ns\":" << probe_timestamp_ns
        << ",\"probe_reason\":" << json_escape_dev(probe_reason);
    if (os_api_avail_cap_bytes.has_value()) {
        oss << ",\"os_api_avail_cap_bytes\":" << *os_api_avail_cap_bytes;
    } else {
        oss << ",\"os_api_avail_cap_bytes\":null";
    }
    oss << ",\"drm_vram_telemetry_available\":" << (drm_vram_telemetry_available ? "true" : "false")
        << ",\"drm_vram_used_bytes\":" << drm_vram_used_bytes
        << ",\"drm_vram_total_bytes\":" << drm_vram_total_bytes
        << ",\"lmkd_pressure_reserve_bytes\":" << lmkd_pressure_reserve_bytes
        << '}';
    return oss.str();
}

ResolvedDesktopVramGuard resolve_device_desktop_vram_guard(DesktopVramGuardMode mode,
                                                           const DeviceDisplayProbe & dev_probe,
                                                           std::uint64_t custom_headroom_bytes) {
    DesktopEnvironmentProbe env_equiv{};
    env_equiv.desktop_active = dev_probe.requires_default_protection();
    env_equiv.drm_display_enabled = dev_probe.has_display_output_evidence;
    env_equiv.compositor_socket_present = dev_probe.has_render_activity_evidence;
    if (dev_probe.probe_reason.find("macos_") == 0 &&
        dev_probe.probe_reason.find("_uma") != std::string::npos) {
        env_equiv.reason = "macos_windowserver_uma";
    } else {
        env_equiv.reason = dev_probe.probe_reason;
    }
    return resolve_desktop_vram_guard(mode, env_equiv, custom_headroom_bytes);
}

DeviceDisplayProbe probe_linux_device_display_in_root(const std::string & pci_bus_id,
                                                      const LinuxDrmProbeOptions & opts,
                                                      std::int32_t logical_device_idx,
                                                      std::uint32_t mem_pool_id) noexcept {
    DeviceDisplayProbe out{};
    out.logical_device_idx = logical_device_idx;
    out.mem_pool_id = mem_pool_id;
    out.probe_timestamp_ns = now_steady_ns();
    out.display_state = DisplayProbeState::Unknown;

    try {
        const std::string norm_pci = normalize_pci_bus_id(pci_bus_id);
        if (!norm_pci.empty()) {
            out.stable_device_id = "pci:" + norm_pci;
        }

#ifndef _WIN32
        // WSL2 /dev/dxg always shares host desktop compositor conservatively -> Unknown (protected).
        if (!opts.wsl2_dxg_path.empty() && ::access(opts.wsl2_dxg_path.c_str(), F_OK) == 0) {
            out.is_wsl2_dxg = true;
            out.display_state = DisplayProbeState::Unknown;
            out.probe_reason = "wsl2_dxg_desktop_shared";
            return out;
        }

        if (norm_pci.empty()) {
            out.display_state = DisplayProbeState::Unknown;
            out.probe_reason = "drm_pci_id_missing";
            return out;
        }

        errno = 0;
        DIR * dir = ::opendir(opts.drm_root.c_str());
        if (!dir) {
            const int err = errno;
            out.display_state = DisplayProbeState::Unknown;
            out.probe_reason = (err == EACCES || err == EPERM)
                ? "drm_permission_denied"
                : "drm_interface_missing";
            return out;
        }

        std::string matched_card;
        std::string matched_card_num;
        bool uevent_perm_denied = false;
        bool has_render_node_for_pci = false;

        std::vector<std::string> dir_entries;
        while (struct dirent * ent = ::readdir(dir)) {
            dir_entries.emplace_back(ent->d_name);
        }
        ::closedir(dir);
        std::sort(dir_entries.begin(), dir_entries.end());

        for (const auto & name : dir_entries) {
            if (name.compare(0, 4, "card") == 0 && name.find('-') == std::string::npos &&
                name.size() > 4 && name[4] >= '0' && name[4] <= '9') {
                const std::string dev_dir = opts.drm_root + "/" + name + "/device";
                errno = 0;
                std::ifstream uf(dev_dir + "/uevent");
                if (!uf.is_open()) {
                    if (errno == EACCES || errno == EPERM) {
                        uevent_perm_denied = true;
                    }
                    continue;
                }
                std::string card_pci;
                if (sysfs_card_matches_pci(dev_dir, norm_pci, &card_pci)) {
                    matched_card = name;
                    matched_card_num = name.substr(4);
                    // Optional AMDGPU VRAM telemetry (never assumed present on all DRM drivers).
                    std::uint64_t v_tot = 0, v_used = 0;
                    if (read_sysfs_u64(dev_dir + "/mem_info_vram_total", v_tot) &&
                        read_sysfs_u64(dev_dir + "/mem_info_vram_used", v_used) &&
                        v_tot > 0ULL) {
                        out.drm_vram_telemetry_available = true;
                        out.drm_vram_total_bytes = v_tot;
                        out.drm_vram_used_bytes = v_used;
                    }
                    break;
                }
            }
        }

        bool render_node_enum_incomplete = false;
        for (const auto & name : dir_entries) {
            if (name.compare(0, 7, "renderD") == 0) {
                const std::string rdev_dir = opts.drm_root + "/" + name + "/device";
                std::ifstream ruf(rdev_dir + "/uevent");
                if (!ruf.is_open()) {
                    render_node_enum_incomplete = true;
                    continue;
                }
                if (sysfs_card_matches_pci(rdev_dir, norm_pci)) {
                    has_render_node_for_pci = true;
                    break;
                }
            }
        }

        if (matched_card.empty()) {
            out.display_state = DisplayProbeState::Unknown;
            out.probe_reason = uevent_perm_denied ? "drm_permission_denied" : "drm_pci_slot_unmatched";
            return out;
        }

        // Inspect all connectors belonging strictly to matched_card ("cardN-*").
        const std::string conn_prefix = matched_card + "-";
        std::size_t connector_count = 0;
        bool any_conn_enabled = false;
        bool any_conn_perm_denied = false;
        bool any_conn_evidence_invalid = false;
        for (const auto & name : dir_entries) {
            if (name.compare(0, conn_prefix.size(), conn_prefix) != 0) {
                continue;
            }
            ++connector_count;
            const std::string en_path = opts.drm_root + "/" + name + "/enabled";
            errno = 0;
            std::ifstream ef(en_path);
            if (!ef.is_open()) {
                if (errno == EACCES || errno == EPERM) {
                    any_conn_perm_denied = true;
                } else {
                    any_conn_evidence_invalid = true;
                }
                continue;
            }
            std::string val;
            if (!(ef >> val) || ef.bad()) {
                any_conn_evidence_invalid = true;
                continue;
            }
            if (val == "enabled") {
                any_conn_enabled = true;
                break;
            }
            if (val != "disabled") {
                any_conn_evidence_invalid = true;
            } else {
                std::string trailing;
                if (ef >> trailing) {
                    any_conn_evidence_invalid = true;
                }
            }
        }

        if (any_conn_enabled) {
            out.display_state = DisplayProbeState::Active;
            out.has_display_output_evidence = true;
            out.probe_reason = "drm_connector_enabled";
            return out;
        }

        if (any_conn_perm_denied) {
            out.display_state = DisplayProbeState::Unknown;
            out.probe_reason = "drm_connector_permission_denied";
            return out;
        }

        if (any_conn_evidence_invalid) {
            out.display_state = DisplayProbeState::Unknown;
            out.probe_reason = "drm_connector_evidence_invalid";
            return out;
        }

        // No enabled display connectors on this card. Determine render activity proof!
        LinuxRenderActivityProof render_proof = LinuxRenderActivityProof::Unproven;
        if (opts.render_activity_override.has_value()) {
            render_proof = *opts.render_activity_override;
        } else {
            // Try reading DRM debugfs clients table for this card number (if readable).
            const std::string clients_path = opts.dri_debug_root + "/" + matched_card_num + "/clients";
            std::ifstream cf(clients_path);
            if (cf.is_open()) {
                const long self_pid = static_cast<long>(::getpid());
                bool saw_header = false;
                bool saw_other_client = false;
                bool saw_unparseable_row = false;
                std::string line;
                while (std::getline(cf, line)) {
                    if (line.empty()) continue;
                    std::istringstream iss(line);
                    std::vector<std::string> toks;
                    for (std::string tok; iss >> tok;) {
                        toks.push_back(std::move(tok));
                    }
                    if (toks.empty()) continue;
                    if (!saw_header && toks.front() == "command" &&
                        std::find(toks.begin(), toks.end(), "tgid") != toks.end()) {
                        saw_header = true;
                        continue;
                    }
                    // Linux drm_clients_info format: "<command (may contain spaces)> <tgid> <dev> <master> <a> <uid> <magic>"
                    // Parse trailing columns from the right so process names like "Web Content" are never skipped.
                    std::optional<std::uint64_t> parsed_pid;
                    if (toks.size() >= 7u) {
                        const std::string & master_tok = toks[toks.size() - 4u];
                        const std::string & auth_tok   = toks[toks.size() - 3u];
                        if ((master_tok == "y" || master_tok == "n") &&
                            (auth_tok == "y" || auth_tok == "n")) {
                            parsed_pid = parse_u64_strict_sv(toks[toks.size() - 6u]);
                        }
                    }
                    if (!parsed_pid.has_value() && saw_header && toks.size() == 2u) {
                        parsed_pid = parse_u64_strict_sv(toks[1u]);
                    }
                    if (!parsed_pid.has_value() || *parsed_pid == 0ULL ||
                        *parsed_pid > static_cast<std::uint64_t>(std::numeric_limits<long>::max())) {
                        // Fail safe: an unparseable non-header row or out-of-range/zero PID must never be treated as ConfirmedIdle.
                        saw_unparseable_row = true;
                        continue;
                    }
                    if (static_cast<long>(*parsed_pid) != self_pid) {
                        saw_other_client = true;
                        break;
                    }
                }
                const bool stream_io_err = cf.bad();
                if (saw_other_client) {
                    render_proof = LinuxRenderActivityProof::ActiveRender;
                } else if (saw_header && !saw_unparseable_row && !stream_io_err) {
                    render_proof = LinuxRenderActivityProof::ConfirmedIdle;
                } else {
                    render_proof = LinuxRenderActivityProof::Unproven;
                }
            } else if (connector_count == 0u && !has_render_node_for_pci && !render_node_enum_incomplete) {
                // Pure compute accelerator with neither DRM display connectors nor DRM render node.
                render_proof = LinuxRenderActivityProof::ConfirmedIdle;
            }
        }

        if (render_proof == LinuxRenderActivityProof::ActiveRender) {
            out.display_state = DisplayProbeState::Active;
            out.has_render_activity_evidence = true;
            out.probe_reason = "drm_render_activity_detected";
            return out;
        }
        if (render_proof == LinuxRenderActivityProof::ConfirmedIdle) {
            out.display_state = DisplayProbeState::ConfirmedHeadless;
            out.probe_reason = (connector_count == 0u)
                ? "drm_confirmed_no_output_compute_only"
                : "drm_confirmed_no_output_no_render";
            return out;
        }

        // Missing render proof: SSH / systemd / Docker / empty env CANNOT prove headless!
        const bool env_gui = opts.env_gui_present.has_value()
            ? *opts.env_gui_present
            : (env_nonempty("WAYLAND_DISPLAY") || env_nonempty("DISPLAY"));
        out.display_state = DisplayProbeState::Unknown;
        out.probe_reason = env_gui
            ? "drm_no_output_render_unproven"
            : "ssh_or_container_unproven_unknown";
        return out;
#else
        out.display_state = DisplayProbeState::Unknown;
        out.probe_reason = "drm_interface_missing";
        return out;
#endif
    } catch (...) {
        out.display_state = DisplayProbeState::Unknown;
        out.probe_reason = "probe_exception_unknown";
        return out;
    }
}

DeviceDisplayProbe evaluate_macos_device_display(const MacosMetalProbeInput & in,
                                                 std::int32_t logical_device_idx,
                                                 std::uint32_t mem_pool_id) noexcept {
    DeviceDisplayProbe out{};
    out.logical_device_idx = logical_device_idx;
    out.mem_pool_id = mem_pool_id;
    out.probe_timestamp_ns = now_steady_ns();
    out.display_state = DisplayProbeState::Unknown;
    try {
        if (in.registry_id != 0ULL) {
            std::ostringstream idss;
            idss << "metal:0x" << std::hex << in.registry_id;
            out.stable_device_id = idss.str();
        } else {
            out.stable_device_id = "metal:default";
        }

        // Single-subtraction invariant: fixed Metal backend already returns
        // sat_sub(recommendedMaxWorkingSetSize, currentAllocatedSize). Never subtract twice.
        std::optional<std::uint64_t> metal_avail;
        if (in.engine_already_subtracted_allocated) {
            if (in.engine_reported_free_bytes > 0ULL || in.recommended_max_working_set_bytes > 0ULL) {
                metal_avail = in.engine_reported_free_bytes;
            }
        } else if (in.recommended_max_working_set_bytes > 0ULL) {
            metal_avail = sat_sub_dev(in.recommended_max_working_set_bytes, in.current_allocated_bytes);
        }

        if (metal_avail.has_value()) {
            std::uint64_t cap = *metal_avail;
            if (in.host_avail_known || in.host_avail_bytes > 0ULL) {
                cap = std::min<std::uint64_t>(cap, in.host_avail_bytes);
            }
            out.os_api_avail_cap_bytes = cap;
        }

        // MTLDevice.isHeadless ONLY describes display attachment; never waives UMA OS floor.
        if (!in.display_attachment_known) {
            if (in.has_gui_session.has_value() && *in.has_gui_session) {
                out.display_state = DisplayProbeState::Active;
                out.has_render_activity_evidence = true;
                out.probe_reason = "macos_metal_gui_session_active_uma";
            } else {
                out.display_state = DisplayProbeState::Unknown;
                out.probe_reason = "macos_metal_display_unproven_uma";
            }
        } else if (!in.is_headless) {
            out.display_state = DisplayProbeState::Active;
            out.has_display_output_evidence = true;
            out.probe_reason = "macos_metal_display_active_uma";
        } else if (in.has_gui_session.has_value() && *in.has_gui_session) {
            out.display_state = DisplayProbeState::Active;
            out.has_render_activity_evidence = true;
            out.probe_reason = "macos_metal_headless_gui_session_active_uma";
        } else if (in.has_gui_session.has_value() && !(*in.has_gui_session)) {
            out.display_state = DisplayProbeState::ConfirmedHeadless;
            out.probe_reason = "macos_metal_headless_no_gui_session_uma";
        } else {
            out.display_state = DisplayProbeState::Unknown;
            out.probe_reason = "macos_metal_headless_gui_session_unproven_uma";
        }
    } catch (...) {
        out.display_state = DisplayProbeState::Unknown;
        out.probe_reason = "probe_exception_unknown";
    }
    return out;
}

DeviceDisplayProbe evaluate_windows_device_display(const WindowsDxgiProbeInput & in,
                                                   std::int32_t logical_device_idx,
                                                   std::uint32_t mem_pool_id) noexcept {
    DeviceDisplayProbe out{};
    out.logical_device_idx = logical_device_idx;
    out.mem_pool_id = mem_pool_id;
    out.probe_timestamp_ns = now_steady_ns();
    out.display_state = DisplayProbeState::Unknown;
    try {
        if (in.luid_high != 0u || in.luid_low != 0u) {
            std::ostringstream idss;
            idss << "luid:" << std::hex << std::setfill('0')
                 << std::setw(8) << in.luid_high << ":"
                 << std::setw(8) << in.luid_low
                 << ":n" << std::dec << in.node_index
                 << (in.non_local_segment ? ":nonlocal" : ":local");
            out.stable_device_id = idss.str();
        }

        // DXGI 1.4 IDXGIAdapter3::QueryVideoMemoryInfo application-level incremental cap:
        // sat_sub(Budget, CurrentUsage) per adapter/node/segment.
        if (in.dxgi_query_ok) {
            out.os_api_avail_cap_bytes = sat_sub_dev(in.dxgi_budget_bytes, in.dxgi_current_usage_bytes);
        }

        if (in.is_tcc_mode) {
            out.is_tcc_mode = true;
            out.display_state = DisplayProbeState::ConfirmedHeadless;
            out.probe_reason = "windows_tcc_confirmed_headless";
            return out;
        }
        if (in.session0_enum_outputs_unavailable) {
            // Session 0 isolation trap: EnumOutputs unavailable MUST map to Unknown, never ConfirmedHeadless!
            out.is_session0_unavailable = true;
            out.display_state = DisplayProbeState::Unknown;
            out.probe_reason = "windows_session0_enum_outputs_unavailable";
            return out;
        }
        if (in.any_output_attached_to_desktop) {
            out.display_state = DisplayProbeState::Active;
            out.has_display_output_evidence = true;
            out.probe_reason = "windows_dxgi_attached_to_desktop";
            return out;
        }
        if (in.has_render_activity_evidence) {
            out.display_state = DisplayProbeState::Active;
            out.has_render_activity_evidence = true;
            out.probe_reason = "windows_wddm_render_active";
            return out;
        }
        if (in.enum_outputs_succeeded && in.confirmed_no_render) {
            out.display_state = DisplayProbeState::ConfirmedHeadless;
            out.probe_reason = "windows_wddm_confirmed_no_output_no_render";
            return out;
        }
        out.display_state = DisplayProbeState::Unknown;
        out.probe_reason = "windows_wddm_unproven_unknown";
    } catch (...) {
        out.display_state = DisplayProbeState::Unknown;
        out.probe_reason = "probe_exception_unknown";
    }
    return out;
}

DeviceDisplayProbe evaluate_android_device_display(const AndroidMobileProbeInput & in,
                                                   std::int32_t logical_device_idx,
                                                   std::uint32_t mem_pool_id) noexcept {
    DeviceDisplayProbe out{};
    out.logical_device_idx = logical_device_idx;
    out.mem_pool_id = mem_pool_id;
    out.probe_timestamp_ns = now_steady_ns();
    out.display_state = DisplayProbeState::Unknown;
    try {
        out.stable_device_id = in.device_tag.empty()
            ? std::string("android:mobile_gpu")
            : ("android:" + to_lower_ascii(in.device_tag));
        out.lmkd_pressure_reserve_bytes = in.lmkd_pressure_reserve_bytes;
        // Mobile UMA always runs SurfaceFlinger + SystemUI + lmkd; adb shell visibility limits
        // NEVER prove headless.
        if (in.surfaceflinger_known_active) {
            out.display_state = DisplayProbeState::Active;
            out.has_display_output_evidence = true;
            out.has_render_activity_evidence = true;
            out.probe_reason = "android_surfaceflinger_systemui_lmkd";
        } else {
            out.display_state = DisplayProbeState::Unknown;
            out.probe_reason = in.adb_shell_restricted
                ? "android_adb_shell_visibility_restricted_unknown"
                : "android_mobile_conservative_unknown";
        }
    } catch (...) {
        out.display_state = DisplayProbeState::Unknown;
        out.probe_reason = "probe_exception_unknown";
    }
    return out;
}

std::uint64_t compute_android_lmkd_pressure_reserve(std::uint64_t mem_total_bytes,
                                                    std::uint64_t mem_avail_bytes,
                                                    double psi_some_avg10,
                                                    double psi_full_avg10) noexcept {
    constexpr std::uint64_t kMiB = 1ULL << 20;
    std::uint64_t reserve = 0ULL;
    if (mem_total_bytes > 0ULL) {
        const double avail_ratio = static_cast<double>(mem_avail_bytes) / static_cast<double>(mem_total_bytes);
        if (avail_ratio < 0.12) {
            reserve = std::max<std::uint64_t>(reserve, 1024ULL * kMiB);
        } else if (avail_ratio < 0.20) {
            reserve = std::max<std::uint64_t>(reserve, 512ULL * kMiB);
        } else if (avail_ratio < 0.25) {
            reserve = std::max<std::uint64_t>(reserve, 256ULL * kMiB);
        }
    }
    if (std::isfinite(psi_full_avg10) && psi_full_avg10 >= 10.0) {
        reserve = std::max<std::uint64_t>(reserve, 1536ULL * kMiB);
    } else if (std::isfinite(psi_full_avg10) && psi_full_avg10 >= 5.0) {
        reserve = std::max<std::uint64_t>(reserve, 1024ULL * kMiB);
    } else if (std::isfinite(psi_some_avg10) && psi_some_avg10 >= 25.0) {
        reserve = std::max<std::uint64_t>(reserve, 768ULL * kMiB);
    } else if (std::isfinite(psi_some_avg10) && psi_some_avg10 >= 10.0) {
        reserve = std::max<std::uint64_t>(reserve, 512ULL * kMiB);
    }
    return reserve;
}

std::uint64_t probe_live_android_lmkd_pressure_reserve_bytes() noexcept {
#ifdef __ANDROID__
    try {
        std::uint64_t mem_tot_b = 0ULL;
        std::uint64_t mem_avail_b = 0ULL;
        {
            std::ifstream mf("/proc/meminfo");
            for (std::string line; std::getline(mf, line);) {
                std::istringstream iss(line);
                std::string k;
                unsigned long long kb = 0ULL;
                if (iss >> k >> kb) {
                    if (k == "MemTotal:") mem_tot_b = static_cast<std::uint64_t>(kb) * 1024ULL;
                    else if (k == "MemAvailable:") mem_avail_b = static_cast<std::uint64_t>(kb) * 1024ULL;
                }
            }
        }
        double psi_some10 = 0.0;
        double psi_full10 = 0.0;
        {
            std::ifstream pf("/proc/pressure/memory");
            for (std::string line; std::getline(pf, line);) {
                const bool is_some = (line.compare(0, 5, "some ") == 0);
                const bool is_full = (line.compare(0, 5, "full ") == 0);
                if (!is_some && !is_full) continue;
                const std::size_t pos = line.find("avg10=");
                if (pos != std::string::npos) {
                    const double v = std::strtod(line.c_str() + pos + 6u, nullptr);
                    if (std::isfinite(v) && v >= 0.0) {
                        if (is_some) psi_some10 = v;
                        else psi_full10 = v;
                    }
                }
            }
        }
        return compute_android_lmkd_pressure_reserve(mem_tot_b, mem_avail_b, psi_some10, psi_full10);
    } catch (...) {
        return 0ULL;
    }
#else
    return 0ULL;
#endif
}

CgroupV2MemoryReading probe_cgroup_v2_memory_in_root(const std::string & mount_root,
                                                     const std::string & rel_group_path) noexcept {
    CgroupV2MemoryReading out{};
    try {
        if (mount_root.empty()) {
            return out;
        }
        const std::filesystem::path mount(mount_root);
        std::filesystem::path group = mount;
        if (!rel_group_path.empty() && rel_group_path != "/" && rel_group_path != ".") {
            std::string trimmed = rel_group_path;
            while (!trimmed.empty() && trimmed.front() == '/') {
                trimmed.erase(trimmed.begin());
            }
            if (!trimmed.empty()) {
                group = mount / trimmed;
            }
        }
        auto read_first_tok = [](const std::filesystem::path & p) -> std::string {
            std::ifstream ifs(p);
            std::string tok;
            ifs >> tok;
            return tok;
        };
        auto read_cgroup_clean_file = [](const std::filesystem::path & p,
                                         std::optional<std::uint64_t> & out_inactive) -> std::uint64_t {
            std::ifstream ifs(p);
            std::uint64_t inactive_file = 0ULL;
            std::uint64_t active_file = 0ULL;
            std::uint64_t file_dirty = 0ULL;
            std::uint64_t file_writeback = 0ULL;
            bool saw_inactive = false;
            for (std::string line; std::getline(ifs, line);) {
                std::istringstream row(line);
                std::string k, v;
                if (!(row >> k >> v)) {
                    continue;
                }
                if (const auto val = parse_u64_strict_sv(v)) {
                    if (k == "inactive_file") {
                        inactive_file = *val;
                        saw_inactive = true;
                    } else if (k == "active_file") {
                        active_file = *val;
                    } else if (k == "file_dirty") {
                        file_dirty = *val;
                    } else if (k == "file_writeback") {
                        file_writeback = *val;
                    }
                }
            }
            if (saw_inactive) {
                out_inactive = inactive_file;
            }
            const std::uint64_t file_lru =
                (inactive_file > std::numeric_limits<std::uint64_t>::max() - active_file)
                    ? std::numeric_limits<std::uint64_t>::max()
                    : (inactive_file + active_file);
            const std::uint64_t file_unreclaimable =
                (file_dirty > std::numeric_limits<std::uint64_t>::max() - file_writeback)
                    ? std::numeric_limits<std::uint64_t>::max()
                    : (file_dirty + file_writeback);
            return sat_sub_dev(file_lru, file_unreclaimable);
        };
        auto bound_opt = [](std::optional<std::uint64_t> & dst, std::uint64_t val) {
            dst = dst.has_value() ? std::min(*dst, val) : val;
        };

        bool recorded_self_current = false;
        for (;; group = group.parent_path()) {
            const std::string max_tok = read_first_tok(group / "memory.max");
            const std::string cur_tok = read_first_tok(group / "memory.current");
            const auto cur_val = parse_u64_strict_sv(cur_tok);
            std::optional<std::uint64_t> inact_val;
            const std::uint64_t clean_file = read_cgroup_clean_file(group / "memory.stat", inact_val);
            if (!recorded_self_current && cur_val.has_value()) {
                out.current_bytes = *cur_val;
                if (inact_val.has_value()) {
                    out.inactive_file_bytes = *inact_val;
                }
                recorded_self_current = true;
            }
            if (max_tok == "max") {
                out.observed = true;
            } else if (const auto lim = parse_u64_strict_sv(max_tok)) {
                out.observed = true;
                bound_opt(out.limit_bytes, *lim);
                if (cur_val.has_value()) {
                    const std::uint64_t eff_used = sat_sub_dev(*cur_val, clean_file);
                    const std::uint64_t lv_avail = sat_sub_dev(*lim, eff_used);
                    bound_opt(out.incremental_avail_bytes, lv_avail);
                    out.limited_levels.push_back(CgroupV2LevelBound{*lim, eff_used, lv_avail});
                } else {
                    // Fail conservative: finite memory.max with missing/unreadable memory.current
                    // must NEVER be silently skipped in favor of a looser ancestor cgroup!
                    out.missing_current_at_limited_level = true;
                    bound_opt(out.incremental_avail_bytes, 0ULL);
                    out.limited_levels.push_back(CgroupV2LevelBound{*lim, *lim, 0ULL});
                }
            }
            if (group == mount || group == group.root_path() || group.empty()) {
                break;
            }
        }
    } catch (...) {
        return out;
    }
    return out;
}

CgroupV2MemoryReading probe_live_cgroup_v2_memory() noexcept {
    CgroupV2MemoryReading out{};
#if defined(__linux__) && !defined(__ANDROID__)
    try {
        std::ifstream membership("/proc/self/cgroup");
        std::filesystem::path group;
        for (std::string line; std::getline(membership, line);) {
            if (line.compare(0, 3, "0::") == 0) {
                group = line.substr(3);
                break;
            }
        }
        if (group.empty()) {
            return out;
        }
        std::ifstream mounts("/proc/self/mountinfo");
        for (std::string line; std::getline(mounts, line);) {
            const auto delimiter = line.find(" - cgroup2 ");
            if (delimiter == std::string::npos) {
                continue;
            }
            std::istringstream row(line.substr(0, delimiter));
            std::string id, parent, device, root, mount_path;
            if (!(row >> id >> parent >> device >> root >> mount_path)) {
                continue;
            }
            std::string rel_arg;
            const auto relative = group.lexically_relative(root);
            if (!relative.empty() && *relative.begin() != "..") {
                rel_arg = (relative == ".") ? "" : relative.string();
            } else {
                // Inside a cgroup-namespaced container, /proc/self/cgroup is relative to the
                // namespace root (e.g. "0::/") while mountinfo may expose a host-side root path.
                // Probe directly under mount_path when memory.{max,current} exist there.
                std::error_code ec;
                const std::filesystem::path mp(mount_path);
                if (std::filesystem::exists(mp / "memory.max", ec) ||
                    std::filesystem::exists(mp / "memory.current", ec)) {
                    rel_arg = (group == "/") ? "" : group.string();
                } else {
                    continue;
                }
            }
            const auto r = probe_cgroup_v2_memory_in_root(mount_path, rel_arg);
            if (r.observed) {
                out.observed = true;
                if (r.current_bytes.has_value() && !out.current_bytes.has_value()) {
                    out.current_bytes = r.current_bytes;
                }
                if (r.inactive_file_bytes.has_value() && !out.inactive_file_bytes.has_value()) {
                    out.inactive_file_bytes = r.inactive_file_bytes;
                }
                if (r.limit_bytes.has_value()) {
                    out.limit_bytes = out.limit_bytes.has_value()
                        ? std::min(*out.limit_bytes, *r.limit_bytes)
                        : *r.limit_bytes;
                }
                if (r.missing_current_at_limited_level) {
                    out.missing_current_at_limited_level = true;
                }
                if (r.incremental_avail_bytes.has_value()) {
                    out.incremental_avail_bytes = out.incremental_avail_bytes.has_value()
                        ? std::min(*out.incremental_avail_bytes, *r.incremental_avail_bytes)
                        : *r.incremental_avail_bytes;
                }
            }
        }
    } catch (...) {
        return out;
    }
#endif
    return out;
}

DeviceDisplayProbe probe_device_display_for_device_info(const DeviceInfo & info,
                                                        std::int32_t logical_device_idx,
                                                        std::uint32_t mem_pool_id) noexcept {
    try {
        if (info.topology == DeviceTopologyClass::cpu_only ||
            to_lower_ascii(info.backend_name) == "cpu") {
            DeviceDisplayProbe p{};
            p.logical_device_idx = logical_device_idx;
            p.mem_pool_id = mem_pool_id;
            p.stable_device_id = "cpu:host";
            p.display_state = DisplayProbeState::ConfirmedHeadless;
            p.probe_timestamp_ns = now_steady_ns();
            p.probe_reason = "cpu_only_device";
            return p;
        }
#ifdef __ANDROID__
        AndroidMobileProbeInput ain{};
        ain.device_tag = !info.device_name.empty() ? info.device_name : info.backend_name;
        ain.adb_shell_restricted = true;
        ain.surfaceflinger_known_active = false;
        // Probe /proc visibility for SurfaceFlinger (restricted adb shell cannot observe -> Unknown, still protected).
        if (DIR * pdir = ::opendir("/proc")) {
            bool saw_other_proc = false;
            while (struct dirent * ent = ::readdir(pdir)) {
                if (ent->d_name[0] < '0' || ent->d_name[0] > '9') continue;
                std::ifstream cf(std::string("/proc/") + ent->d_name + "/comm");
                std::string comm;
                if (std::getline(cf, comm)) {
                    saw_other_proc = true;
                    if (comm.find("surfaceflinger") != std::string::npos ||
                        comm.find("SurfaceFlinger") != std::string::npos) {
                        ain.surfaceflinger_known_active = true;
                        ain.adb_shell_restricted = false;
                        break;
                    }
                }
            }
            ::closedir(pdir);
            if (!saw_other_proc) {
                ain.adb_shell_restricted = true;
            }
        }
        // Sample /proc/meminfo + /proc/pressure/memory (PSI) for live lmkd pressure reserve.
        ain.lmkd_pressure_reserve_bytes = probe_live_android_lmkd_pressure_reserve_bytes();
        return evaluate_android_device_display(ain, logical_device_idx, mem_pool_id);
#elif defined(__APPLE__)
        MacosMetalProbeInput min{};
        min.display_attachment_known = false; // Conservative Unknown unless live OS probe succeeds
        min.is_headless = false;
        min.engine_already_subtracted_allocated = true;
        min.engine_reported_free_bytes = info.free_vram_bytes;
        min.recommended_max_working_set_bytes = info.total_vram_bytes;
        const auto host_eff = inspect_host_memory().effective();
        min.host_avail_known = host_eff.has_value();
        min.host_avail_bytes = host_eff.value_or(0ULL);
        // Pure C++17 runtime framework lookup (no Objective-C++ or hard framework link dependency).
        {
            if (void * cg = ::dlopen("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics",
                                     RTLD_LAZY | RTLD_LOCAL)) {
                using CGGetActiveDisplayListFn = int (*)(std::uint32_t, std::uint32_t *, std::uint32_t *);
                using CGSessionCopyCurrentDictionaryFn = const void * (*)();
                CGGetActiveDisplayListFn get_displays = nullptr;
                CGSessionCopyCurrentDictionaryFn copy_session = nullptr;
                if (void * sym = ::dlsym(cg, "CGGetActiveDisplayList")) {
                    std::memcpy(&get_displays, &sym, sizeof(get_displays));
                }
                if (void * sym = ::dlsym(cg, "CGSessionCopyCurrentDictionary")) {
                    std::memcpy(&copy_session, &sym, sizeof(copy_session));
                }
                if (get_displays) {
                    std::uint32_t disp_count = 0u;
                    if (get_displays(0u, nullptr, &disp_count) == 0) {
                        min.display_attachment_known = true;
                        min.is_headless = (disp_count == 0u);
                    }
                }
                if (copy_session) {
                    if (void * cf = ::dlopen("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation",
                                             RTLD_LAZY | RTLD_LOCAL)) {
                        using CFReleaseFn = void (*)(const void *);
                        using CFStringCreateWithCStringFn = const void * (*)(const void *, const char *, std::uint32_t);
                        using CFDictionaryGetValueFn = const void * (*)(const void *, const void *);
                        using CFGetTypeIDFn = unsigned long (*)(const void *);
                        using CFBooleanGetTypeIDFn = unsigned long (*)();
                        using CFBooleanGetValueFn = unsigned char (*)(const void *);
                        CFReleaseFn cf_release = nullptr;
                        CFStringCreateWithCStringFn cf_str = nullptr;
                        CFDictionaryGetValueFn cf_dict_get = nullptr;
                        CFGetTypeIDFn cf_get_type = nullptr;
                        CFBooleanGetTypeIDFn cf_bool_type = nullptr;
                        CFBooleanGetValueFn cf_bool_get = nullptr;
                        if (void * s = ::dlsym(cf, "CFRelease")) std::memcpy(&cf_release, &s, sizeof(cf_release));
                        if (void * s = ::dlsym(cf, "CFStringCreateWithCString")) std::memcpy(&cf_str, &s, sizeof(cf_str));
                        if (void * s = ::dlsym(cf, "CFDictionaryGetValue")) std::memcpy(&cf_dict_get, &s, sizeof(cf_dict_get));
                        if (void * s = ::dlsym(cf, "CFGetTypeID")) std::memcpy(&cf_get_type, &s, sizeof(cf_get_type));
                        if (void * s = ::dlsym(cf, "CFBooleanGetTypeID")) std::memcpy(&cf_bool_type, &s, sizeof(cf_bool_type));
                        if (void * s = ::dlsym(cf, "CFBooleanGetValue")) std::memcpy(&cf_bool_get, &s, sizeof(cf_bool_get));
                        if (cf_release) {
                            const void * dict = copy_session();
                            if (dict != nullptr) {
                                if (cf_str && cf_dict_get) {
                                    constexpr std::uint32_t kCFStringEncodingUTF8 = 0x08000100u;
                                    const void * k_console = cf_str(nullptr, "kCGSSessionOnConsoleKey", kCFStringEncodingUTF8);
                                    const void * k_uid = cf_str(nullptr, "kCGSSessionUserIDKey", kCFStringEncodingUTF8);
                                    if (k_console) {
                                        const void * val = cf_dict_get(dict, k_console);
                                        if (val && cf_get_type && cf_bool_type && cf_bool_get &&
                                            cf_get_type(val) == cf_bool_type() &&
                                            cf_bool_get(val) != 0u) {
                                            min.has_gui_session = true;
                                        }
                                        cf_release(k_console);
                                    }
                                    if (!min.has_gui_session.has_value() && k_uid) {
                                        if (cf_dict_get(dict, k_uid) != nullptr) {
                                            min.has_gui_session = true;
                                        }
                                        cf_release(k_uid);
                                    } else if (k_uid) {
                                        cf_release(k_uid);
                                    }
                                }
                                cf_release(dict);
                            }
                            // Note: dict == nullptr (e.g. SSH or launchd daemon) or off-console session
                            // does NOT prove absence of a desktop WindowServer on the host; leave
                            // min.has_gui_session = std::nullopt so Unknown remains protected.
                        }
                        ::dlclose(cf);
                    }
                }
                ::dlclose(cg);
            }
            if (void * iok = ::dlopen("/System/Library/Frameworks/IOKit.framework/IOKit",
                                      RTLD_LAZY | RTLD_LOCAL)) {
                using IOServiceMatchingFn = void * (*)(const char *);
                using IOServiceGetMatchingServiceFn = std::uint32_t (*)(std::uint32_t, void *);
                using IORegistryEntryGetRegistryEntryIDFn = int (*)(std::uint32_t, std::uint64_t *);
                using IOObjectReleaseFn = int (*)(std::uint32_t);
                IOServiceMatchingFn io_match = nullptr;
                IOServiceGetMatchingServiceFn io_get_svc = nullptr;
                IORegistryEntryGetRegistryEntryIDFn io_get_id = nullptr;
                IOObjectReleaseFn io_release = nullptr;
                if (void * s = ::dlsym(iok, "IOServiceMatching")) std::memcpy(&io_match, &s, sizeof(io_match));
                if (void * s = ::dlsym(iok, "IOServiceGetMatchingService")) std::memcpy(&io_get_svc, &s, sizeof(io_get_svc));
                if (void * s = ::dlsym(iok, "IORegistryEntryGetRegistryEntryID")) std::memcpy(&io_get_id, &s, sizeof(io_get_id));
                if (void * s = ::dlsym(iok, "IOObjectRelease")) std::memcpy(&io_release, &s, sizeof(io_release));
                if (io_match && io_get_svc && io_get_id && io_release) {
                    const char * kClasses[] = {"AGXAccelerator", "IOAccelerator"};
                    for (const char * cls : kClasses) {
                        void * match_dict = io_match(cls);
                        if (!match_dict) continue;
                        const std::uint32_t svc = io_get_svc(0u, match_dict);
                        if (svc != 0u) {
                            std::uint64_t reg_id = 0ULL;
                            if (io_get_id(svc, &reg_id) == 0 && reg_id != 0ULL) {
                                min.registry_id = reg_id;
                            }
                            io_release(svc);
                            if (min.registry_id != 0ULL) break;
                        }
                    }
                }
                ::dlclose(iok);
            }
        }
        auto res = evaluate_macos_device_display(min, logical_device_idx, mem_pool_id);
        if (!info.pci_bus_id.empty()) {
            res.stable_device_id = canonicalize_stable_device_id(info.pci_bus_id);
        }
        return res;
#elif defined(_WIN32)
        WindowsDxgiProbeInput win{};
        win.adapter_index = (logical_device_idx >= 0) ? static_cast<std::uint32_t>(logical_device_idx) : 0u;
        win.is_tcc_mode = info.is_tcc_mode;
        // Detect Session 0 (Windows service session): EnumOutputs may be unavailable -> Unknown (never headless).
        DWORD sess_id = 0;
        if (::ProcessIdToSessionId(::GetCurrentProcessId(), &sess_id) && sess_id == 0) {
            win.session0_enum_outputs_unavailable = true;
        }
        if (!win.is_tcc_mode) {
            IDXGIFactory1 * factory = nullptr;
            if (SUCCEEDED(::CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void **>(&factory))) &&
                factory != nullptr) {
                std::uint32_t hw_ord = 0u;
                IDXGIAdapter1 * ordinal_adapter = nullptr;
                DXGI_ADAPTER_DESC1 ordinal_desc{};
                IDXGIAdapter1 * name_adapter = nullptr;
                DXGI_ADAPTER_DESC1 name_desc{};
                std::size_t name_matches = 0u;
                const std::string want_name = to_lower_ascii(info.device_name);
                for (UINT ai = 0u;; ++ai) {
                    IDXGIAdapter1 * cand = nullptr;
                    const HRESULT hr_enum = factory->EnumAdapters1(ai, &cand);
                    if (hr_enum == DXGI_ERROR_NOT_FOUND || cand == nullptr) {
                        break;
                    }
                    if (FAILED(hr_enum)) {
                        break;
                    }
                    DXGI_ADAPTER_DESC1 desc{};
                    bool kept = false;
                    if (SUCCEEDED(cand->GetDesc1(&desc)) && (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0u) {
                        if (!want_name.empty()) {
                            std::string desc_ascii;
                            for (wchar_t wc : desc.Description) {
                                if (wc == L'\0') break;
                                desc_ascii.push_back((wc >= 0x20 && wc <= 0x7e) ? static_cast<char>(wc) : ' ');
                            }
                            const std::string desc_low = to_lower_ascii(desc_ascii);
                            if (!desc_low.empty() &&
                                (desc_low.find(want_name) != std::string::npos ||
                                 want_name.find(desc_low) != std::string::npos)) {
                                ++name_matches;
                                if (name_matches == 1u) {
                                    name_adapter = cand;
                                    name_desc = desc;
                                    kept = true;
                                } else if (name_adapter != nullptr) {
                                    name_adapter->Release();
                                    name_adapter = nullptr;
                                }
                            }
                        }
                        if (hw_ord == win.adapter_index && ordinal_adapter == nullptr) {
                            if (kept) {
                                cand->AddRef();
                            }
                            ordinal_adapter = cand;
                            ordinal_desc = desc;
                            kept = true;
                        }
                        ++hw_ord;
                    }
                    if (!kept) {
                        cand->Release();
                    }
                }
                IDXGIAdapter1 * matched_adapter = nullptr;
                DXGI_ADAPTER_DESC1 matched_desc{};
                if (name_matches == 1u && name_adapter != nullptr) {
                    matched_adapter = name_adapter;
                    matched_desc = name_desc;
                    if (ordinal_adapter != nullptr) {
                        ordinal_adapter->Release();
                    }
                } else {
                    if (name_adapter != nullptr) {
                        name_adapter->Release();
                    }
                    matched_adapter = ordinal_adapter;
                    matched_desc = ordinal_desc;
                }
                if (matched_adapter != nullptr) {
                    win.luid_high = static_cast<std::uint32_t>(matched_desc.AdapterLuid.HighPart);
                    win.luid_low = static_cast<std::uint32_t>(matched_desc.AdapterLuid.LowPart);
                    if (!win.session0_enum_outputs_unavailable) {
                        bool enum_clean = false;
                        for (UINT oi = 0u;; ++oi) {
                            IDXGIOutput * output = nullptr;
                            const HRESULT hr_out = matched_adapter->EnumOutputs(oi, &output);
                            if (hr_out == DXGI_ERROR_NOT_FOUND) {
                                enum_clean = true;
                                break;
                            }
                            if (FAILED(hr_out) || output == nullptr) {
                                break;
                            }
                            DXGI_OUTPUT_DESC odesc{};
                            if (SUCCEEDED(output->GetDesc(&odesc)) && odesc.AttachedToDesktop != FALSE) {
                                win.any_output_attached_to_desktop = true;
                            }
                            output->Release();
                        }
                        win.enum_outputs_succeeded = enum_clean;
                    }
                    IDXGIAdapter3 * adapter3 = nullptr;
                    if (SUCCEEDED(matched_adapter->QueryInterface(
                            __uuidof(IDXGIAdapter3), reinterpret_cast<void **>(&adapter3))) &&
                        adapter3 != nullptr) {
                        DXGI_QUERY_VIDEO_MEMORY_INFO vmi{};
                        const DXGI_MEMORY_SEGMENT_GROUP seg = win.non_local_segment
                            ? DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL
                            : DXGI_MEMORY_SEGMENT_GROUP_LOCAL;
                        if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(win.node_index, seg, &vmi))) {
                            win.dxgi_query_ok = true;
                            win.dxgi_budget_bytes = vmi.Budget;
                            win.dxgi_current_usage_bytes = vmi.CurrentUsage;
                        }
                        adapter3->Release();
                    }
                    matched_adapter->Release();
                }
                factory->Release();
            }
        }
        auto res = evaluate_windows_device_display(win, logical_device_idx, mem_pool_id);
        if (!info.pci_bus_id.empty()) {
            res.stable_device_id = canonicalize_stable_device_id(info.pci_bus_id);
        }
        return res;
#else
        return probe_linux_device_display_in_root(
            info.pci_bus_id, LinuxDrmProbeOptions{}, logical_device_idx, mem_pool_id);
#endif
    } catch (...) {
        DeviceDisplayProbe p{};
        p.logical_device_idx = logical_device_idx;
        p.mem_pool_id = mem_pool_id;
        p.display_state = DisplayProbeState::Unknown;
        p.probe_timestamp_ns = now_steady_ns();
        p.probe_reason = "probe_exception_unknown";
        return p;
    }
}

SysfsVramInfo query_linux_drm_vram_info_in_root(const std::string & drm_root,
                                                const std::string & pci_bus_id,
                                                std::uint64_t expected_total_bytes) noexcept {
    SysfsVramInfo best;
#ifdef _WIN32
    (void) drm_root;
    (void) pci_bus_id;
    (void) expected_total_bytes;
    return best;
#else
    try {
        DIR * dir = ::opendir(drm_root.c_str());
        if (!dir) {
            return best;
        }
        const std::string norm_target_pci = normalize_pci_bus_id(pci_bus_id);
        std::size_t approx_match_count = 0;
        while (struct dirent * ent = ::readdir(dir)) {
            const char * name = ent->d_name;
            if (std::strncmp(name, "card", 4) != 0 || std::strchr(name, '-') != nullptr ||
                name[4] < '0' || name[4] > '9') {
                continue;
            }
            const std::string dev_dir = drm_root + "/" + name + "/device";
            std::uint64_t total_b = 0;
            std::uint64_t used_b = 0;
            const bool has_vram =
                read_sysfs_u64(dev_dir + "/mem_info_vram_total", total_b) &&
                read_sysfs_u64(dev_dir + "/mem_info_vram_used", used_b) &&
                total_b > 0;
            std::uint64_t gtt_total_b = 0;
            std::uint64_t gtt_used_b = 0;
            const bool has_gtt =
                read_sysfs_u64(dev_dir + "/mem_info_gtt_total", gtt_total_b) &&
                read_sysfs_u64(dev_dir + "/mem_info_gtt_used", gtt_used_b) &&
                gtt_total_b > 0;
            const std::uint64_t free_b = (has_vram && total_b > used_b) ? (total_b - used_b) : 0;
            const std::uint64_t gtt_free_b = (has_gtt && gtt_total_b > gtt_used_b) ? (gtt_total_b - gtt_used_b) : 0;
            std::string card_pci;
            if (!norm_target_pci.empty()) {
                if (sysfs_card_matches_pci(dev_dir, norm_target_pci, &card_pci)) {
                    if (!has_vram && !has_gtt) {
                        continue;
                    }
                    best.available = has_vram;
                    best.total_vram_bytes = has_vram ? total_b : 0;
                    best.used_vram_bytes = has_vram ? used_b : 0;
                    best.free_vram_bytes = free_b;
                    best.gtt_available = has_gtt;
                    best.total_gtt_bytes = has_gtt ? gtt_total_b : 0;
                    best.used_gtt_bytes = has_gtt ? gtt_used_b : 0;
                    best.free_gtt_bytes = gtt_free_b;
                    best.card_name = name;
                    best.pci_bus_id = card_pci;
                    best.matched_by_pci = true;
                    best.identity_ambiguous = false;
                    break;
                }
                continue;
            }
            if (!has_vram) {
                continue;
            }
            if (expected_total_bytes > 0) {
                if (!total_within_2pct(total_b, expected_total_bytes)) {
                    continue;
                }
                ++approx_match_count;
                card_pci = read_sysfs_pci_slot_name(dev_dir);
                if (!best.available || free_b < best.free_vram_bytes) {
                    best.available = true;
                    best.total_vram_bytes = total_b;
                    best.used_vram_bytes = used_b;
                    best.free_vram_bytes = free_b;
                    best.gtt_available = has_gtt;
                    best.total_gtt_bytes = has_gtt ? gtt_total_b : 0;
                    best.used_gtt_bytes = has_gtt ? gtt_used_b : 0;
                    best.free_gtt_bytes = gtt_free_b;
                    best.card_name = name;
                    best.pci_bus_id = card_pci;
                    best.matched_by_pci = false;
                }
            }
        }
        ::closedir(dir);
        if (best.available && !best.matched_by_pci && approx_match_count > 1) {
            best.identity_ambiguous = true;
        }
    } catch (...) {
        return {};
    }
    return best;
#endif
}

SysfsVramInfo query_linux_drm_vram_info(const std::string & pci_bus_id,
                                        std::uint64_t expected_total_bytes) noexcept {
    return query_linux_drm_vram_info_in_root("/sys/class/drm", pci_bus_id, expected_total_bytes);
}

std::uint32_t query_linux_kfd_cu_count_in_root(const std::string & kfd_nodes_root,
                                               const std::string & pci_bus_id) noexcept {
#ifdef _WIN32
    (void) kfd_nodes_root;
    (void) pci_bus_id;
    return 0u;
#else
    try {
        const std::string norm = normalize_pci_bus_id(pci_bus_id);
        unsigned int dom = 0, bus = 0, dev = 0, fn = 0;
        if (norm.empty() || std::sscanf(norm.c_str(), "%x:%x:%x.%x", &dom, &bus, &dev, &fn) != 4) {
            return 0u;
        }
        const std::uint64_t want_dom = static_cast<std::uint64_t>(dom);
        const std::uint64_t want_loc =
            ((static_cast<std::uint64_t>(bus) & 0xffULL) << 8) |
            ((static_cast<std::uint64_t>(dev) & 0x1fULL) << 3) |
            (static_cast<std::uint64_t>(fn) & 0x7ULL);

        DIR * dir = ::opendir(kfd_nodes_root.c_str());
        if (!dir) {
            return 0u;
        }
        std::uint32_t found_cu = 0u;
        while (struct dirent * ent = ::readdir(dir)) {
            const char * name = ent->d_name;
            if (name[0] < '0' || name[0] > '9') {
                continue;
            }
            std::ifstream f(kfd_nodes_root + "/" + name + "/properties");
            if (!f) {
                continue;
            }
            std::string key;
            unsigned long long val = 0;
            bool has_dom = false, has_loc = false;
            std::uint64_t node_dom = 0, node_loc = 0, simd_count = 0, simd_per_cu = 0;
            while (f >> key >> val) {
                if (key == "domain") {
                    node_dom = static_cast<std::uint64_t>(val);
                    has_dom = true;
                } else if (key == "location_id") {
                    node_loc = static_cast<std::uint64_t>(val);
                    has_loc = true;
                } else if (key == "simd_count") {
                    simd_count = static_cast<std::uint64_t>(val);
                } else if (key == "simd_per_cu") {
                    simd_per_cu = static_cast<std::uint64_t>(val);
                }
            }
            if (has_dom && has_loc && node_dom == want_dom && node_loc == want_loc &&
                simd_count > 0 && simd_per_cu > 0) {
                found_cu = static_cast<std::uint32_t>(simd_count / simd_per_cu);
                break;
            }
        }
        ::closedir(dir);
        return found_cu;
    } catch (...) {
        return 0u;
    }
#endif
}

std::uint32_t query_linux_kfd_cu_count(const std::string & pci_bus_id) noexcept {
    return query_linux_kfd_cu_count_in_root("/sys/class/kfd/kfd/topology/nodes", pci_bus_id);
}

EffectiveUmaVram resolve_rocm_uma_vram(
    std::uint64_t api_total_bytes,
    std::uint64_t api_free_bytes,
    std::uint32_t cu_count,
    const SysfsVramInfo & sysfs,
    std::optional<std::uint64_t> host_avail_bytes) noexcept {
    EffectiveUmaVram out{};
    out.total_bytes = api_total_bytes;
    out.free_bytes = api_free_bytes;

    const bool has_matched_gtt =
        sysfs.matched_by_pci && sysfs.gtt_available && sysfs.total_gtt_bytes > 0;
    const bool is_carveout_only =
        has_matched_gtt &&
        cu_count >= 8u &&
        sysfs.total_gtt_bytes >= (4ULL << 30) &&
        api_total_bytes < sysfs.total_gtt_bytes &&
        (api_total_bytes < (4ULL << 30) ||
         (sysfs.available && sysfs.total_vram_bytes > 0 && api_total_bytes <= sysfs.total_vram_bytes));
    const bool is_dedicated_carveout_pool =
        !is_carveout_only &&
        sysfs.matched_by_pci && sysfs.available && sysfs.total_vram_bytes > 0 &&
        (!has_matched_gtt || api_total_bytes > sysfs.total_gtt_bytes) &&
        (api_total_bytes <= sysfs.total_vram_bytes || total_within_2pct(api_total_bytes, sysfs.total_vram_bytes));

    if (is_carveout_only) {
        out.total_bytes = sysfs.total_gtt_bytes;
        out.free_bytes = sysfs.free_gtt_bytes;
        out.used_gtt_pool = true;
    } else if (is_dedicated_carveout_pool) {
        // Large static BIOS carveout (e.g., 64-96 GiB carveout > 32 GiB GTT):
        // clamp strictly by dedicated VRAM free, not by the smaller GTT pool or remaining CPU RAM.
        out.free_bytes = std::min<std::uint64_t>(out.free_bytes, sysfs.free_vram_bytes);
    } else if (has_matched_gtt &&
               (api_total_bytes <= sysfs.total_gtt_bytes || total_within_2pct(api_total_bytes, sysfs.total_gtt_bytes))) {
        out.free_bytes = std::min<std::uint64_t>(out.free_bytes, sysfs.free_gtt_bytes);
    }

    if (!is_dedicated_carveout_pool && host_avail_bytes.has_value()) {
        out.free_bytes = std::min<std::uint64_t>(out.free_bytes, *host_avail_bytes);
    }
    if (out.free_bytes > out.total_bytes) {
        out.free_bytes = out.total_bytes;
    }
    return out;
}

const char * device_stream_kind_name(DeviceStreamKind stream) noexcept {
    switch (stream) {
        case DeviceStreamKind::compute: return "compute";
        case DeviceStreamKind::transfer_h2d: return "transfer_h2d";
        case DeviceStreamKind::transfer_d2h: return "transfer_d2h";
    }
    return "unknown";
}

HostMockDeviceBackend::HostMockDeviceBackend(HostMockDeviceConfig config)
    : config_(std::move(config)) {
    if (config_.total_vram_bytes == 0 || config_.max_chunk_bytes == 0) {
        throw Error(Failure::invalid_group, "HostMockDeviceBackend requires non-zero VRAM and max_chunk_bytes");
    }
    if (config_.initial_used_vram_bytes > config_.total_vram_bytes) {
        throw Error(Failure::invalid_group, "initial_used_vram_bytes exceeds total_vram_bytes");
    }
    if (config_.async_transfer_thread) {
        worker_ = std::thread(&HostMockDeviceBackend::worker_loop, this);
    }
}

HostMockDeviceBackend::~HostMockDeviceBackend() {
    if (worker_.joinable()) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        cv_.notify_all();
        worker_.join();
    }
}

DeviceInfo HostMockDeviceBackend::query_device_info() const {
    DeviceInfo info;
    info.backend_name = "host_mock";
    info.device_name = config_.device_name;
    info.arch_name = config_.arch_name;
    info.pci_bus_id = config_.pci_bus_id;
    info.device_index = 0;
    info.total_vram_bytes = config_.total_vram_bytes;
    info.free_vram_bytes = query_free_vram_bytes();
    info.max_chunk_bytes = config_.max_chunk_bytes;
    info.discrete_gpu = true;
    info.supports_timeline_fence = true;
    info.supports_host_cached_d2h = true;
    return info;
}

std::uint64_t HostMockDeviceBackend::query_free_vram_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    const std::uint64_t used = config_.initial_used_vram_bytes + allocated_device_bytes_;
    return used >= config_.total_vram_bytes ? 0 : (config_.total_vram_bytes - used);
}

DeviceChunk HostMockDeviceBackend::alloc_device_chunk(std::size_t bytes) {
    if (bytes == 0) {
        throw Error(Failure::invalid_group, "cannot allocate zero-byte device chunk");
    }
    if (bytes > config_.max_chunk_bytes) {
        throw Error(Failure::insufficient_budget,
                    "requested device chunk (" + std::to_string(bytes) +
                    " bytes) exceeds max_chunk_bytes (" + std::to_string(config_.max_chunk_bytes) + ")");
    }
    if (fail_alloc_.load(std::memory_order_acquire)) {
        throw Error(Failure::allocation, "injected device chunk allocation failure");
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const std::uint64_t used = config_.initial_used_vram_bytes + allocated_device_bytes_;
        if (used > config_.total_vram_bytes || bytes > config_.total_vram_bytes - used) {
            throw Error(Failure::insufficient_budget,
                        "insufficient device VRAM for chunk of " + std::to_string(bytes) + " bytes");
        }
        allocated_device_bytes_ += bytes;
        ++live_chunks_;
    }
    void * ptr = nullptr;
    try {
        ptr = alloc_aligned_host(bytes, allocation_alignment);
    } catch (...) {
        std::lock_guard<std::mutex> lock(mutex_);
        allocated_device_bytes_ -= bytes;
        --live_chunks_;
        throw;
    }
    std::memset(ptr, 0, bytes);
    return DeviceChunk{ptr, bytes, reinterpret_cast<std::uint64_t>(ptr)};
}

void HostMockDeviceBackend::free_device_chunk(DeviceChunk & chunk) noexcept {
    if (!chunk.valid()) {
        chunk = {};
        return;
    }
    // Ensure any queued async copy targeting this chunk completes before freeing.
    if (worker_.joinable()) {
        std::unique_lock<std::mutex> lock(mutex_);
        done_cv_.wait(lock, [&]() { return queue_.empty(); });
    }
#ifdef _WIN32
    _aligned_free(chunk.base_ptr);
#else
    std::free(chunk.base_ptr);
#endif
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (allocated_device_bytes_ >= chunk.bytes) {
            allocated_device_bytes_ -= chunk.bytes;
        } else {
            allocated_device_bytes_ = 0;
        }
        if (live_chunks_ > 0) {
            --live_chunks_;
        }
    }
    chunk = {};
}

PinnedHostBuffer HostMockDeviceBackend::alloc_pinned_host(std::size_t bytes, std::size_t alignment) {
    if (bytes == 0) {
        throw Error(Failure::invalid_group, "cannot allocate zero-byte pinned host buffer");
    }
    if (fail_alloc_.load(std::memory_order_acquire)) {
        throw Error(Failure::allocation, "injected pinned host allocation failure");
    }
    void * ptr = alloc_aligned_host(bytes, alignment);
    std::memset(ptr, 0, bytes);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        allocated_pinned_bytes_ += bytes;
    }
    return PinnedHostBuffer{ptr, bytes, reinterpret_cast<std::uint64_t>(ptr)};
}

void HostMockDeviceBackend::free_pinned_host(PinnedHostBuffer & buf) noexcept {
    if (!buf.valid()) {
        buf = {};
        return;
    }
    if (worker_.joinable()) {
        std::unique_lock<std::mutex> lock(mutex_);
        done_cv_.wait(lock, [&]() { return queue_.empty(); });
    }
#ifdef _WIN32
    _aligned_free(buf.host_ptr);
#else
    std::free(buf.host_ptr);
#endif
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (allocated_pinned_bytes_ >= buf.bytes) {
            allocated_pinned_bytes_ -= buf.bytes;
        } else {
            allocated_pinned_bytes_ = 0;
        }
    }
    buf = {};
}

void HostMockDeviceBackend::validate_chunk_bounds(const DeviceChunk & chunk, std::size_t offset,
                                                  std::size_t bytes) const {
    if (!chunk.valid()) {
        throw Error(Failure::invalid_group, "invalid device chunk");
    }
    if (offset > chunk.bytes || bytes > chunk.bytes - offset) {
        throw Error(Failure::out_of_range, "device copy extent exceeds chunk bounds");
    }
}

void HostMockDeviceBackend::copy_h2d_async(const DeviceChunk & dst_chunk, std::size_t dst_offset,
                                           const void * src_host, std::size_t bytes,
                                           DeviceStreamKind) {
    validate_chunk_bounds(dst_chunk, dst_offset, bytes);
    if (bytes == 0) {
        return;
    }
    if (!src_host) {
        throw Error(Failure::invalid_group, "null host source for H2D copy");
    }
    if (fail_copy_.load(std::memory_order_acquire)) {
        throw Error(Failure::io, "injected H2D copy failure");
    }
    h2d_calls_.fetch_add(1, std::memory_order_relaxed);
    h2d_bytes_.fetch_add(bytes, std::memory_order_relaxed);

    auto * dst = static_cast<unsigned char *>(dst_chunk.base_ptr) + dst_offset;
    if (!config_.async_transfer_thread) {
        std::memcpy(dst, src_host, bytes);
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        queue_.push_back(PendingOp{PendingOp::Kind::h2d, dst, src_host, bytes, 0});
    }
    cv_.notify_one();
}

void HostMockDeviceBackend::copy_d2h_async(void * dst_host, const DeviceChunk & src_chunk,
                                           std::size_t src_offset, std::size_t bytes,
                                           DeviceStreamKind) {
    validate_chunk_bounds(src_chunk, src_offset, bytes);
    if (bytes == 0) {
        return;
    }
    if (!dst_host) {
        throw Error(Failure::invalid_group, "null host destination for D2H copy");
    }
    if (fail_copy_.load(std::memory_order_acquire)) {
        throw Error(Failure::io, "injected D2H copy failure");
    }
    d2h_calls_.fetch_add(1, std::memory_order_relaxed);

    const auto * src = static_cast<const unsigned char *>(src_chunk.base_ptr) + src_offset;
    if (!config_.async_transfer_thread) {
        std::memcpy(dst_host, src, bytes);
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        queue_.push_back(PendingOp{PendingOp::Kind::d2h, dst_host, src, bytes, 0});
    }
    cv_.notify_one();
}

std::uint64_t HostMockDeviceBackend::record_fence(DeviceStreamKind) {
    std::lock_guard<std::mutex> lock(mutex_);
    const std::uint64_t fence = next_fence_++;
    if (!config_.async_transfer_thread) {
        completed_fence_ = fence;
        return fence;
    }
    queue_.push_back(PendingOp{PendingOp::Kind::fence, nullptr, nullptr, 0, fence});
    cv_.notify_one();
    return fence;
}

bool HostMockDeviceBackend::query_fence(std::uint64_t fence) const {
    if (fence == 0) {
        return true;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    return completed_fence_ >= fence;
}

bool HostMockDeviceBackend::wait_fence_host(std::uint64_t fence, std::uint64_t timeout_ns) {
    if (fence == 0) {
        return true;
    }
    host_wait_calls_.fetch_add(1, std::memory_order_relaxed);
    std::unique_lock<std::mutex> lock(mutex_);
    if (completed_fence_ >= fence) {
        return true;
    }
    if (timeout_ns == 0) {
        done_cv_.wait(lock, [&]() { return completed_fence_ >= fence || stop_; });
        return completed_fence_ >= fence;
    }
    return done_cv_.wait_for(lock, std::chrono::nanoseconds(timeout_ns),
                             [&]() { return completed_fence_ >= fence || stop_; }) &&
           completed_fence_ >= fence;
}

bool HostMockDeviceBackend::wait_fence_stream(DeviceStreamKind, std::uint64_t fence) {
    stream_wait_calls_.fetch_add(1, std::memory_order_relaxed);
    if (fail_stream_wait_.load(std::memory_order_acquire)) {
        return false;
    }
    if (fence == 0) {
        return true;
    }
    // On the host mock, compute reads CPU memory directly, so waiting the stream
    // must ensure the prior async H2D copy has completed before compute touches the bytes.
    return wait_fence_host(fence, 0);
}

void HostMockDeviceBackend::synchronize_stream(DeviceStreamKind stream) {
    const std::uint64_t f = record_fence(stream);
    if (!wait_fence_host(f, 0)) {
        throw Error(Failure::compute, "device stream synchronization failed");
    }
}

std::uint64_t HostMockDeviceBackend::allocated_device_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return allocated_device_bytes_;
}

std::uint64_t HostMockDeviceBackend::allocated_pinned_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return allocated_pinned_bytes_;
}

std::size_t HostMockDeviceBackend::live_chunk_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return live_chunks_;
}

void HostMockDeviceBackend::worker_loop() {
    while (true) {
        PendingOp op;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [&]() { return stop_ || !queue_.empty(); });
            if (queue_.empty()) {
                if (stop_) {
                    return;
                }
                continue;
            }
            op = queue_.front();
        }
        if (op.kind == PendingOp::Kind::h2d || op.kind == PendingOp::Kind::d2h) {
            if (config_.simulated_copy_delay_us > 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(config_.simulated_copy_delay_us));
            }
            std::memcpy(op.dst, op.src, op.bytes);
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            queue_.pop_front();
            if (op.kind == PendingOp::Kind::fence && op.fence > completed_fence_) {
                completed_fence_ = op.fence;
            }
        }
        done_cv_.notify_all();
    }
}

} // namespace ppr
