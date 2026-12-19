#include "ppr/device_backend.hpp"
#include "ppr/startup_capacity.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <sstream>
#include <unistd.h>

namespace ppr {
namespace {

bool env_nonempty(const char * name) noexcept {
    const char * v = std::getenv(name);
    return v != nullptr && *v != '\0';
}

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
#endif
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

SysfsVramInfo query_linux_drm_vram_info_in_root(const std::string & drm_root,
                                                const std::string & pci_bus_id,
                                                std::uint64_t expected_total_bytes) noexcept {
    SysfsVramInfo best;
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
}

SysfsVramInfo query_linux_drm_vram_info(const std::string & pci_bus_id,
                                        std::uint64_t expected_total_bytes) noexcept {
    return query_linux_drm_vram_info_in_root("/sys/class/drm", pci_bus_id, expected_total_bytes);
}

std::uint32_t query_linux_kfd_cu_count_in_root(const std::string & kfd_nodes_root,
                                               const std::string & pci_bus_id) noexcept {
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
    std::free(chunk.base_ptr);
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
    std::free(buf.host_ptr);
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
