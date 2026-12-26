#include "ppr/startup_capacity.hpp"
#include "ppr/expert_source.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string_view>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

namespace ppr {
namespace {

void bound(std::optional<std::uint64_t> & value, std::uint64_t max) {
    value = value ? std::min(*value, max) : max;
}

#if !defined(__APPLE__) && !defined(_WIN32)
std::optional<std::uint64_t> number(std::string_view value) {
    std::uint64_t result = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()) {
        return {};
    }
    return result;
}

std::optional<std::uint64_t> field(std::istream & stream, std::string_view key) {
    for (std::string line; std::getline(stream, line);) {
        std::istringstream row(line);
        std::string name, value;
        if (row >> name >> value && name == key) {
            return number(value);
        }
    }
    return {};
}

std::string read_value(const std::filesystem::path & file) {
    std::ifstream stream(file);
    std::string value;
    stream >> value;
    return value;
}

void inspect_cgroup(HostMemory & memory, const std::filesystem::path & mount,
                    std::filesystem::path group) {
    for (;; group = group.parent_path()) {
        const auto limit_text = read_value(group / "memory.max");
        if (limit_text == "max") {
            memory.cgroup_observed = true;
        } else if (const auto limit = number(limit_text)) {
            bound(memory.cgroup_limit, *limit);
            memory.cgroup_observed = true;
            if (const auto current = number(read_value(group / "memory.current"))) {
                std::ifstream stat(group / "memory.stat");
                std::uint64_t inactive_file = 0;
                std::uint64_t active_file = 0;
                std::uint64_t file_dirty = 0;
                std::uint64_t file_writeback = 0;
                for (std::string line; std::getline(stat, line);) {
                    std::istringstream row(line);
                    std::string name;
                    std::string val_text;
                    if (!(row >> name >> val_text)) {
                        continue;
                    }
                    if (const auto v = number(val_text)) {
                        if (name == "inactive_file") {
                            inactive_file = *v;
                        } else if (name == "active_file") {
                            active_file = *v;
                        } else if (name == "file_dirty") {
                            file_dirty = *v;
                        } else if (name == "file_writeback") {
                            file_writeback = *v;
                        }
                    }
                }
                const std::uint64_t file_lru =
                    (inactive_file > std::numeric_limits<std::uint64_t>::max() - active_file)
                        ? std::numeric_limits<std::uint64_t>::max()
                        : (inactive_file + active_file);
                const std::uint64_t file_unreclaimable =
                    (file_dirty > std::numeric_limits<std::uint64_t>::max() - file_writeback)
                        ? std::numeric_limits<std::uint64_t>::max()
                        : (file_dirty + file_writeback);
                const std::uint64_t clean_file =
                    (file_lru > file_unreclaimable) ? (file_lru - file_unreclaimable) : 0ULL;
                const auto used = *current - std::min(*current, clean_file);
                bound(memory.cgroup_available, *limit - std::min(*limit, used));
            } else {
                // Fail conservative: finite memory.max without readable memory.current must
                // never skip this restrictive level in favor of a looser ancestor.
                bound(memory.cgroup_available, 0ULL);
            }
        }
        if (group == mount || group == group.root_path() || group.empty()) {
            break;
        }
    }
}
#endif

std::string shortfall(const char * domain, std::size_t required, std::uint64_t available) {
    return std::string(domain) + " requires " + std::to_string(required) +
           " bytes, available " + std::to_string(available) +
           " bytes, short by " + std::to_string(required - available) + " bytes";
}

constexpr std::array profile_names{"manual", "conservative", "balanced", "aggressive"};
constexpr std::array domain_names{"shared", "scene1-host", "scene1-device", "scene2-host", "scene2-device"};

template<class Enum, std::size_t N>
Enum parse_choice(std::string_view name, const std::array<const char *, N> & names) {
    const auto entry = std::find(names.begin(), names.end(), name);
    if (entry == names.end()) {
        throw std::invalid_argument("unknown capacity option: " + std::string(name));
    }
    return static_cast<Enum>(entry - names.begin());
}

std::size_t percentage(std::size_t bytes, unsigned percent) {
    return bytes / 100 * percent + bytes % 100 * percent / 100;
}

std::size_t round_up(std::size_t bytes, std::size_t alignment) {
    if (!alignment) {
        throw std::invalid_argument("capacity granularity must be positive");
    }
    const auto remainder = bytes % alignment;
    return remainder ? capacity_add(bytes, alignment - remainder) : bytes;
}

std::string optional_number(std::optional<std::uint64_t> value) {
    return value ? std::to_string(*value) : "null";
}

} // namespace

std::size_t capacity_add(std::size_t a, std::size_t b) {
    if (b > SIZE_MAX - a) {
        throw Error(Failure::insufficient_budget, "capacity sum overflows");
    }
    return a + b;
}

std::size_t capacity_mul(std::size_t a, std::size_t b) {
    if (a && b > SIZE_MAX / a) {
        throw Error(Failure::insufficient_budget, "capacity product overflows");
    }
    return a * b;
}

std::size_t aligned_allocation_size(std::size_t bytes) {
    return round_up(bytes, allocation_alignment);
}

MemoryProfile parse_memory_profile(std::string_view name) { return parse_choice<MemoryProfile>(name, profile_names); }
MemoryDomain parse_memory_domain(std::string_view name) { return parse_choice<MemoryDomain>(name, domain_names); }
const char * memory_profile_name(MemoryProfile profile) { return profile_names.at(static_cast<std::size_t>(profile)); }
const char * memory_domain_name(MemoryDomain domain) { return domain_names.at(static_cast<std::size_t>(domain)); }

DomainQuote quote_domain(std::size_t estimated, std::size_t calibrated, std::size_t planned_peak,
                         std::size_t reserve, std::size_t granularity,
                         std::optional<std::uint64_t> available) {
    if (planned_peak < estimated) {
        throw std::invalid_argument("planned peak is below the necessary capacity estimate");
    }
    const auto base = std::max(estimated, calibrated);
    const auto margin = base / 5 + (base % 5 != 0);
    const auto minimum = round_up(capacity_add(base, margin), granularity);
    const auto required = round_up(capacity_add(capacity_add(minimum, planned_peak - estimated), reserve), granularity);
    const auto prediction_minimum = round_up(capacity_add(minimum, minimum / 2 + minimum % 2), granularity);
    return {estimated, base, margin, minimum, prediction_minimum, required, reserve, available};
}

std::size_t DomainQuote::discretionary() const {
    if (!available || *available <= minimum || *available - minimum <= reserve) {
        return 0;
    }
    return static_cast<std::size_t>(std::min<std::uint64_t>(SIZE_MAX, *available - minimum - reserve));
}

bool DomainQuote::prediction_fits() const {
    return available && *available >= prediction_minimum && *available - prediction_minimum >= reserve;
}

std::string DomainQuote::json() const {
    std::ostringstream out;
    out << "{\"estimated_bytes\":" << estimated << ",\"calibrated_base_bytes\":" << calibrated
        << ",\"safety_margin_bytes\":" << margin << ",\"minimum_supported_bytes\":" << minimum
        << ",\"prediction_minimum_bytes\":" << prediction_minimum
        << ",\"prediction_capacity_eligible\":" << (available ? (prediction_fits() ? "true" : "false") : "null")
        << ",\"required_bytes\":" << required << ",\"explicit_reserve_bytes\":" << reserve
        << ",\"available_bytes\":" << optional_number(available)
        << ",\"discretionary_bytes\":" << (available ? std::to_string(discretionary()) : "null")
        << ",\"shortfall_bytes\":" << (available ? std::to_string(required - std::min<std::uint64_t>(required, *available)) : "null")
        << '}';
    return out.str();
}

DomainBudget divide_domain_budget(MemoryProfile profile, MemoryDomain domain, std::size_t bytes) {
    struct Share { unsigned cs, hs, host_residency, upload, prefetch_slots; };
    constexpr Share shares[][3] = {
        {{25, 0, 0, 0, 0}, {55, 5, 0, 0, 4}, {75, 10, 0, 0, 8}},
        {{0, 0, 0, 0, 0}, {0, 5, 0, 0, 4}, {0, 10, 0, 0, 8}},
        {{25, 0, 0, 0, 0}, {55, 0, 0, 0, 0}, {75, 0, 0, 0, 0}},
        {{0, 0, 25, 0, 0}, {0, 5, 50, 0, 8}, {0, 10, 70, 0, 16}},
        {{35, 0, 0, 0, 0}, {60, 0, 0, 5, 0}, {80, 0, 0, 10, 0}},
    };
    if (profile == MemoryProfile::manual) {
        return {0, 0, 0, 0, bytes, 0};
    }
    const auto share = shares[static_cast<std::size_t>(domain)][static_cast<std::size_t>(profile) - 1];
    DomainBudget result{percentage(bytes, share.cs), percentage(bytes, share.hs),
                        percentage(bytes, share.host_residency), percentage(bytes, share.upload), 0,
                        share.prefetch_slots};
    result.unassigned = bytes - result.cs - result.hs - result.host_residency - result.upload_ahead;
    return result;
}

std::size_t budget_slots(std::size_t bytes, std::size_t stride, std::size_t maximum) {
    const auto usable = bytes - bytes % allocation_alignment;
    return stride ? std::min(usable / stride, maximum) : 0;
}

std::optional<std::uint64_t> HostMemory::effective() const {
    auto result = available;
    if (cgroup_limit) {
        bound(result, *cgroup_limit);
    }
    if (cgroup_available) {
        bound(result, *cgroup_available);
    }
    return result;
}

std::uint64_t compute_macos_reclaimable_bytes(std::uint64_t free_pages,
                                              std::uint64_t speculative_pages,
                                              std::uint64_t external_pages,
                                              std::uint64_t purgeable_pages,
                                              std::uint64_t internal_pages,
                                              std::uint64_t page_size,
                                              std::uint64_t total_mem_bytes) noexcept {
    if (page_size == 0ULL) {
        return 0ULL;
    }
    const std::uint64_t free_no_spec =
        (free_pages > speculative_pages) ? (free_pages - speculative_pages) : 0ULL;
    const std::uint64_t purgeable_int = std::min(purgeable_pages, internal_pages);
    auto sat_add64 = [](std::uint64_t a, std::uint64_t b) noexcept -> std::uint64_t {
        return (a > UINT64_MAX - b) ? UINT64_MAX : (a + b);
    };
    const std::uint64_t reclaimable_pages =
        sat_add64(sat_add64(free_no_spec, external_pages), purgeable_int);
    std::uint64_t avail = (reclaimable_pages > UINT64_MAX / page_size)
        ? UINT64_MAX
        : (reclaimable_pages * page_size);
    if (total_mem_bytes > 0ULL && avail > total_mem_bytes) {
        avail = total_mem_bytes;
    }
    return avail;
}

HostMemory inspect_host_memory() {
    HostMemory memory;
#ifdef __APPLE__
    std::uint64_t total_mem = 0;
    std::size_t len = sizeof(total_mem);
    if (::sysctlbyname("hw.memsize", &total_mem, &len, nullptr, 0) != 0) {
        total_mem = 0;
    }
    const mach_port_t host = ::mach_host_self();
    vm_size_t page_sz = 0;
    vm_statistics64_data_t vm_stat{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const bool ok =
        host != MACH_PORT_NULL &&
        ::host_page_size(host, &page_sz) == KERN_SUCCESS &&
        ::host_statistics64(host, HOST_VM_INFO64,
                            reinterpret_cast<host_info64_t>(&vm_stat), &count) == KERN_SUCCESS &&
        page_sz > 0;
    if (host != MACH_PORT_NULL) {
        (void) ::mach_port_deallocate(::mach_task_self(), host);
    }
    if (ok) {
        memory.available = compute_macos_reclaimable_bytes(
            static_cast<std::uint64_t>(vm_stat.free_count),
            static_cast<std::uint64_t>(vm_stat.speculative_count),
            static_cast<std::uint64_t>(vm_stat.external_page_count),
            static_cast<std::uint64_t>(vm_stat.purgeable_count),
            static_cast<std::uint64_t>(vm_stat.internal_page_count),
            static_cast<std::uint64_t>(page_sz),
            total_mem);
    }
    return memory;
#elif defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (::GlobalMemoryStatusEx(&ms) != 0) {
        memory.available = static_cast<std::uint64_t>(ms.ullAvailPhys);
    }
    return memory;
#else
    std::ifstream meminfo("/proc/meminfo");
    if (const auto kib = field(meminfo, "MemAvailable:")) {
        if (*kib <= UINT64_MAX / 1024) {
            memory.available = *kib * 1024;
        }
    }

    std::ifstream membership("/proc/self/cgroup");
    std::filesystem::path group;
    for (std::string line; std::getline(membership, line);) {
        if (line.compare(0, 3, "0::") == 0) {
            group = line.substr(3);
            break;
        }
    }
    if (group.empty()) {
        return memory;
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
        const std::filesystem::path mount(mount_path);
        auto relative = group.lexically_relative(root);
        if (!relative.empty() && *relative.begin() != "..") {
            inspect_cgroup(memory, mount, relative == "." ? mount : mount / relative);
        } else {
            // Inside a cgroup-namespaced container, /proc/self/cgroup may be relative to the
            // namespace root ("0::/") while mountinfo exposes a host-side root path.
            std::error_code ec;
            if (std::filesystem::exists(mount / "memory.max", ec) ||
                std::filesystem::exists(mount / "memory.current", ec)) {
                const auto target = (group == "/") ? mount : (mount / group.relative_path());
                inspect_cgroup(memory, mount, target);
            }
        }
    }
    return memory;
#endif
}

CapacityReport check_cpu_capacity(const char * policy, CapacityUsage usage, HostMemory memory,
                                  const CapacityOptions & options) {
    const auto floor = capacity_add(usage.bank, usage.expert_workspace);
    const auto required = capacity_add(capacity_add(floor, usage.cs), usage.hs);
    const auto weights = capacity_add(usage.mapped_working_pages, usage.copied_model_bytes);
    const auto runtime = capacity_add(capacity_add(capacity_add(usage.kv, usage.output), usage.context_graph), weights);
    const auto host_floor = capacity_add(floor, runtime);
    const bool prefetch_active = (usage.hs != 0) || (usage.hs_slots != 0);
    const auto predictor = prefetch_active ? predictor_runtime_allowance : 0;
    const auto host_required = capacity_add(capacity_add(required, runtime), predictor);
    auto available = memory.effective();
    if (available && usage.copied_model_bytes) {
        // The snapshot already sees the model's copied weights. Compare
        // the total quote against available bytes plus those known charges.
        *available += std::min<std::uint64_t>(UINT64_MAX - *available, usage.copied_model_bytes);
        if (memory.cgroup_limit) {
            bound(available, *memory.cgroup_limit);
        }
    }
    if (options.host_limit) {
        bound(available, *options.host_limit);
    }
#ifdef _WIN32
    SYSTEM_INFO sys_info{};
    ::GetSystemInfo(&sys_info);
    const std::size_t page_granularity =
        (sys_info.dwPageSize > 0u) ? static_cast<std::size_t>(sys_info.dwPageSize) : allocation_alignment;
#else
    const auto page = ::sysconf(_SC_PAGESIZE);
    const std::size_t page_granularity =
        (page > 0) ? static_cast<std::size_t>(page) : allocation_alignment;
#endif
    const auto host = quote_domain(host_floor, options.calibrated, host_required, options.reserve,
                                  page_granularity, available);
    CapacityReport result{policy, usage, memory, floor, required, host_floor, host_required, host,
                          divide_domain_budget(options.profile, MemoryDomain::shared, host.discretionary()),
                          options.profile, {}};
    if (required > usage.expert_budget) {
        result.error = shortfall("expert ledger", required, usage.expert_budget);
    } else if (available && host.required > *available) {
        result.error = shortfall("host memory (including startup margin)", host.required, *available);
    } else if (prefetch_active && !host.prediction_fits()) {
        result.error = available ? shortfall("host memory for prediction", capacity_add(host.prediction_minimum, options.reserve), *available)
                                 : "host capacity for prediction is unknown; provide an explicit host limit";
    }
    return result;
}

std::string CapacityReport::json() const {
    const auto spare = usage.expert_budget - std::min(expert_required, usage.expert_budget);
    std::ostringstream out;
    out << "{\"status\":\"" << (error.empty() ? "admitted" : "rejected")
        << "\",\"cs_policy\":\"" << policy
        << "\",\"backend\":\"cpu\",\"vram_required_bytes\":0,\"vram_available_bytes\":null"
        << ",\"memory_profile\":\"" << memory_profile_name(profile) << '\"'
        << ",\"domains\":{\"host\":" << host.json() << ",\"device\":null}"
        << ",\"expert_payload_bytes\":" << usage.expert_payload
        << ",\"nonexpert_mapped_bytes\":" << usage.mapped_payload
        << ",\"bank_bytes\":" << usage.bank << ",\"expert_workspace_bytes\":" << usage.expert_workspace
        << ",\"hs_bytes\":" << usage.hs << ",\"cs_bytes\":" << usage.cs << ",\"kv_bytes\":" << usage.kv
        << ",\"output_buffer_bytes\":" << usage.output
        << ",\"context_graph_bytes\":" << (usage.context_graph_measured ? std::to_string(usage.context_graph) : "null")
        << ",\"mapped_page_allowance_bytes\":" << usage.mapped_working_pages
        << ",\"copied_model_bytes\":" << usage.copied_model_bytes
        << ",\"predictor_runtime_allowance_bytes\":" << ((usage.hs || usage.hs_slots) ? predictor_runtime_allowance : 0)
        << ",\"expert_floor_bytes\":" << expert_floor
        << ",\"expert_required_bytes\":" << expert_required
        << ",\"expert_budget_bytes\":" << usage.expert_budget
        << ",\"expert_headroom_bytes\":" << spare
        << ",\"host_floor_bytes\":" << host_floor << ",\"host_required_bytes\":" << host_required
        << ",\"host_available_bytes\":" << optional_number(memory.available)
        << ",\"cgroup_limit_bytes\":" << optional_number(memory.cgroup_limit)
        << ",\"cgroup_available_bytes\":" << optional_number(memory.cgroup_available)
        << ",\"effective_host_headroom_bytes\":" << optional_number(host.available)
        << ",\"cs_slots\":" << usage.cs_slots << ",\"hs_slots\":" << usage.hs_slots
        << ",\"preset_cs_bytes\":" << discretionary.cs << ",\"preset_hs_bytes\":" << discretionary.hs
        << ",\"preset_prefetch_slot_limit\":" << discretionary.prefetch_slot_limit
        << ",\"cgroup_telemetry\":\"" << (memory.cgroup_observed ? "observed" : "unknown") << '"'
        << ",\"host_estimate\":\""
        << (usage.context_graph_measured ? "scheduled_buffers_plus_expert_payloads" : "preliminary_buffer_floor") << '"'
        << ",\"host_margin_warning\":"
        << ((!host.available || host.required > *host.available) ? "true" : "false");
    if (!error.empty()) {
        // The diagnostic is built entirely from fixed domain names and integer byte counts.
        out << ",\"error\":\"" << error << '"';
    }
    return out.str() + '}';
}

} // namespace ppr
