#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace ppr {

inline constexpr std::size_t allocation_alignment = 64;
inline constexpr std::size_t predictor_runtime_allowance = 32 * 1024 * 1024;
std::size_t capacity_add(std::size_t a, std::size_t b);
std::size_t capacity_mul(std::size_t a, std::size_t b);
std::size_t aligned_allocation_size(std::size_t bytes);

enum class MemoryProfile { manual, conservative, balanced, aggressive };
enum class MemoryDomain { shared, scene1_host, scene1_device, scene2_host, scene2_device };

MemoryProfile parse_memory_profile(std::string_view name);
MemoryDomain parse_memory_domain(std::string_view name);
const char * memory_profile_name(MemoryProfile profile);
const char * memory_domain_name(MemoryDomain domain);

struct DomainQuote {
    std::size_t estimated;
    std::size_t calibrated;
    std::size_t margin;
    std::size_t minimum;
    std::size_t prediction_minimum;
    std::size_t required;
    std::size_t reserve;
    std::optional<std::uint64_t> available;

    std::size_t discretionary() const;
    bool prediction_fits() const;
    std::string json() const;
};

DomainQuote quote_domain(std::size_t estimated, std::size_t calibrated, std::size_t planned_peak,
                         std::size_t reserve, std::size_t granularity,
                         std::optional<std::uint64_t> available);

struct DomainBudget {
    std::size_t cs = 0;
    std::size_t hs = 0;
    std::size_t host_residency = 0;
    std::size_t upload_ahead = 0;
    std::size_t unassigned = 0;
    std::size_t prefetch_slot_limit = 0;
};

DomainBudget divide_domain_budget(MemoryProfile profile, MemoryDomain domain, std::size_t bytes);
std::size_t budget_slots(std::size_t bytes, std::size_t stride, std::size_t maximum);

struct CapacityOptions {
    MemoryProfile profile = MemoryProfile::manual;
    std::optional<std::uint64_t> host_limit;
    std::size_t calibrated = 0;
    std::size_t reserve = 0;
    std::optional<std::size_t> hs_budget;
    bool expert_budget_explicit = false;
    bool cs_policy_explicit = false;
    bool cs_budget_explicit = false;
    bool prefetch_slots_explicit = false;
    bool prefetch_enabled = false;
};

struct HostMemory {
    std::optional<std::uint64_t> available;
    std::optional<std::uint64_t> cgroup_limit;
    std::optional<std::uint64_t> cgroup_available;
    bool cgroup_observed = false;

    std::optional<std::uint64_t> effective() const;
};

HostMemory inspect_host_memory();

// Computes reclaimable host memory on macOS XNU from vm_statistics64 page counts.
// In XNU: free_count includes speculative_count, active+inactive+speculative ==
// external_page_count + internal_page_count, and purgeable_count <= internal_page_count.
// Summing disjoint (free_count - speculative_count) + external_page_count +
// min(purgeable_count, internal_page_count) includes clean active/inactive/speculative
// file-backed pages (invariant to read-only mmap/GGUF page-cache warmup) while excluding
// wired, compressed, and non-purgeable anonymous/GPU allocations.
std::uint64_t compute_macos_reclaimable_bytes(std::uint64_t free_pages,
                                              std::uint64_t speculative_pages,
                                              std::uint64_t external_pages,
                                              std::uint64_t purgeable_pages,
                                              std::uint64_t internal_pages,
                                              std::uint64_t page_size,
                                              std::uint64_t total_mem_bytes) noexcept;

struct CapacityUsage {
    std::size_t expert_budget = 0;
    std::size_t bank = 0;
    std::size_t expert_workspace = 0;
    std::size_t cs = 0;
    std::size_t hs = 0;
    std::size_t kv = 0;
    std::size_t output = 0;
    std::size_t mapped_working_pages = 0;
    std::size_t copied_model_bytes = 0;
    std::uint64_t mapped_payload = 0;
    std::uint64_t expert_payload = 0;
    std::size_t context_graph = 0;
    bool context_graph_measured = false;
    std::size_t cs_slots = 0;
    std::size_t hs_slots = 0;
};

struct CapacityReport {
    const char * policy;
    CapacityUsage usage;
    HostMemory memory;
    std::size_t expert_floor;
    std::size_t expert_required;
    std::size_t host_floor;
    std::size_t host_required;
    DomainQuote host;
    DomainBudget discretionary;
    MemoryProfile profile;
    std::string error;
    std::string json() const;
};

CapacityReport check_cpu_capacity(const char * policy, CapacityUsage usage, HostMemory memory,
                                  const CapacityOptions & options = {});

} // namespace ppr
