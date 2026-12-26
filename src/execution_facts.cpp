#include "ppr/execution_facts.hpp"
#include "ppr/ggml_ext_bridge.hpp"
#include "ppr/kv_spill_arena.hpp"
#include "ppr/runtime_coordinator.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <utility>

#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
#include <sys/statvfs.h>
#include <unistd.h>
#endif

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace ppr {
namespace {

constexpr std::uint64_t kFactsGiB = 1ULL << 30;

struct ErrnoGuard {
    int saved = 0;
    ErrnoGuard() noexcept : saved(errno) {}
    ~ErrnoGuard() noexcept { errno = saved; }
    ErrnoGuard(const ErrnoGuard &) = delete;
    ErrnoGuard & operator=(const ErrnoGuard &) = delete;
};

std::uint64_t sat_add_u64(std::uint64_t a, std::uint64_t b) noexcept {
    return (b > (std::numeric_limits<std::uint64_t>::max() - a))
        ? std::numeric_limits<std::uint64_t>::max()
        : (a + b);
}

std::uint64_t sat_sub_u64(std::uint64_t a, std::uint64_t b) noexcept {
    return (a > b) ? (a - b) : 0ULL;
}

std::uint64_t sat_mul_u64(std::uint64_t a, std::uint64_t b) noexcept {
    if (a == 0ULL || b == 0ULL) {
        return 0ULL;
    }
    if (a > (std::numeric_limits<std::uint64_t>::max() / b)) {
        return std::numeric_limits<std::uint64_t>::max();
    }
    return a * b;
}

std::uint64_t sat_add_u64_flag(std::uint64_t a, std::uint64_t b, bool & saturated) noexcept {
    if (b > (std::numeric_limits<std::uint64_t>::max() - a)) {
        saturated = true;
        return std::numeric_limits<std::uint64_t>::max();
    }
    return a + b;
}

std::uint64_t sat_mul_u64_flag(std::uint64_t a, std::uint64_t b, bool & saturated) noexcept {
    if (a == 0ULL || b == 0ULL) {
        return 0ULL;
    }
    if (a > (std::numeric_limits<std::uint64_t>::max() / b)) {
        saturated = true;
        return std::numeric_limits<std::uint64_t>::max();
    }
    return a * b;
}

std::uint32_t canonical_hash_pool_id(std::string_view key) noexcept {
    std::uint32_t h = 2166136261u;
    for (unsigned char c : key) {
        h ^= static_cast<std::uint32_t>(c);
        h *= 16777619u;
    }
    // Keep canonical device pool IDs strictly in [1, 0xFFFFFFF0u], avoiding 0 and kDefaultHostRamMemPoolId.
    constexpr std::uint32_t kMaxDevicePoolId = 0xFFFFFFF0u;
    const std::uint32_t mapped = (h % kMaxDevicePoolId) + 1u;
    return mapped;
}

std::string normalize_stable_id_key(std::string_view raw) {
    return canonicalize_stable_device_id(raw);
}

std::uint32_t sat_add_u32_flag(std::uint32_t a, std::uint32_t b, bool & saturated) noexcept {
    if (b > (std::numeric_limits<std::uint32_t>::max() - a)) {
        saturated = true;
        return std::numeric_limits<std::uint32_t>::max();
    }
    return a + b;
}

std::string to_lower_copy(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

bool contains_ci(std::string_view haystack, std::string_view needle) {
    if (needle.empty()) {
        return true;
    }
    return to_lower_copy(haystack).find(to_lower_copy(needle)) != std::string::npos;
}

bool starts_with_ci(std::string_view s, std::string_view prefix) {
    if (s.size() < prefix.size()) {
        return false;
    }
    return to_lower_copy(s.substr(0, prefix.size())) == to_lower_copy(prefix);
}

bool is_backend_device_label(std::string_view s) {
    const std::string low = to_lower_copy(s);
    static constexpr std::string_view kPrefixes[] = {
        "rocm", "hip", "cuda", "vulkan", "mtl", "metal", "cpu", "host_mock"
    };
    for (const auto p : kPrefixes) {
        if (low.size() >= p.size() && low.compare(0, p.size(), p) == 0) {
            bool rest_digits = true;
            for (std::size_t i = p.size(); i < low.size(); ++i) {
                if (!std::isdigit(static_cast<unsigned char>(low[i]))) {
                    rest_digits = false;
                    break;
                }
            }
            if (rest_digits) {
                return true;
            }
        }
    }
    return false;
}

std::string strip_trailing_slashes(const std::string & path) {
    std::size_t end = path.size();
    while (end > 1u && path[end - 1u] == '/') {
        --end;
    }
    return path.substr(0u, end);
}

std::filesystem::path nearest_existing_path(const std::string & path) {
    if (path.empty()) {
        return {};
    }
    std::filesystem::path probe(strip_trailing_slashes(path));
    bool walked_up = false;
    while (!probe.empty()) {
        std::error_code sym_ec;
        const auto sym_st = std::filesystem::symlink_status(probe, sym_ec);
        if (sym_st.type() == std::filesystem::file_type::none) {
            // Permission error (EACCES) or symlink loop (ELOOP).
            return {};
        }
        if (sym_st.type() == std::filesystem::file_type::symlink) {
            std::error_code target_ec;
            if (!std::filesystem::exists(probe, target_ec) || target_ec) {
                // Dangling or cyclic symlink ancestor: never walk past it to a different parent device.
                return {};
            }
            if (walked_up) {
                std::error_code dir_ec;
                if (!std::filesystem::is_directory(probe, dir_ec) || dir_ec) {
                    return {};
                }
            }
            return probe;
        }
        if (sym_st.type() != std::filesystem::file_type::not_found) {
            // C++17 maps ENOTDIR on child paths to file_type::not_found; reject non-directory ancestors.
            if (walked_up && sym_st.type() != std::filesystem::file_type::directory) {
                return {};
            }
            return probe;
        }
        auto parent = probe.parent_path();
        if (parent == probe) {
            break;
        }
        probe = std::move(parent);
        walked_up = true;
    }
    return {};
}

// Conservative physical disk resolver aligned with kv_spill_arena.cpp:
// - Broken/cyclic symlinks (including trailing slashes or child paths under them), permission
//   errors, and missing model paths return "" (unknown).
// - Missing relative directories with no parent return "" (unknown) so callers fall back
//   to conservative same_physical_disk = true rather than guessing split-disk.
std::string resolve_storage_disk_id(const std::string & path, bool must_exist) {
    ErrnoGuard eg;
    if (path.empty()) {
        return {};
    }
    try {
        const std::string clean = strip_trailing_slashes(path);
        std::filesystem::path p(clean);
        std::error_code sym_ec;
        const auto sym_st = std::filesystem::symlink_status(p, sym_ec);
        if (sym_st.type() == std::filesystem::file_type::none) {
            return {};
        }
        if (sym_st.type() == std::filesystem::file_type::symlink) {
            std::error_code target_ec;
            if (!std::filesystem::exists(p, target_ec) || target_ec) {
                return {};
            }
            return resolve_physical_disk_id(clean);
        }
        if (sym_st.type() == std::filesystem::file_type::not_found) {
            if (must_exist) {
                return {};
            }
            if (p.is_relative() && p.parent_path().empty()) {
                return {};
            }
            const auto existing = nearest_existing_path(clean);
            if (existing.empty()) {
                return {};
            }
            return resolve_physical_disk_id(existing.string());
        }
        return resolve_physical_disk_id(clean);
    } catch (...) {
        return {};
    }
}

std::uint64_t query_host_ram_total_bytes() noexcept {
    ErrnoGuard eg;
#if defined(__APPLE__)
    std::uint64_t total_mem = 0;
    std::size_t len = sizeof(total_mem);
    if (::sysctlbyname("hw.memsize", &total_mem, &len, nullptr, 0) == 0) {
        return total_mem;
    }
    return 0;
#elif defined(__linux__)
    try {
        std::ifstream meminfo("/proc/meminfo");
        for (std::string line; std::getline(meminfo, line);) {
            std::istringstream row(line);
            std::string key;
            std::string value;
            if (row >> key >> value && key == "MemTotal:") {
                std::uint64_t kib = 0;
                const auto parsed = std::from_chars(value.data(), value.data() + value.size(), kib);
                if (parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size() &&
                    kib <= (std::numeric_limits<std::uint64_t>::max() / 1024ULL)) {
                    return kib * 1024ULL;
                }
                break;
            }
        }
    } catch (...) {
        return 0;
    }
    return 0;
#elif defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (::GlobalMemoryStatusEx(&st)) {
        return static_cast<std::uint64_t>(st.ullTotalPhys);
    }
    return 0;
#else
    return 0;
#endif
}

std::uint32_t probe_fs_block_size(const std::string & path) noexcept {
    ErrnoGuard eg;
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
    try {
        const auto existing = nearest_existing_path(path);
        if (existing.empty()) {
            return 4096u;
        }
        struct statvfs st{};
        if (::statvfs(existing.c_str(), &st) == 0 && st.f_bsize >= 512 &&
            st.f_bsize <= (1ULL << 20)) {
            return static_cast<std::uint32_t>(st.f_bsize);
        }
    } catch (...) {
        return 4096u;
    }
#else
    (void) path;
#endif
    return 4096u;
}

bool is_amd_rdna3_arch(std::string_view arch) {
    const std::string low = to_lower_copy(arch);
    return low.rfind("gfx11", 0) == 0;
}

bool is_amd_cdna_arch(std::string_view arch) {
    const std::string low = to_lower_copy(arch);
    return low.rfind("gfx908", 0) == 0 ||
           low.rfind("gfx90a", 0) == 0 ||
           low.rfind("gfx94", 0) == 0 ||
           low.rfind("gfx95", 0) == 0;
}

void fold_device_op_caps(DeviceOpCaps & acc, const DeviceOpCaps & rhs, bool & initialized) noexcept {
    if (!initialized) {
        acc.supports_fa_q8_0 = rhs.supports_fa_q8_0;
        acc.supports_fa_q4_0 = rhs.supports_fa_q4_0;
        acc.supports_fa_kv_rows = rhs.supports_fa_kv_rows;
        acc.supports_top_k_rows = rhs.supports_top_k_rows;
        acc.supports_fa_scan_mask_bias_indexed = rhs.supports_fa_scan_mask_bias_indexed;
        acc.supports_conv_2d_dw_direct = rhs.supports_conv_2d_dw_direct;
        acc.supports_bf16_mmid_down = rhs.supports_bf16_mmid_down;
        initialized = true;
    } else {
        acc.supports_fa_q8_0 = combine_tri_state_cap(acc.supports_fa_q8_0, rhs.supports_fa_q8_0);
        acc.supports_fa_q4_0 = combine_tri_state_cap(acc.supports_fa_q4_0, rhs.supports_fa_q4_0);
        acc.supports_fa_kv_rows = combine_tri_state_cap(acc.supports_fa_kv_rows, rhs.supports_fa_kv_rows);
        acc.supports_top_k_rows = combine_tri_state_cap(acc.supports_top_k_rows, rhs.supports_top_k_rows);
        acc.supports_fa_scan_mask_bias_indexed = combine_tri_state_cap(
            acc.supports_fa_scan_mask_bias_indexed, rhs.supports_fa_scan_mask_bias_indexed);
        acc.supports_conv_2d_dw_direct = combine_tri_state_cap(
            acc.supports_conv_2d_dw_direct, rhs.supports_conv_2d_dw_direct);
        acc.supports_bf16_mmid_down = combine_tri_state_cap(
            acc.supports_bf16_mmid_down, rhs.supports_bf16_mmid_down);
    }
}

void fold_expert_layout(ExpertLayout layer_layout,
                        ExpertLayout & first_layout,
                        bool & any_ungated,
                        bool & mixed_layouts) noexcept {
    if (layer_layout == ExpertLayout::none) {
        return;
    }
    if (first_layout == ExpertLayout::none) {
        first_layout = layer_layout;
    } else if (first_layout != layer_layout) {
        mixed_layouts = true;
    }
    if (layer_layout == ExpertLayout::ungated_2role) {
        any_ungated = true;
    }
}

} // namespace

const char * physical_topology_name(PhysicalTopology topology) noexcept {
    switch (topology) {
        case PhysicalTopology::DiscreteGpu:  return "discrete_gpu";
        case PhysicalTopology::StrongUmaGpu: return "strong_uma_gpu";
        case PhysicalTopology::WeakIgpu:     return "weak_igpu";
        case PhysicalTopology::CpuOnly:      return "cpu_only";
        case PhysicalTopology::Unknown:      return "unknown";
    }
    return "unknown";
}

PhysicalTopology from_device_topology_class(DeviceTopologyClass topology) noexcept {
    switch (topology) {
        case DeviceTopologyClass::discrete_gpu:   return PhysicalTopology::DiscreteGpu;
        case DeviceTopologyClass::strong_uma_gpu: return PhysicalTopology::StrongUmaGpu;
        case DeviceTopologyClass::weak_igpu:      return PhysicalTopology::WeakIgpu;
        case DeviceTopologyClass::cpu_only:       return PhysicalTopology::CpuOnly;
        case DeviceTopologyClass::unknown:        return PhysicalTopology::Unknown;
    }
    return PhysicalTopology::Unknown;
}

DeviceTopologyClass to_device_topology_class(PhysicalTopology topology) noexcept {
    switch (topology) {
        case PhysicalTopology::DiscreteGpu:  return DeviceTopologyClass::discrete_gpu;
        case PhysicalTopology::StrongUmaGpu: return DeviceTopologyClass::strong_uma_gpu;
        case PhysicalTopology::WeakIgpu:     return DeviceTopologyClass::weak_igpu;
        case PhysicalTopology::CpuOnly:      return DeviceTopologyClass::cpu_only;
        case PhysicalTopology::Unknown:      return DeviceTopologyClass::unknown;
    }
    return DeviceTopologyClass::unknown;
}

const char * policy_env_class_name(PolicyEnvClass cls) noexcept {
    switch (cls) {
        case PolicyEnvClass::TypeA:           return "type_a";
        case PolicyEnvClass::TypeB_StrongUMA: return "type_b_strong_uma";
        case PolicyEnvClass::TypeB_MobileUMA: return "type_b_mobile_uma";
        case PolicyEnvClass::TypeC:           return "type_c";
        case PolicyEnvClass::CpuFallback:     return "cpu_fallback";
    }
    return "cpu_fallback";
}

PolicyEnvClass derive_policy_env_class(EnvClass env_class, PhysicalTopology topology) noexcept {
    switch (env_class) {
        case EnvClass::type_a:
            return PolicyEnvClass::TypeA;
        case EnvClass::type_b:
            return (topology == PhysicalTopology::WeakIgpu)
                ? PolicyEnvClass::TypeB_MobileUMA
                : PolicyEnvClass::TypeB_StrongUMA;
        case EnvClass::type_c:
            return PolicyEnvClass::TypeC;
        case EnvClass::cpu_fallback:
            return PolicyEnvClass::CpuFallback;
    }
    return PolicyEnvClass::CpuFallback;
}

const char * tri_state_cap_name(TriStateCap cap) noexcept {
    switch (cap) {
        case TriStateCap::Unknown:     return "unknown";
        case TriStateCap::Unsupported: return "unsupported";
        case TriStateCap::Supported:   return "supported";
    }
    return "unknown";
}

TriStateCap combine_tri_state_cap(TriStateCap lhs, TriStateCap rhs) noexcept {
    if (lhs == TriStateCap::Unsupported || rhs == TriStateCap::Unsupported) {
        return TriStateCap::Unsupported;
    }
    if (lhs == TriStateCap::Supported && rhs == TriStateCap::Supported) {
        return TriStateCap::Supported;
    }
    return TriStateCap::Unknown;
}

const char * backend_kind_name(BackendKind kind) noexcept {
    switch (kind) {
        case BackendKind::Vulkan: return "vulkan";
        case BackendKind::Hip:    return "hip";
        case BackendKind::Cuda:   return "cuda";
        case BackendKind::Metal:  return "metal";
        case BackendKind::Cpu:    return "cpu";
    }
    return "cpu";
}

std::optional<BackendKind> try_backend_kind_from_preference(BackendPreference pref) noexcept {
    switch (pref) {
        case BackendPreference::vulkan:      return BackendKind::Vulkan;
        case BackendPreference::hip:         return BackendKind::Hip;
        case BackendPreference::cuda:        return BackendKind::Cuda;
        case BackendPreference::metal:       return BackendKind::Metal;
        case BackendPreference::cpu:         return BackendKind::Cpu;
        case BackendPreference::auto_select: return std::nullopt;
    }
    return std::nullopt;
}

std::optional<BackendKind> infer_backend_kind_from_name(std::string_view backend_name) noexcept {
    if (backend_name.empty()) {
        return std::nullopt;
    }
    try {
        if (contains_ci(backend_name, "vulkan")) {
            return BackendKind::Vulkan;
        }
        if (contains_ci(backend_name, "rocm") || contains_ci(backend_name, "hip")) {
            return BackendKind::Hip;
        }
        if (contains_ci(backend_name, "cuda")) {
            return BackendKind::Cuda;
        }
        if (starts_with_ci(backend_name, "mtl") || contains_ci(backend_name, "metal")) {
            return BackendKind::Metal;
        }
        if (starts_with_ci(backend_name, "cpu")) {
            return BackendKind::Cpu;
        }
    } catch (...) {
        return std::nullopt;
    }
    return std::nullopt;
}

BackendKind from_backend_preference(BackendPreference pref) noexcept {
    return try_backend_kind_from_preference(pref).value_or(BackendKind::Cpu);
}

BackendPreference to_backend_preference(BackendKind kind) noexcept {
    switch (kind) {
        case BackendKind::Vulkan: return BackendPreference::vulkan;
        case BackendKind::Hip:    return BackendPreference::hip;
        case BackendKind::Cuda:   return BackendPreference::cuda;
        case BackendKind::Metal:  return BackendPreference::metal;
        case BackendKind::Cpu:    return BackendPreference::cpu;
    }
    return BackendPreference::cpu;
}

const char * entrypoint_kind_name(EntrypointKind kind) noexcept {
    switch (kind) {
        case EntrypointKind::LlamaServer:            return "llama_server";
        case EntrypointKind::LlamaServerRouterChild: return "llama_server_router_child";
        case EntrypointKind::LlamaCli:               return "llama_cli";
        case EntrypointKind::DirectCApi:             return "direct_c_api";
        case EntrypointKind::ProbeTool:              return "probe_tool";
    }
    return "llama_server";
}

const char * sparsity_class_name(SparsityClass cls) noexcept {
    switch (cls) {
        case SparsityClass::Dense:     return "dense";
        case SparsityClass::MildMoe:   return "mild_moe";
        case SparsityClass::SparseMoe: return "sparse_moe";
    }
    return "dense";
}

SparsityClass classify_sparsity(bool is_moe, std::uint32_t n_expert) noexcept {
    if (!is_moe || n_expert == 0u) {
        return SparsityClass::Dense;
    }
    return (n_expert >= 32u) ? SparsityClass::SparseMoe : SparsityClass::MildMoe;
}

const char * weight_residency_tier_name(WeightResidencyTier tier) noexcept {
    switch (tier) {
        case WeightResidencyTier::CsAll:          return "cs_all";
        case WeightResidencyTier::CsPlusHs:       return "cs_plus_hs";
        case WeightResidencyTier::CsPlusHsPlusSs: return "cs_plus_hs_plus_ss";
    }
    return "cs_all";
}

const char * kv_residency_tier_name(KvResidencyTier tier) noexcept {
    switch (tier) {
        case KvResidencyTier::CsAll:          return "cs_all";
        case KvResidencyTier::CsPlusHs:       return "cs_plus_hs";
        case KvResidencyTier::CsPlusHsPlusSs: return "cs_plus_hs_plus_ss";
    }
    return "cs_all";
}

const char * attn_topology_name(AttnTopology topology) noexcept {
    switch (topology) {
        case AttnTopology::FullDense:          return "full_dense";
        case AttnTopology::HybridSwa:          return "hybrid_swa";
        case AttnTopology::HybridRecurrentSsm: return "hybrid_recurrent_ssm";
        case AttnTopology::NativeSparseQsa:    return "native_sparse_qsa";
        case AttnTopology::Mla:                return "mla";
    }
    return "full_dense";
}

const char * count_certainty_name(CountCertainty certainty) noexcept {
    switch (certainty) {
        case CountCertainty::Unknown:    return "unknown";
        case CountCertainty::MissingKey: return "missing_key";
        case CountCertainty::KnownZero:  return "known_zero";
        case CountCertainty::Determined: return "determined";
        case CountCertainty::Malformed:  return "malformed";
    }
    return "unknown";
}

const char * layer_role_name(LayerRole role) noexcept {
    switch (role) {
        case LayerRole::Trunk:      return "trunk";
        case LayerRole::NextNDraft: return "nextn_draft";
    }
    return "trunk";
}

const char * kv_storage_layout_name(KvStorageLayout layout) noexcept {
    switch (layout) {
        case KvStorageLayout::StandardKV:    return "standard_kv";
        case KvStorageLayout::KOnlyDeclared: return "k_only_declared";
        case KvStorageLayout::UnknownV:      return "unknown_v";
        case KvStorageLayout::CorruptShape:  return "corrupt_shape";
    }
    return "standard_kv";
}

const char * alloc_resource_role_name(AllocResourceRole role) noexcept {
    switch (role) {
        case AllocResourceRole::Unspecified: return "unspecified";
        case AllocResourceRole::Trunk:       return "trunk";
        case AllocResourceRole::Draft:       return "draft";
        case AllocResourceRole::Runtime:     return "runtime";
        case AllocResourceRole::Shared:      return "shared";
    }
    return "unspecified";
}

const char * alloc_resource_kind_name(AllocResourceKind kind) noexcept {
    switch (kind) {
        case AllocResourceKind::Unspecified:          return "unspecified";
        case AllocResourceKind::Weights:              return "weights";
        case AllocResourceKind::KvCache:              return "kv_cache";
        case AllocResourceKind::NonFullState:         return "non_full_state";
        case AllocResourceKind::GraphWorkspace:       return "graph_workspace";
        case AllocResourceKind::HostQuota:            return "host_quota";
        case AllocResourceKind::StreamingHostBacking: return "streaming_host_backing";
        case AllocResourceKind::Other:                return "other";
    }
    return "unspecified";
}

const char * alloc_root_scope_name(AllocRootScope scope) noexcept {
    switch (scope) {
        case AllocRootScope::Unspecified: return "unspecified";
        case AllocRootScope::ModelRoot:   return "model_root";
        case AllocRootScope::ContextRoot: return "context_root";
    }
    return "unspecified";
}

const char * alloc_accounting_kind_name(AllocAccountingKind kind) noexcept {
    switch (kind) {
        case AllocAccountingKind::ActualAllocated:          return "actual_allocated";
        case AllocAccountingKind::VirtualMapping:           return "virtual_mapping";
        case AllocAccountingKind::LazyWorkingSetEstimate:   return "lazy_working_set_estimate";
        case AllocAccountingKind::ObservedPhysicalResident: return "observed_physical_resident";
        case AllocAccountingKind::Unknown:                  return "unknown";
    }
    return "unknown";
}

const char * alloc_overlap_policy_name(AllocOverlapPolicy policy) noexcept {
    switch (policy) {
        case AllocOverlapPolicy::SharedReadOnly:   return "shared_read_only";
        case AllocOverlapPolicy::DisjointRequired: return "disjoint_required";
    }
    return "shared_read_only";
}

const char * receipt_verify_state_name(ReceiptVerifyState state) noexcept {
    switch (state) {
        case ReceiptVerifyState::NotApplicable: return "not_applicable";
        case ReceiptVerifyState::Unverified:    return "unverified";
        case ReceiptVerifyState::Supported:     return "supported";
        case ReceiptVerifyState::Unsupported:   return "unsupported";
    }
    return "unverified";
}

const char * receipt_reuse_kind_name(ReceiptReuseKind kind) noexcept {
    switch (kind) {
        case ReceiptReuseKind::FreshLoad:                return "fresh_load";
        case ReceiptReuseKind::SameSessionContextRetry:  return "same_session_context_retry";
        case ReceiptReuseKind::CrossSessionModelReuseG4: return "cross_session_model_reuse_g4";
        case ReceiptReuseKind::ModelReloadG5:            return "model_reload_g5";
    }
    return "fresh_load";
}

NormalizedContextDims normalize_context_dims(std::uint32_t n_ctx_req,
                                             std::uint32_t n_ctx_train,
                                             std::uint32_t n_seq_max,
                                             std::uint32_t n_batch_req,
                                             std::uint32_t n_ubatch_req,
                                             bool          kv_unified,
                                             bool          causal_attn) noexcept {
    auto pad256_u32 = [](std::uint32_t v) noexcept -> std::uint32_t {
        if (v == 0u) {
            return 0u;
        }
        const std::uint64_t p = ((static_cast<std::uint64_t>(v) + 255ULL) / 256ULL) * 256ULL;
        return static_cast<std::uint32_t>(
            std::min<std::uint64_t>(p, static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())));
    };

    NormalizedContextDims out{};
    const std::uint32_t seq = std::max<std::uint32_t>(1u, n_seq_max);
    const std::uint32_t raw_ctx =
        (n_ctx_req > 0u) ? n_ctx_req : ((n_ctx_train > 0u) ? n_ctx_train : 512u);

    // Exact parity with llama_context construction:
    //   cparams.n_batch  = cparams.causal_attn ? min(raw_ctx, params.n_batch) : params.n_batch
    //   cparams.n_ubatch = min(cparams.n_batch, params.n_ubatch == 0 ? cparams.n_batch : params.n_ubatch)
    const std::uint32_t eff_batch_req = (n_batch_req > 0u) ? n_batch_req : 2048u;
    const std::uint32_t n_batch = causal_attn ? std::min<std::uint32_t>(raw_ctx, eff_batch_req) : eff_batch_req;
    const std::uint32_t eff_ubatch_req = (n_ubatch_req > 0u)
        ? n_ubatch_req
        : ((n_batch_req == 0u) ? 512u : n_batch);
    const std::uint32_t n_ubatch = std::min<std::uint32_t>(n_batch, eff_ubatch_req);

    std::uint32_t n_ctx = pad256_u32(raw_ctx);
    std::uint32_t n_ctx_seq = n_ctx;
    std::uint32_t n_stream = 1u;
    if (!kv_unified) {
        n_ctx_seq = pad256_u32(n_ctx / seq);
        if (n_ctx_seq == 0u) {
            n_ctx_seq = 256u;
        }
        const std::uint64_t total_ctx =
            static_cast<std::uint64_t>(n_ctx_seq) * static_cast<std::uint64_t>(seq);
        n_ctx = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(total_ctx, static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())));
        n_stream = seq;
    }

    out.n_ctx = n_ctx;
    out.n_ctx_seq = n_ctx_seq;
    out.n_batch = n_batch;
    out.n_ubatch = n_ubatch;
    out.n_seq_max = seq;
    out.n_stream = n_stream;
    return out;
}

bool safe_ggml_row_size(ggml_type type, std::uint32_t ne0, std::uint64_t & out_bytes) noexcept {
    out_bytes = 0ULL;
    if (static_cast<int>(type) < 0 || type >= GGML_TYPE_COUNT) {
        return false;
    }
    const std::int64_t blck = ggml_blck_size(type);
    const std::size_t type_sz = ggml_type_size(type);
    if (blck <= 0 || type_sz == 0u) {
        return false;
    }
    if (ne0 == 0u) {
        return true;
    }
    const std::uint64_t blck_u64 = static_cast<std::uint64_t>(blck);
    if ((static_cast<std::uint64_t>(ne0) % blck_u64) != 0ULL) {
        return false;
    }
    const std::uint64_t n_blocks = static_cast<std::uint64_t>(ne0) / blck_u64;
    if (n_blocks > (std::numeric_limits<std::uint64_t>::max() / static_cast<std::uint64_t>(type_sz))) {
        return false;
    }
    out_bytes = n_blocks * static_cast<std::uint64_t>(type_sz);
    return true;
}

std::string compute_trunk_model_identity(std::string_view arch,
                                         std::uint32_t n_layer_physical,
                                         std::uint32_t n_layer_logical,
                                         std::uint32_t n_expert,
                                         std::uint32_t n_embd,
                                         std::uint32_t n_vocab) {
    std::ostringstream oss;
    oss << (arch.empty() ? std::string_view("unknown") : arch)
        << "|lp=" << n_layer_physical
        << "|ll=" << n_layer_logical
        << "|ne=" << n_expert
        << "|embd=" << n_embd
        << "|vocab=" << n_vocab;
    return oss.str();
}

std::string compute_expected_trunk_identity(const ExecutionFacts & facts) {
    return compute_trunk_model_identity(
        facts.gguf_arch_tag,
        facts.model.n_layer_physical,
        facts.model.n_layer_logical,
        facts.model.n_expert,
        facts.model.n_embd,
        facts.model.n_vocab);
}

std::uint32_t compute_iswa_swa_cell_count(std::uint32_t n_swa,
                                          std::uint32_t n_ctx_base,
                                          std::uint32_t n_seq_max,
                                          std::uint32_t n_ubatch,
                                          bool          unified,
                                          bool          swa_full) noexcept {
    if (swa_full) {
        return n_ctx_base;
    }
    const std::uint64_t seq_mult = unified ? std::max<std::uint64_t>(1ULL, n_seq_max) : 1ULL;
    const std::uint64_t window_term = sat_mul_u64(static_cast<std::uint64_t>(n_swa), seq_mult);
    const std::uint64_t raw = sat_add_u64(window_term, static_cast<std::uint64_t>(n_ubatch));
    const std::uint64_t clamped = std::min<std::uint64_t>(static_cast<std::uint64_t>(n_ctx_base), raw);
    const std::uint64_t padded = (clamped == 0ULL)
        ? 0ULL
        : sat_mul_u64((sat_add_u64(clamped, 255ULL) / 256ULL), 256ULL);
    return static_cast<std::uint32_t>(
        std::min<std::uint64_t>(padded, std::numeric_limits<std::uint32_t>::max()));
}

RecurrentLayerStateBreakdown compute_recurrent_layer_state_bytes(const RecurrentStateParams & params) noexcept {
    RecurrentLayerStateBreakdown out{};
    bool ov = false;
    const std::uint64_t mem_sz = std::max<std::uint64_t>(1ULL, params.mem_size);
    const bool replay = params.rs_replay && (params.n_rs_seq > 0u);
    const std::uint64_t n_pend = sat_add_u64_flag(static_cast<std::uint64_t>(params.n_rs_seq), 1ULL, ov);
    const std::uint64_t n_rows = sat_mul_u64_flag(
        mem_sz, replay ? 1ULL : n_pend, ov);
    const std::uint64_t eb_r = (params.elem_bytes_r > 0u) ? params.elem_bytes_r : 4ULL;
    const std::uint64_t eb_s = (params.elem_bytes_s > 0u) ? params.elem_bytes_s : 4ULL;

    if (params.n_embd_r > 0u) {
        const std::uint64_t conv_hist = (params.ssm_d_conv > 1u)
            ? static_cast<std::uint64_t>(params.ssm_d_conv - 1u)
            : 1ULL;
        const std::uint64_t n_ch = static_cast<std::uint64_t>(params.n_embd_r) / conv_hist;
        const std::uint64_t n_embd_r_eff = replay
            ? sat_mul_u64_flag(n_ch, sat_add_u64_flag(conv_hist, n_pend, ov), ov)
            : static_cast<std::uint64_t>(params.n_embd_r);
        out.conv_r_bytes = sat_mul_u64_flag(sat_mul_u64_flag(n_embd_r_eff, eb_r, ov), n_rows, ov);
    }

    if (params.n_embd_s > 0u) {
        out.state_s_bytes = sat_mul_u64_flag(
            sat_mul_u64_flag(static_cast<std::uint64_t>(params.n_embd_s), eb_s, ov), n_rows, ov);
    }

    if (replay) {
        const bool is_kda = (params.kda_head_dim != 0u);
        const std::uint64_t n_k = is_kda
            ? sat_mul_u64_flag(params.kda_head_dim, params.n_head, ov)
            : sat_mul_u64_flag(params.ssm_d_state, params.ssm_n_group, ov);
        const std::uint64_t n_v = is_kda ? n_k : static_cast<std::uint64_t>(params.ssm_d_inner);
        const std::uint64_t n_gb = is_kda ? n_k : static_cast<std::uint64_t>(params.ssm_dt_rank);
        out.replay_spk_bytes = sat_mul_u64_flag(sat_mul_u64_flag(sat_mul_u64_flag(n_k, n_pend, ov), eb_s, ov), mem_sz, ov);
        out.replay_spv_bytes = sat_mul_u64_flag(sat_mul_u64_flag(sat_mul_u64_flag(n_v, n_pend, ov), eb_s, ov), mem_sz, ov);
        out.replay_spgb_bytes = sat_mul_u64_flag(
            sat_mul_u64_flag(sat_mul_u64_flag(n_gb, sat_mul_u64_flag(2ULL, n_pend, ov), ov), eb_s, ov), mem_sz, ov);
    }

    if (params.has_ple && params.ple_conv_state > 0u) {
        const std::uint64_t n_win_p = (params.ple_conv_kernel > 1u && params.ple_ngram_size > 0u)
            ? sat_mul_u64_flag(static_cast<std::uint64_t>(params.ple_conv_kernel - 1u), params.ple_ngram_size, ov)
            : 1ULL;
        const std::uint64_t n_embd_p = replay
            ? sat_mul_u64_flag(static_cast<std::uint64_t>(params.ple_conv_state) / n_win_p,
                               sat_add_u64_flag(n_win_p, n_pend, ov), ov)
            : static_cast<std::uint64_t>(params.ple_conv_state);
        out.ple_history_bytes = sat_mul_u64_flag(sat_mul_u64_flag(n_embd_p, eb_r, ov), n_rows, ov);
    }

    out.overflow = ov;
    return out;
}

ExtCaps sample_compile_time_ext_caps() noexcept {
    const auto & k = ppr::ggml_ext::kCaps;
    const auto & abi = ppr::ggml_ext::kAbiVersions;
    ExtCaps out{};
    out.common_sched = k.common_sched;
    out.hip_async_h2d = k.hip_async_h2d;
    out.cuda_async_h2d = k.cuda_async_h2d;
    out.vulkan_async_h2d = k.vulkan_async_h2d;
    out.vulkan_adreno_q4k = k.vulkan_adreno_q4k;
    out.vulkan_fused_ops = k.vulkan_inkling2_fusion;
    out.vulkan_kv_quant_warm = k.vulkan_kv_quant_warm;
    out.vulkan_mmid_small_batch = k.vulkan_mmid_small_batch;
    out.hip_kv_quant_warm = k.hip_kv_quant_warm;
    out.cuda_kv_quant_warm = k.cuda_kv_quant_warm;
    out.hip_fattn_kv_rows = k.hip_fattn_kv_rows;
    out.hip_fattn_bias_scan_mask = k.hip_fattn_bias_scan_mask;
    out.hip_rdna3_mmvq = k.hip_rdna3_mmvq;
    out.metal_top_k_rows = k.metal_top_k_rows;

    out.common_sched_abi = abi.common_sched;
    out.hip_async_h2d_abi = abi.hip_async_h2d;
    out.cuda_async_h2d_abi = abi.cuda_async_h2d;
    out.vulkan_async_h2d_abi = abi.vulkan_async_h2d;
    out.vulkan_adreno_q4k_abi = abi.vulkan_adreno_q4k;
    out.vulkan_fused_ops_abi = abi.vulkan_inkling2_fusion;
    out.vulkan_kv_quant_warm_abi = abi.vulkan_kv_quant_warm;
    out.vulkan_mmid_small_batch_abi = abi.vulkan_mmid_small_batch;
    out.hip_kv_quant_warm_abi = abi.hip_kv_quant_warm;
    out.cuda_kv_quant_warm_abi = abi.cuda_kv_quant_warm;
    out.hip_fattn_kv_rows_abi = abi.hip_fattn_kv_rows;
    out.hip_fattn_bias_scan_mask_abi = abi.hip_fattn_bias_scan_mask;
    out.hip_rdna3_mmvq_abi = abi.hip_rdna3_mmvq;
    out.metal_top_k_rows_abi = abi.metal_top_k_rows;
    return out;
}

std::string make_op_shape_key(std::uint32_t head_dim_k,
                              std::uint32_t head_dim_v,
                              std::uint32_t n_head_kv) {
    std::ostringstream oss;
    oss << "k" << head_dim_k << "_v" << head_dim_v << "_h" << n_head_kv;
    return oss.str();
}

std::string make_op_shape_key(std::uint32_t head_dim_k,
                              std::uint32_t head_dim_v,
                              std::uint32_t n_head,
                              std::uint32_t n_head_kv,
                              bool has_sinks,
                              std::uint32_t n_q) {
    std::ostringstream oss;
    oss << "k" << head_dim_k
        << "_v" << head_dim_v
        << "_q" << n_head
        << "_kv" << n_head_kv
        << "_s" << (has_sinks ? 1u : 0u)
        << "_nq" << n_q;
    return oss.str();
}

DeviceOpCaps aggregate_device_op_caps(std::int32_t device_idx,
                                      const std::vector<DeviceOpCaps> & per_shape_caps) {
    DeviceOpCaps agg{};
    agg.device_idx = device_idx;
    agg.shape_key = "all_relevant_layers";

    bool any_match = false;
    for (const auto & item : per_shape_caps) {
        if (item.device_idx != device_idx) {
            continue;
        }
        fold_device_op_caps(agg, item, any_match);
    }
    return agg;
}

DeviceOpCaps aggregate_device_op_caps(std::int32_t device_idx,
                                      const std::vector<DeviceOpCaps> & per_shape_caps,
                                      const std::vector<std::string> & required_shape_keys) {
    DeviceOpCaps agg{};
    agg.device_idx = device_idx;
    agg.shape_key = "all_relevant_layers";

    if (required_shape_keys.empty()) {
        return agg;
    }

    std::map<std::string, DeviceOpCaps> folded_by_shape;
    std::map<std::string, bool> folded_init;
    for (const auto & item : per_shape_caps) {
        if (item.device_idx != device_idx) {
            continue;
        }
        auto & dst = folded_by_shape[item.shape_key];
        bool & init = folded_init[item.shape_key];
        fold_device_op_caps(dst, item, init);
    }

    std::set<std::string> unique_required(required_shape_keys.begin(), required_shape_keys.end());
    bool agg_init = false;
    const DeviceOpCaps unknown_entry{};
    for (const auto & req_key : unique_required) {
        const auto it = folded_by_shape.find(req_key);
        if (it == folded_by_shape.end()) {
            // Missing required shape injects Unknown so partial coverage can never yield Supported.
            fold_device_op_caps(agg, unknown_entry, agg_init);
        } else {
            fold_device_op_caps(agg, it->second, agg_init);
        }
    }
    return agg;
}

std::uint64_t quant_type_dense_bit(ggml_type type) noexcept {
    // Explicit dense bit allocation for all valid ggml_type enumerators (bits 0..36 < 63).
    // GGML_TYPE_COUNT is a sentinel for absent roles and maps to 0.
    // Bit 63 (kUnknownQuantTypeBit) is strictly reserved for unknown/out-of-range values.
    constexpr unsigned kMaxDenseIndex = 36u;
    static_assert(kMaxDenseIndex < 63u, "dense quant bit table must stay strictly below bit 63");

    switch (type) {
        case GGML_TYPE_F32:     return 1ULL << 0u;
        case GGML_TYPE_F16:     return 1ULL << 1u;
        case GGML_TYPE_Q4_0:    return 1ULL << 2u;
        case GGML_TYPE_Q4_1:    return 1ULL << 3u;
        case GGML_TYPE_Q5_0:    return 1ULL << 4u;
        case GGML_TYPE_Q5_1:    return 1ULL << 5u;
        case GGML_TYPE_Q8_0:    return 1ULL << 6u;
        case GGML_TYPE_Q8_1:    return 1ULL << 7u;
        case GGML_TYPE_Q2_K:    return 1ULL << 8u;
        case GGML_TYPE_Q3_K:    return 1ULL << 9u;
        case GGML_TYPE_Q4_K:    return 1ULL << 10u;
        case GGML_TYPE_Q5_K:    return 1ULL << 11u;
        case GGML_TYPE_Q6_K:    return 1ULL << 12u;
        case GGML_TYPE_Q8_K:    return 1ULL << 13u;
        case GGML_TYPE_IQ2_XXS: return 1ULL << 14u;
        case GGML_TYPE_IQ2_XS:  return 1ULL << 15u;
        case GGML_TYPE_IQ3_XXS: return 1ULL << 16u;
        case GGML_TYPE_IQ1_S:   return 1ULL << 17u;
        case GGML_TYPE_IQ4_NL:  return 1ULL << 18u;
        case GGML_TYPE_IQ3_S:   return 1ULL << 19u;
        case GGML_TYPE_IQ2_S:   return 1ULL << 20u;
        case GGML_TYPE_IQ4_XS:  return 1ULL << 21u;
        case GGML_TYPE_I8:      return 1ULL << 22u;
        case GGML_TYPE_I16:     return 1ULL << 23u;
        case GGML_TYPE_I32:     return 1ULL << 24u;
        case GGML_TYPE_I64:     return 1ULL << 25u;
        case GGML_TYPE_F64:     return 1ULL << 26u;
        case GGML_TYPE_IQ1_M:   return 1ULL << 27u;
        case GGML_TYPE_BF16:    return 1ULL << 28u;
        case GGML_TYPE_TQ1_0:   return 1ULL << 29u;
        case GGML_TYPE_TQ2_0:   return 1ULL << 30u;
        case GGML_TYPE_MXFP4:   return 1ULL << 31u;
        case GGML_TYPE_NVFP4:   return 1ULL << 32u;
        case GGML_TYPE_Q1_0:    return 1ULL << 33u;
        case GGML_TYPE_Q2_0:    return 1ULL << 34u;
        case GGML_TYPE_F8_E4M3: return 1ULL << 35u;
        case GGML_TYPE_PTQ1_0:  return 1ULL << 36u;
        case GGML_TYPE_COUNT:   return 0ULL;
        default:                return kUnknownQuantTypeBit;
    }
}

bool quant_mask_contains(std::uint64_t mask, ggml_type type) noexcept {
    const std::uint64_t bit = quant_type_dense_bit(type);
    return bit != 0ULL && ((mask & bit) != 0ULL);
}

std::uint32_t compute_kv_row_align_gcd(const std::vector<KvLayerGeometry> & geoms) noexcept {
    std::uint32_t acc = 0u;
    for (const auto & g : geoms) {
        if (g.n_embd_k_gqa == 0u && g.n_embd_v_gqa == 0u) {
            continue; // Match kv_budget_broker.cpp: skip empty/non-KV layers
        }
        if (g.n_embd_k_gqa == 0u) {
            return 0u; // Reject {0, V>0}
        }
        acc = (acc == 0u) ? g.n_embd_k_gqa : std::gcd(acc, g.n_embd_k_gqa);
        if (g.n_embd_v_gqa > 0u) {
            acc = std::gcd(acc, g.n_embd_v_gqa);
        }
    }
    return acc;
}

void populate_kv_geometry_from_heads(const std::vector<std::uint32_t> & kv_heads,
                                     std::uint32_t head_dim_k,
                                     std::uint32_t head_dim_v,
                                     ModelTraits & out) {
    out.kv_head_dim_k = head_dim_k;
    out.kv_head_dim_v = head_dim_v;
    out.n_layer_kv_full = 0u;
    out.n_layer_kv_swa = 0u;
    out.n_layer_recurrent = 0u;
    out.kv_row_elements_k = 0u;
    out.kv_row_elements_v = 0u;
    out.kv_max_row_elements_v = 0u;
    out.kv_v_transposed = false;
    out.kv_row_align_gcd = 0u;
    out.kv_geometry_valid = false;
    out.kv_geometry_from_engine = false;

    if (kv_heads.empty() || head_dim_k == 0u) {
        return;
    }

    std::vector<KvLayerGeometry> geoms;
    geoms.reserve(kv_heads.size());
    std::uint32_t max_row_k = 0u;
    std::uint32_t max_row_v = 0u;
    std::uint32_t kv_layers = 0u;
    bool overflow = false;

    for (const std::uint32_t h : kv_heads) {
        if (h == 0u) {
            continue;
        }
        const std::uint64_t rk64 =
            static_cast<std::uint64_t>(h) * static_cast<std::uint64_t>(head_dim_k);
        const std::uint64_t rv64 =
            static_cast<std::uint64_t>(h) * static_cast<std::uint64_t>(head_dim_v);
        if (rk64 == 0ULL ||
            rk64 > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) ||
            rv64 > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
            overflow = true;
            break;
        }
        ++kv_layers;
        const auto rk = static_cast<std::uint32_t>(rk64);
        const auto rv = static_cast<std::uint32_t>(rv64);
        max_row_k = std::max(max_row_k, rk);
        max_row_v = std::max(max_row_v, rv);
        geoms.push_back(KvLayerGeometry{rk, rv});
    }

    if (overflow || geoms.empty()) {
        out.kv_full_layers_certainty = overflow
            ? CountCertainty::Malformed
            : (kv_heads.empty() ? CountCertainty::Unknown : CountCertainty::KnownZero);
        return;
    }

    const std::uint32_t gcd = compute_kv_row_align_gcd(geoms);
    out.n_layer_kv_full = kv_layers;
    out.kv_row_elements_k = max_row_k;
    out.kv_row_elements_v = max_row_v;
    out.kv_max_row_elements_v = max_row_v;
    out.kv_row_align_gcd = gcd;
    out.kv_geometry_valid = (gcd > 0u);
    out.kv_full_layers_certainty = (kv_layers > 0u) ? CountCertainty::Determined : CountCertainty::KnownZero;
}

std::uint64_t compute_os_safety_reserve_bytes(std::uint64_t avail_bytes,
                                              bool desktop_active,
                                              std::uint64_t fixed_overhead_bytes) noexcept {
    if (avail_bytes == 0ULL) {
        return 0ULL;
    }
    const std::uint64_t min_reserve = std::min<std::uint64_t>(
        desktop_active ? (4ULL * kFactsGiB) : (2ULL * kFactsGiB),
        avail_bytes / 4ULL);
    const std::uint64_t frac_reserve = avail_bytes / 7ULL;
    const std::uint64_t base_reserve = std::max(min_reserve, frac_reserve);
    return sat_add_u64(base_reserve, fixed_overhead_bytes);
}

PoolAccountingSummary account_alloc_views_by_pool(const std::vector<AllocViewTag> & views) {
    PoolAccountingSummary summary{};

    // Portable 128-bit unsigned endpoints keep interval union exact even for overflowing
    // [offset, offset + size) spans (> UINT64_MAX), while still flagging has_invalid_interval_overflow.
    struct U128 {
        std::uint64_t hi = 0;
        std::uint64_t lo = 0;
    };
    auto u128_lt = [](U128 a, U128 b) noexcept -> bool {
        return (a.hi != b.hi) ? (a.hi < b.hi) : (a.lo < b.lo);
    };
    auto u128_le = [&](U128 a, U128 b) noexcept -> bool {
        return !u128_lt(b, a);
    };
    auto u128_add_u64 = [](std::uint64_t a, std::uint64_t b) noexcept -> U128 {
        const std::uint64_t lo = a + b;
        const std::uint64_t carry = (lo < a) ? 1ULL : 0ULL;
        return U128{carry, lo};
    };
    auto u128_diff_sat_u64 = [](U128 b, U128 a, bool & saturated) noexcept -> std::uint64_t {
        const std::uint64_t borrow = (b.lo < a.lo) ? 1ULL : 0ULL;
        const std::uint64_t lo = b.lo - a.lo;
        const std::uint64_t hi = b.hi - a.hi - borrow;
        if (hi > 0ULL) {
            saturated = true;
            return std::numeric_limits<std::uint64_t>::max();
        }
        return lo;
    };

    struct Interval {
        U128 begin{};
        U128 end{};
    };
    struct AllocGroup {
        std::vector<Interval> intervals;
        std::uint32_t view_count = 0;
        std::uint64_t max_real_size_bytes = 0;
        std::uint64_t first_nonzero_real_size_bytes = 0;
        bool all_reflected_in_baseline = true;
        AllocRootScope resolved_scope = AllocRootScope::Unspecified;
        bool requires_disjoint = false;
        std::uint64_t first_nonzero_generation = 0;
        std::uint64_t first_nonzero_owner_id = 0;
    };
    struct PoolState {
        std::map<std::uint64_t, AllocGroup> keyed_allocs;
        std::uint64_t untracked_bytes = 0;
        std::uint64_t untracked_view_bytes = 0;
        std::uint64_t untracked_new_bytes = 0;
        std::uint64_t untracked_reflected_bytes = 0;
        std::uint64_t untracked_model_root_bytes = 0;
        std::uint64_t untracked_context_root_bytes = 0;
        std::uint64_t untracked_unspec_root_bytes = 0;
        std::uint32_t untracked_count = 0;
        std::uint64_t gross_bytes = 0;
        std::uint32_t total_views = 0;
    };

    std::map<std::uint32_t, PoolState> pools;
    std::map<std::uint64_t, std::uint32_t> alloc_id_to_pool;

    for (const auto & v : views) {
        auto & ps = pools[v.mem_pool_id];
        ps.gross_bytes = sat_add_u64_flag(ps.gross_bytes, v.view_size_bytes, summary.has_total_bytes_saturated);
        ps.total_views = sat_add_u32_flag(ps.total_views, 1u, summary.has_counter_saturated);

        const bool interval_overflow =
            (v.view_size_bytes > 0ULL) &&
            (v.view_offset_bytes > (std::numeric_limits<std::uint64_t>::max() - v.view_size_bytes));
        if (interval_overflow) {
            summary.has_invalid_interval_overflow = true;
        }
        if (v.alloc_real_size_bytes > 0ULL && v.view_size_bytes > 0ULL) {
            const U128 view_end = u128_add_u64(v.view_offset_bytes, v.view_size_bytes);
            if (u128_lt(U128{0ULL, v.alloc_real_size_bytes}, view_end)) {
                summary.has_view_exceeds_alloc_real_size = true;
            }
        }
        if (v.root_alignment_bytes > 0ULL) {
            const bool is_pow2 = ((v.root_alignment_bytes & (v.root_alignment_bytes - 1ULL)) == 0ULL);
            if (!is_pow2 || (v.view_offset_bytes % v.root_alignment_bytes) != 0ULL) {
                summary.has_alignment_violation = true;
            }
        }
        if (v.expected_root_generation > 0ULL &&
            (v.root_generation == 0ULL || v.expected_root_generation != v.root_generation)) {
            summary.has_root_generation_conflict = true;
        }

        if (v.alloc_id == 0ULL) {
            const std::uint64_t root_sz = std::max(v.view_size_bytes, v.alloc_real_size_bytes);
            if (root_sz > 0ULL) {
                summary.has_untracked_alloc_id = true;
                ps.untracked_bytes = sat_add_u64_flag(
                    ps.untracked_bytes, root_sz, summary.has_total_bytes_saturated);
                ps.untracked_view_bytes = sat_add_u64_flag(
                    ps.untracked_view_bytes, v.view_size_bytes, summary.has_total_bytes_saturated);
                if (v.reflected_in_baseline) {
                    ps.untracked_reflected_bytes = sat_add_u64_flag(
                        ps.untracked_reflected_bytes, root_sz, summary.has_total_bytes_saturated);
                } else {
                    ps.untracked_new_bytes = sat_add_u64_flag(
                        ps.untracked_new_bytes, root_sz, summary.has_total_bytes_saturated);
                }
                if (v.root_scope == AllocRootScope::ModelRoot) {
                    ps.untracked_model_root_bytes = sat_add_u64_flag(
                        ps.untracked_model_root_bytes, root_sz, summary.has_total_bytes_saturated);
                } else if (v.root_scope == AllocRootScope::ContextRoot) {
                    ps.untracked_context_root_bytes = sat_add_u64_flag(
                        ps.untracked_context_root_bytes, root_sz, summary.has_total_bytes_saturated);
                } else {
                    ps.untracked_unspec_root_bytes = sat_add_u64_flag(
                        ps.untracked_unspec_root_bytes, root_sz, summary.has_total_bytes_saturated);
                }
                ps.untracked_count = sat_add_u32_flag(ps.untracked_count, 1u, summary.has_counter_saturated);
            }
            continue;
        }

        const auto [it, inserted] = alloc_id_to_pool.emplace(v.alloc_id, v.mem_pool_id);
        if (!inserted && it->second != v.mem_pool_id) {
            summary.cross_pool_alloc_id_conflict = true;
        }

        auto & grp = ps.keyed_allocs[v.alloc_id];
        grp.view_count = sat_add_u32_flag(grp.view_count, 1u, summary.has_counter_saturated);
        if (!v.reflected_in_baseline) {
            grp.all_reflected_in_baseline = false;
        }
        if (v.root_scope != AllocRootScope::Unspecified) {
            if (grp.resolved_scope == AllocRootScope::Unspecified) {
                grp.resolved_scope = v.root_scope;
            } else if (grp.resolved_scope != v.root_scope) {
                summary.has_root_scope_conflict = true;
            }
        }
        if (v.overlap_policy == AllocOverlapPolicy::DisjointRequired) {
            grp.requires_disjoint = true;
        }
        if (v.root_generation > 0ULL) {
            if (grp.first_nonzero_generation == 0ULL) {
                grp.first_nonzero_generation = v.root_generation;
            } else if (grp.first_nonzero_generation != v.root_generation) {
                summary.has_root_generation_conflict = true;
            }
        }
        if (v.root_owner_id > 0ULL) {
            if (grp.first_nonzero_owner_id == 0ULL) {
                grp.first_nonzero_owner_id = v.root_owner_id;
            } else if (grp.first_nonzero_owner_id != v.root_owner_id) {
                summary.has_root_owner_conflict = true;
            }
        }
        if (v.alloc_real_size_bytes > 0ULL) {
            if (grp.first_nonzero_real_size_bytes == 0ULL) {
                grp.first_nonzero_real_size_bytes = v.alloc_real_size_bytes;
            } else if (grp.first_nonzero_real_size_bytes != v.alloc_real_size_bytes) {
                summary.has_alloc_real_size_conflict = true;
            }
            grp.max_real_size_bytes = std::max(grp.max_real_size_bytes, v.alloc_real_size_bytes);
        }
        if (v.view_size_bytes > 0ULL) {
            const U128 begin{0ULL, v.view_offset_bytes};
            const U128 end = u128_add_u64(v.view_offset_bytes, v.view_size_bytes);
            grp.intervals.push_back(Interval{begin, end});
        }
    }

    summary.per_pool.reserve(pools.size());
    for (auto & [pool_id, ps] : pools) {
        PoolAllocBreakdown b{};
        b.mem_pool_id = pool_id;
        b.gross_view_bytes = ps.gross_bytes;
        b.total_view_count = ps.total_views;
        b.unique_physical_bytes = ps.untracked_bytes;
        b.covered_view_union_bytes = ps.untracked_view_bytes;
        b.incremental_new_bytes = ps.untracked_new_bytes;
        b.reflected_baseline_bytes = ps.untracked_reflected_bytes;
        b.model_root_physical_bytes = ps.untracked_model_root_bytes;
        b.context_root_physical_bytes = ps.untracked_context_root_bytes;
        b.unspecified_root_physical_bytes = ps.untracked_unspec_root_bytes;
        b.unique_alloc_count = ps.untracked_count;

        for (auto & [alloc_id, grp] : ps.keyed_allocs) {
            (void) alloc_id;
            b.unique_alloc_count = sat_add_u32_flag(b.unique_alloc_count, 1u, summary.has_counter_saturated);
            if (grp.view_count > 1u) {
                b.shared_view_count = sat_add_u32_flag(
                    b.shared_view_count, grp.view_count - 1u, summary.has_counter_saturated);
            }

            std::uint64_t union_bytes = 0ULL;
            if (!grp.intervals.empty()) {
                std::sort(grp.intervals.begin(), grp.intervals.end(),
                          [&](const Interval & a, const Interval & b_iv) {
                              if (a.begin.hi != b_iv.begin.hi || a.begin.lo != b_iv.begin.lo) {
                                  return u128_lt(a.begin, b_iv.begin);
                              }
                              return u128_lt(a.end, b_iv.end);
                          });
                U128 cur_begin = grp.intervals[0].begin;
                U128 cur_end = grp.intervals[0].end;
                for (std::size_t i = 1; i < grp.intervals.size(); ++i) {
                    if (grp.requires_disjoint && u128_lt(grp.intervals[i].begin, cur_end)) {
                        summary.has_illegal_overlap = true;
                    }
                    if (u128_le(grp.intervals[i].begin, cur_end)) {
                        if (u128_lt(cur_end, grp.intervals[i].end)) {
                            cur_end = grp.intervals[i].end;
                        }
                    } else {
                        const std::uint64_t seg =
                            u128_diff_sat_u64(cur_end, cur_begin, summary.has_total_bytes_saturated);
                        union_bytes = sat_add_u64_flag(union_bytes, seg, summary.has_total_bytes_saturated);
                        cur_begin = grp.intervals[i].begin;
                        cur_end = grp.intervals[i].end;
                    }
                }
                const std::uint64_t last_seg =
                    u128_diff_sat_u64(cur_end, cur_begin, summary.has_total_bytes_saturated);
                union_bytes = sat_add_u64_flag(union_bytes, last_seg, summary.has_total_bytes_saturated);
            }
            // Bill the backing allocation root at max(alloc_real_size_bytes, view_interval_union)
            // so partial sub-views never under-bill an allocation root.
            const std::uint64_t root_bytes = std::max(union_bytes, grp.max_real_size_bytes);
            b.covered_view_union_bytes = sat_add_u64_flag(
                b.covered_view_union_bytes, union_bytes, summary.has_total_bytes_saturated);
            b.unique_physical_bytes = sat_add_u64_flag(
                b.unique_physical_bytes, root_bytes, summary.has_total_bytes_saturated);
            if (grp.resolved_scope == AllocRootScope::ModelRoot) {
                b.model_root_physical_bytes = sat_add_u64_flag(
                    b.model_root_physical_bytes, root_bytes, summary.has_total_bytes_saturated);
            } else if (grp.resolved_scope == AllocRootScope::ContextRoot) {
                b.context_root_physical_bytes = sat_add_u64_flag(
                    b.context_root_physical_bytes, root_bytes, summary.has_total_bytes_saturated);
            } else {
                b.unspecified_root_physical_bytes = sat_add_u64_flag(
                    b.unspecified_root_physical_bytes, root_bytes, summary.has_total_bytes_saturated);
            }
            if (grp.all_reflected_in_baseline && grp.view_count > 0u) {
                b.reflected_baseline_bytes = sat_add_u64_flag(
                    b.reflected_baseline_bytes, root_bytes, summary.has_total_bytes_saturated);
            } else {
                b.incremental_new_bytes = sat_add_u64_flag(
                    b.incremental_new_bytes, root_bytes, summary.has_total_bytes_saturated);
            }
        }

        summary.total_unique_physical_bytes = sat_add_u64_flag(
            summary.total_unique_physical_bytes, b.unique_physical_bytes, summary.has_total_bytes_saturated);
        summary.total_gross_view_bytes = sat_add_u64_flag(
            summary.total_gross_view_bytes, b.gross_view_bytes, summary.has_total_bytes_saturated);
        summary.per_pool.push_back(b);
    }
    return summary;
}

PoolReservationLedger::PoolReservationLedger() : state_(std::make_shared<State>()) {}
PoolReservationLedger::~PoolReservationLedger() = default;

std::uint64_t PoolReservationLedger::reserve(std::uint32_t mem_pool_id,
                                             std::uint64_t bytes,
                                             std::uint64_t pool_cap_bytes,
                                             std::uint64_t session_id,
                                             std::string label,
                                             std::uint64_t already_allocated_new_bytes,
                                             std::uint64_t sample_epoch,
                                             std::uint32_t attempt_id) {
    // Never authorize unbounded or unknown-cap reservations.
    if (!state_ || pool_cap_bytes == 0ULL ||
        pool_cap_bytes == std::numeric_limits<std::uint64_t>::max() ||
        bytes == std::numeric_limits<std::uint64_t>::max()) {
        return 0ULL;
    }
    std::lock_guard<std::mutex> lk(state_->mu);
    // Reject all new reservations while the pool is paused (watermark drop / hotplug recovery).
    if (state_->paused_pools.find(mem_pool_id) != state_->paused_pools.end()) {
        return 0ULL;
    }
    std::uint64_t active_uncommitted = 0ULL;
    std::uint64_t same_baseline_realized = 0ULL;
    for (const auto & e : state_->entries) {
        if (e.mem_pool_id != mem_pool_id) {
            continue;
        }
        const std::uint64_t rem = sat_sub_u64(e.reserved_bytes, e.fulfilled_bytes);
        if (rem > std::numeric_limits<std::uint64_t>::max() - active_uncommitted) {
            return 0ULL;
        }
        active_uncommitted += rem;

        // Realized allocations committed on the same or newer baseline epoch are not yet
        // reflected in a caller sampling at sample_epoch and MUST continue consuming budget.
        const bool same_or_unknown_epoch =
            (sample_epoch == 0ULL || e.sample_epoch == 0ULL || e.sample_epoch >= sample_epoch);
        if (same_or_unknown_epoch && e.realized_bytes > 0ULL) {
            if (e.realized_bytes > std::numeric_limits<std::uint64_t>::max() - same_baseline_realized) {
                return 0ULL;
            }
            same_baseline_realized += e.realized_bytes;
        }
    }
    if (same_baseline_realized > std::numeric_limits<std::uint64_t>::max() - active_uncommitted) {
        return 0ULL;
    }
    const std::uint64_t ledger_held = active_uncommitted + same_baseline_realized;
    if (already_allocated_new_bytes > std::numeric_limits<std::uint64_t>::max() - ledger_held) {
        return 0ULL;
    }
    const std::uint64_t cur_committed = ledger_held + already_allocated_new_bytes;
    if (bytes > std::numeric_limits<std::uint64_t>::max() - cur_committed ||
        cur_committed + bytes > pool_cap_bytes) {
        return 0ULL;
    }
    const std::uint64_t rid = state_->next_id++;
    Entry e{};
    e.reservation_id = rid;
    e.mem_pool_id = mem_pool_id;
    e.session_id = session_id;
    e.reserved_bytes = bytes;
    e.fulfilled_bytes = 0ULL;
    e.realized_bytes = 0ULL;
    e.sample_epoch = sample_epoch;
    e.attempt_id = attempt_id;
    e.committed = false;
    e.label = std::move(label);
    state_->entries.push_back(std::move(e));
    return rid;
}

bool PoolReservationLedger::can_reserve_readonly(std::uint32_t mem_pool_id,
                                                 std::uint64_t bytes,
                                                 std::uint64_t pool_cap_bytes,
                                                 std::uint64_t already_allocated_new_bytes,
                                                 std::uint64_t sample_epoch) const {
    if (!state_ || pool_cap_bytes == 0ULL ||
        pool_cap_bytes == std::numeric_limits<std::uint64_t>::max() ||
        bytes == std::numeric_limits<std::uint64_t>::max()) {
        return false;
    }
    std::lock_guard<std::mutex> lk(state_->mu);
    if (state_->paused_pools.find(mem_pool_id) != state_->paused_pools.end()) {
        return false;
    }
    std::uint64_t active_uncommitted = 0ULL;
    std::uint64_t same_baseline_realized = 0ULL;
    for (const auto & e : state_->entries) {
        if (e.mem_pool_id != mem_pool_id) {
            continue;
        }
        const std::uint64_t rem = sat_sub_u64(e.reserved_bytes, e.fulfilled_bytes);
        if (rem > std::numeric_limits<std::uint64_t>::max() - active_uncommitted) {
            return false;
        }
        active_uncommitted += rem;
        const bool same_or_unknown_epoch =
            (sample_epoch == 0ULL || e.sample_epoch == 0ULL || e.sample_epoch >= sample_epoch);
        if (same_or_unknown_epoch && e.realized_bytes > 0ULL) {
            if (e.realized_bytes > std::numeric_limits<std::uint64_t>::max() - same_baseline_realized) {
                return false;
            }
            same_baseline_realized += e.realized_bytes;
        }
    }
    if (same_baseline_realized > std::numeric_limits<std::uint64_t>::max() - active_uncommitted) {
        return false;
    }
    const std::uint64_t ledger_held = active_uncommitted + same_baseline_realized;
    if (already_allocated_new_bytes > std::numeric_limits<std::uint64_t>::max() - ledger_held) {
        return false;
    }
    const std::uint64_t cur_committed = ledger_held + already_allocated_new_bytes;
    return bytes <= std::numeric_limits<std::uint64_t>::max() - cur_committed &&
           cur_committed + bytes <= pool_cap_bytes;
}

bool PoolReservationLedger::fulfill(std::uint64_t reservation_id, std::uint64_t realized_bytes) {
    if (!state_ || reservation_id == 0ULL) {
        return false;
    }
    std::lock_guard<std::mutex> lk(state_->mu);
    for (auto & e : state_->entries) {
        if (e.reservation_id == reservation_id) {
            e.fulfilled_bytes = sat_add_u64(e.fulfilled_bytes, realized_bytes);
            if (e.fulfilled_bytes > e.reserved_bytes) {
                e.fulfilled_bytes = e.reserved_bytes;
            }
            e.realized_bytes = sat_add_u64(e.realized_bytes, realized_bytes);
            return true;
        }
    }
    return false;
}

bool PoolReservationLedger::fulfill_checked(std::uint64_t reservation_id,
                                            std::uint32_t mem_pool_id,
                                            std::uint64_t session_id,
                                            std::uint64_t realized_bytes,
                                            std::uint64_t sample_epoch) {
    if (!state_ || reservation_id == 0ULL) {
        return false;
    }
    std::lock_guard<std::mutex> lk(state_->mu);
    for (auto & e : state_->entries) {
        if (e.reservation_id != reservation_id) {
            continue;
        }
        if (e.mem_pool_id != mem_pool_id) {
            return false;
        }
        if (e.session_id != 0ULL && e.session_id != session_id) {
            return false;
        }
        if (sample_epoch != 0ULL && e.sample_epoch != 0ULL && sample_epoch < e.sample_epoch) {
            return false;
        }
        e.fulfilled_bytes = sat_add_u64(e.fulfilled_bytes, realized_bytes);
        if (e.fulfilled_bytes > e.reserved_bytes) {
            e.fulfilled_bytes = e.reserved_bytes;
        }
        e.realized_bytes = sat_add_u64(e.realized_bytes, realized_bytes);
        if (sample_epoch != 0ULL && e.sample_epoch == 0ULL) {
            e.sample_epoch = sample_epoch;
        }
        return true;
    }
    return false;
}

void PoolReservationLedger::commit_session_realized(
    std::uint64_t session_id,
    std::uint32_t attempt_id,
    const std::vector<std::pair<std::uint32_t, std::uint64_t>> & realized_by_pool,
    std::uint64_t sample_epoch) {
    if (!state_ || session_id == 0ULL) {
        return;
    }
    std::lock_guard<std::mutex> lk(state_->mu);
    // Remove all uncommitted reservations for this session/attempt and replace with exact realized roots.
    state_->entries.erase(
        std::remove_if(state_->entries.begin(), state_->entries.end(),
                       [&](const Entry & e) {
                           return e.session_id == session_id && !e.committed &&
                                  (attempt_id == 0u || e.attempt_id == attempt_id);
                       }),
        state_->entries.end());
    for (const auto & [pool_id, bytes] : realized_by_pool) {
        if (bytes == 0ULL) {
            continue;
        }
        Entry e{};
        e.reservation_id = state_->next_id++;
        e.mem_pool_id = pool_id;
        e.session_id = session_id;
        e.reserved_bytes = bytes;
        e.fulfilled_bytes = bytes;
        e.realized_bytes = bytes;
        e.sample_epoch = sample_epoch;
        e.attempt_id = attempt_id;
        e.committed = true;
        e.label = "committed_realized";
        state_->entries.push_back(std::move(e));
    }
}

bool PoolReservationLedger::release(std::uint64_t reservation_id) {
    if (!state_ || reservation_id == 0ULL) {
        return false;
    }
    std::lock_guard<std::mutex> lk(state_->mu);
    for (auto it = state_->entries.begin(); it != state_->entries.end(); ++it) {
        if (it->reservation_id == reservation_id) {
            state_->entries.erase(it);
            return true;
        }
    }
    return false;
}

std::size_t PoolReservationLedger::release_attempt(std::uint64_t session_id, std::uint32_t attempt_id) {
    if (!state_ || session_id == 0ULL) {
        return 0u;
    }
    std::lock_guard<std::mutex> lk(state_->mu);
    const std::size_t before = state_->entries.size();
    state_->entries.erase(
        std::remove_if(state_->entries.begin(), state_->entries.end(),
                       [&](const Entry & e) {
                           return e.session_id == session_id && e.attempt_id == attempt_id && !e.committed;
                       }),
        state_->entries.end());
    return before - state_->entries.size();
}

std::size_t PoolReservationLedger::release_session(std::uint64_t session_id) {
    if (!state_ || session_id == 0ULL) {
        return 0u;
    }
    std::lock_guard<std::mutex> lk(state_->mu);
    const std::size_t before = state_->entries.size();
    state_->entries.erase(
        std::remove_if(state_->entries.begin(), state_->entries.end(),
                       [&](const Entry & e) { return e.session_id == session_id; }),
        state_->entries.end());
    return before - state_->entries.size();
}

std::uint64_t PoolReservationLedger::uncommitted_bytes(std::uint32_t mem_pool_id) const {
    if (!state_) {
        return 0ULL;
    }
    std::lock_guard<std::mutex> lk(state_->mu);
    std::uint64_t total = 0ULL;
    for (const auto & e : state_->entries) {
        if (e.mem_pool_id == mem_pool_id) {
            total = sat_add_u64(total, sat_sub_u64(e.reserved_bytes, e.fulfilled_bytes));
        }
    }
    return total;
}

std::uint64_t PoolReservationLedger::held_realized_bytes(std::uint32_t mem_pool_id,
                                                         std::uint64_t sample_epoch) const {
    if (!state_) {
        return 0ULL;
    }
    std::lock_guard<std::mutex> lk(state_->mu);
    std::uint64_t total = 0ULL;
    for (const auto & e : state_->entries) {
        if (e.mem_pool_id != mem_pool_id || e.realized_bytes == 0ULL) {
            continue;
        }
        if (sample_epoch == 0ULL || e.sample_epoch == 0ULL || e.sample_epoch >= sample_epoch) {
            total = sat_add_u64(total, e.realized_bytes);
        }
    }
    return total;
}

std::uint64_t PoolReservationLedger::effective_pool_committed(
    std::uint32_t mem_pool_id,
    const std::vector<AllocViewTag> & realized_views,
    std::uint64_t caller_sample_epoch) const {
    std::vector<Entry> pool_entries;
    std::map<std::uint64_t, Entry> active_res_meta;
    if (state_) {
        std::lock_guard<std::mutex> lk(state_->mu);
        for (const auto & e : state_->entries) {
            if (e.mem_pool_id == mem_pool_id) {
                pool_entries.push_back(e);
                active_res_meta[e.reservation_id] = e;
            }
        }
    }

    struct U128 {
        std::uint64_t hi = 0;
        std::uint64_t lo = 0;
        bool operator<(const U128 & o) const noexcept {
            return (hi != o.hi) ? (hi < o.hi) : (lo < o.lo);
        }
        bool operator==(const U128 & o) const noexcept {
            return hi == o.hi && lo == o.lo;
        }
    };
    auto u128_add = [](std::uint64_t a, std::uint64_t b) noexcept -> U128 {
        const std::uint64_t lo = a + b;
        return U128{(lo < a) ? 1ULL : 0ULL, lo};
    };
    auto u128_diff_sat = [](U128 b, U128 a) noexcept -> std::uint64_t {
        const std::uint64_t borrow = (b.lo < a.lo) ? 1ULL : 0ULL;
        const std::uint64_t lo = b.lo - a.lo;
        const std::uint64_t hi = b.hi - a.hi - borrow;
        return (hi > 0ULL) ? std::numeric_limits<std::uint64_t>::max() : lo;
    };

    std::vector<AllocViewTag> pool_views;
    struct ResSpan {
        U128 begin{};
        U128 end{};
        std::uint64_t res_id = 0;
    };
    struct RootResGroup {
        std::set<std::uint64_t> res_owners;
        bool has_unlinked_view = false;
        std::uint64_t max_real_size = 0;
        std::vector<ResSpan> spans;
    };
    std::map<std::uint64_t, RootResGroup> keyed_roots;
    std::map<std::uint64_t, std::uint64_t> realized_for_res;

    for (const auto & v : realized_views) {
        if (v.mem_pool_id != mem_pool_id) {
            continue;
        }
        pool_views.push_back(v);

        // Validate reservation ownership (pool, session_id, and baseline epoch) before crediting fulfillment.
        std::uint64_t valid_res = 0ULL;
        if (v.fulfills_reservation_id != 0ULL) {
            const auto it_r = active_res_meta.find(v.fulfills_reservation_id);
            if (it_r != active_res_meta.end()) {
                const Entry & re = it_r->second;
                const bool session_ok = (re.session_id == 0ULL || v.owner_session_id == re.session_id);
                const bool epoch_ok =
                    (v.sample_epoch == 0ULL || re.sample_epoch == 0ULL || v.sample_epoch >= re.sample_epoch);
                if (session_ok && epoch_ok) {
                    valid_res = v.fulfills_reservation_id;
                }
            }
        }

        if (v.alloc_id == 0ULL) {
            if (valid_res != 0ULL) {
                const std::uint64_t sz = std::max(v.view_size_bytes, v.alloc_real_size_bytes);
                realized_for_res[valid_res] = sat_add_u64(realized_for_res[valid_res], sz);
            }
            continue;
        }

        auto & grp = keyed_roots[v.alloc_id];
        grp.max_real_size = std::max(grp.max_real_size, v.alloc_real_size_bytes);
        if (valid_res != 0ULL) {
            grp.res_owners.insert(valid_res);
            if (v.view_size_bytes > 0ULL) {
                grp.spans.push_back(ResSpan{
                    U128{0ULL, v.view_offset_bytes},
                    u128_add(v.view_offset_bytes, v.view_size_bytes),
                    valid_res
                });
            }
        } else {
            grp.has_unlinked_view = true;
        }
    }

    const auto pool_sum = account_alloc_views_by_pool(pool_views);
    std::uint64_t realized_new = 0ULL;
    for (const auto & pb : pool_sum.per_pool) {
        if (pb.mem_pool_id == mem_pool_id) {
            realized_new = pb.incremental_new_bytes;
            break;
        }
    }

    // Partition physical bytes of each allocation root across reservations so overlapping
    // byte intervals can NEVER be double-credited to two reservations.
    for (auto & [alloc_id, grp] : keyed_roots) {
        (void) alloc_id;
        if (grp.res_owners.empty()) {
            continue;
        }
        if (grp.res_owners.size() == 1u && !grp.has_unlinked_view) {
            const std::uint64_t single_res = *grp.res_owners.begin();
            std::vector<U128> coords;
            coords.reserve(grp.spans.size() * 2u);
            for (const auto & sp : grp.spans) {
                coords.push_back(sp.begin);
                coords.push_back(sp.end);
            }
            std::sort(coords.begin(), coords.end());
            coords.erase(std::unique(coords.begin(), coords.end()), coords.end());
            std::uint64_t union_b = 0ULL;
            for (std::size_t i = 0; i + 1u < coords.size(); ++i) {
                const U128 & seg_b = coords[i];
                const U128 & seg_e = coords[i + 1u];
                bool covered = false;
                for (const auto & sp : grp.spans) {
                    if (!(seg_b < sp.begin) && !(sp.end < seg_e)) {
                        covered = true;
                        break;
                    }
                }
                if (covered) {
                    union_b = sat_add_u64(union_b, u128_diff_sat(seg_e, seg_b));
                }
            }
            const std::uint64_t root_b = std::max(union_b, grp.max_real_size);
            realized_for_res[single_res] = sat_add_u64(realized_for_res[single_res], root_b);
            continue;
        }

        // Multiple reservations share this allocation root: assign each elementary disjoint
        // physical segment [coords[i], coords[i+1]) to at most ONE covering reservation ID.
        std::vector<U128> coords;
        coords.reserve(grp.spans.size() * 2u);
        for (const auto & sp : grp.spans) {
            coords.push_back(sp.begin);
            coords.push_back(sp.end);
        }
        std::sort(coords.begin(), coords.end());
        coords.erase(std::unique(coords.begin(), coords.end()), coords.end());
        for (std::size_t i = 0; i + 1u < coords.size(); ++i) {
            const U128 & seg_b = coords[i];
            const U128 & seg_e = coords[i + 1u];
            std::uint64_t chosen_res = 0ULL;
            for (const auto & sp : grp.spans) {
                if (!(seg_b < sp.begin) && !(sp.end < seg_e)) {
                    if (chosen_res == 0ULL || sp.res_id < chosen_res) {
                        chosen_res = sp.res_id;
                    }
                }
            }
            if (chosen_res != 0ULL) {
                realized_for_res[chosen_res] =
                    sat_add_u64(realized_for_res[chosen_res], u128_diff_sat(seg_e, seg_b));
            }
        }
    }

    std::uint64_t rem_uncommitted = 0ULL;
    std::uint64_t unseen_realized = 0ULL;
    for (const auto & e : pool_entries) {
        std::uint64_t view_credit = 0ULL;
        if (const auto it = realized_for_res.find(e.reservation_id); it != realized_for_res.end()) {
            view_credit = it->second;
        }
        const std::uint64_t eff_fulfilled = std::max(e.fulfilled_bytes, view_credit);
        rem_uncommitted = sat_add_u64(rem_uncommitted, sat_sub_u64(e.reserved_bytes, eff_fulfilled));

        const bool same_or_unknown_epoch =
            (caller_sample_epoch == 0ULL || e.sample_epoch == 0ULL || e.sample_epoch >= caller_sample_epoch);
        if (same_or_unknown_epoch && e.realized_bytes > view_credit) {
            unseen_realized = sat_add_u64(unseen_realized, e.realized_bytes - view_credit);
        }
    }
    return sat_add_u64(realized_new, sat_add_u64(rem_uncommitted, unseen_realized));
}

void PoolReservationLedger::pause_pool(std::uint32_t mem_pool_id, std::string reason) {
    if (!state_) {
        return;
    }
    std::lock_guard<std::mutex> lk(state_->mu);
    state_->paused_pools[mem_pool_id] = reason.empty() ? std::string("paused") : std::move(reason);
}

void PoolReservationLedger::resume_pool(std::uint32_t mem_pool_id) {
    if (!state_) {
        return;
    }
    std::lock_guard<std::mutex> lk(state_->mu);
    state_->paused_pools.erase(mem_pool_id);
}

bool PoolReservationLedger::is_pool_paused(std::uint32_t mem_pool_id) const {
    if (!state_) {
        return false;
    }
    std::lock_guard<std::mutex> lk(state_->mu);
    return state_->paused_pools.find(mem_pool_id) != state_->paused_pools.end();
}

std::string PoolReservationLedger::pool_pause_reason(std::uint32_t mem_pool_id) const {
    if (!state_) {
        return {};
    }
    std::lock_guard<std::mutex> lk(state_->mu);
    const auto it = state_->paused_pools.find(mem_pool_id);
    return (it != state_->paused_pools.end()) ? it->second : std::string{};
}

std::size_t PoolReservationLedger::active_reservation_count() const {
    if (!state_) {
        return 0u;
    }
    std::lock_guard<std::mutex> lk(state_->mu);
    return state_->entries.size();
}

std::shared_ptr<void> PoolReservationLedger::make_session_release_lease(std::uint64_t session_id) {
    if (!state_ || session_id == 0ULL) {
        return {};
    }
    std::weak_ptr<State> weak_state = state_;
    return std::shared_ptr<void>(
        new std::uint64_t(session_id),
        [weak_state](void * p) {
            const std::uint64_t sid = *static_cast<std::uint64_t *>(p);
            delete static_cast<std::uint64_t *>(p);
            if (auto st = weak_state.lock()) {
                std::lock_guard<std::mutex> lk(st->mu);
                st->entries.erase(
                    std::remove_if(st->entries.begin(), st->entries.end(),
                                   [&](const Entry & e) { return e.session_id == sid; }),
                    st->entries.end());
            }
        });
}

PoolReservationLedger & default_pool_reservation_ledger() {
    return default_process_reservation_ledger();
}

PhysicalPoolMap PhysicalPoolMap::freeze_from_devices(std::vector<DeviceFacts> & devices) {
    PhysicalPoolMap out{};
    out.host_mem_pool_id = kDefaultHostRamMemPoolId;
    out.devices.reserve(devices.size());

    for (auto & d : devices) {
        std::uint32_t pool_id = d.mem_pool_id;
        if (d.is_unified_memory) {
            pool_id = out.host_mem_pool_id;
        } else if (!d.stable_device_id.empty()) {
            const std::string key = normalize_stable_id_key(d.stable_device_id);
            pool_id = canonical_hash_pool_id(key);
        } else if (d.native_device_idx >= 0) {
            const std::string key =
                "native:" + to_lower_copy(d.backend_name) + ":" + std::to_string(d.native_device_idx);
            pool_id = canonical_hash_pool_id(key);
        }
        d.mem_pool_id = pool_id;

        PhysicalPoolDeviceEntry entry{};
        entry.logical_device_idx = d.device_idx;
        entry.native_device_idx = d.native_device_idx;
        entry.mem_pool_id = pool_id;
        entry.stable_device_id = d.stable_device_id;
        entry.backend_name = d.backend_name;
        entry.is_unified_memory = d.is_unified_memory;
        out.devices.push_back(std::move(entry));
    }
    return out;
}

std::optional<std::uint32_t> PhysicalPoolMap::find_pool_for_stable_id(std::string_view stable_id) const noexcept {
    if (stable_id.empty()) {
        return std::nullopt;
    }
    try {
        const std::string needle = normalize_stable_id_key(stable_id);
        for (const auto & e : devices) {
            if (!e.stable_device_id.empty() && normalize_stable_id_key(e.stable_device_id) == needle) {
                return e.mem_pool_id;
            }
        }
    } catch (...) {
        return std::nullopt;
    }
    return std::nullopt;
}

std::optional<std::uint32_t> PhysicalPoolMap::find_pool_for_native_idx(
    std::string_view backend_name,
    std::int32_t native_device_idx) const noexcept {
    if (native_device_idx < 0) {
        return std::nullopt;
    }
    try {
        const std::string want_be = to_lower_copy(backend_name);
        for (const auto & e : devices) {
            if (e.native_device_idx == native_device_idx &&
                (want_be.empty() || e.backend_name.empty() || to_lower_copy(e.backend_name) == want_be)) {
                return e.mem_pool_id;
            }
        }
    } catch (...) {
        return std::nullopt;
    }
    return std::nullopt;
}

std::optional<std::uint32_t> PhysicalPoolMap::find_pool_for_logical_idx(std::int32_t device_idx) const noexcept {
    if (device_idx == kLayerDeviceCpu) {
        return host_mem_pool_id;
    }
    for (const auto & e : devices) {
        if (e.logical_device_idx == device_idx) {
            return e.mem_pool_id;
        }
    }
    return std::nullopt;
}

std::optional<std::int32_t> PhysicalPoolMap::find_logical_idx_for_stable_id(std::string_view stable_id) const noexcept {
    if (stable_id.empty()) {
        return std::nullopt;
    }
    try {
        const std::string needle = normalize_stable_id_key(stable_id);
        for (const auto & e : devices) {
            if (!e.stable_device_id.empty() && normalize_stable_id_key(e.stable_device_id) == needle) {
                return e.logical_device_idx;
            }
        }
    } catch (...) {
        return std::nullopt;
    }
    return std::nullopt;
}

std::optional<std::int32_t> PhysicalPoolMap::find_logical_idx_for_native_idx(
    std::string_view backend_name,
    std::int32_t native_device_idx) const noexcept {
    if (native_device_idx < 0) {
        return std::nullopt;
    }
    try {
        const std::string want_be = to_lower_copy(backend_name);
        for (const auto & e : devices) {
            if (e.native_device_idx == native_device_idx &&
                (want_be.empty() || e.backend_name.empty() || to_lower_copy(e.backend_name) == want_be)) {
                return e.logical_device_idx;
            }
        }
    } catch (...) {
        return std::nullopt;
    }
    return std::nullopt;
}

bool PhysicalPoolMap::is_known_pool(std::uint32_t mem_pool_id) const noexcept {
    if (mem_pool_id == host_mem_pool_id) {
        return true;
    }
    for (const auto & e : devices) {
        if (e.mem_pool_id == mem_pool_id) {
            return true;
        }
    }
    return false;
}

DisplayProbeState effective_device_display_state(const DeviceFacts & dev) noexcept {
    if (dev.resolved_backend == BackendKind::Cpu) {
        return DisplayProbeState::ConfirmedHeadless;
    }
    if (dev.is_primary_display) {
        return DisplayProbeState::Active;
    }
    if (dev.display_state_probed) {
        return dev.display_state;
    }
    if (dev.display_state == DisplayProbeState::Active ||
        dev.display_state == DisplayProbeState::ConfirmedHeadless) {
        return dev.display_state;
    }
    // Missing/unprobed display evidence MUST remain Unknown (conservatively protected), NEVER ConfirmedHeadless.
    return DisplayProbeState::Unknown;
}

DeviceFacts sample_device_facts_from_info(const DeviceInfo & info,
                                          std::int32_t device_idx,
                                          std::uint32_t mem_pool_id,
                                          const DeviceFactsProbeOptions & opts) {
    DeviceFacts df{};
    df.device_idx = device_idx;             // Always preserve caller's participating logical slot
    df.native_device_idx = info.device_index; // Preserve driver/backend enumeration ordinal
    df.mem_pool_id = mem_pool_id;
    df.backend_name = info.backend_name;
    df.resolved_backend = infer_backend_kind_from_name(info.backend_name);
    if (!df.resolved_backend.has_value()) {
        df.resolved_backend = infer_backend_kind_from_name(info.arch_name);
    }

    const std::string effective_arch =
        (opts.native_arch_override.has_value() && !opts.native_arch_override->empty())
            ? *opts.native_arch_override
            : info.arch_name;
    df.gpu_arch = effective_arch;
    df.gpu_arch_is_device_label = !effective_arch.empty() && is_backend_device_label(effective_arch);
    df.vram_total_bytes = info.total_vram_bytes;
    df.vram_free_bytes = info.free_vram_bytes;
    df.vram_free_known = (info.total_vram_bytes > 0ULL || info.free_vram_bytes > 0ULL);
    const bool is_cpu_dev =
        (df.resolved_backend == BackendKind::Cpu || info.topology == DeviceTopologyClass::cpu_only);
    df.sample_epoch = opts.sample_epoch;
    if (!info.pci_bus_id.empty()) {
        df.stable_device_id = canonicalize_stable_device_id(info.pci_bus_id);
    }

    if (opts.display_probe.has_value()) {
        const auto & dp = *opts.display_probe;
        df.display_state = is_cpu_dev ? DisplayProbeState::ConfirmedHeadless : dp.display_state;
        df.display_state_probed = true;
        df.has_display_output_evidence = !is_cpu_dev && dp.has_display_output_evidence;
        df.has_render_activity_evidence = !is_cpu_dev && dp.has_render_activity_evidence;
        df.probe_timestamp_ns = dp.probe_timestamp_ns;
        df.probe_reason = dp.probe_reason;
        df.os_api_avail_cap_bytes = dp.os_api_avail_cap_bytes;
        df.lmkd_pressure_reserve_bytes = dp.lmkd_pressure_reserve_bytes;
        if (!dp.stable_device_id.empty()) {
            df.stable_device_id = canonicalize_stable_device_id(dp.stable_device_id);
        }
    } else if (opts.display_state_override.has_value()) {
        df.display_state = is_cpu_dev ? DisplayProbeState::ConfirmedHeadless : *opts.display_state_override;
        df.display_state_probed = true;
        df.has_display_output_evidence = (!is_cpu_dev && df.display_state == DisplayProbeState::Active);
        df.probe_reason = "explicit_display_state_override";
    } else if (is_cpu_dev) {
        df.display_state = DisplayProbeState::ConfirmedHeadless;
        df.display_state_probed = true;
        df.probe_reason = "cpu_only_device";
    } else if (opts.is_primary_display) {
        df.display_state = DisplayProbeState::Active;
        df.display_state_probed = true;
        df.has_display_output_evidence = true;
        df.probe_reason = "caller_marked_display_active";
    } else if (opts.confirmed_headless) {
        df.display_state = DisplayProbeState::ConfirmedHeadless;
        df.display_state_probed = true;
        df.probe_reason = "caller_confirmed_headless";
    } else {
        df.display_state = DisplayProbeState::Unknown;
        df.display_state_probed = true;
        df.probe_reason = "unprobed_conservative_unknown";
    }

    df.is_primary_display = !is_cpu_dev && (df.display_state == DisplayProbeState::Active);
    df.is_display_active_or_unknown = !is_cpu_dev && (df.display_state != DisplayProbeState::ConfirmedHeadless);

    df.is_adreno = contains_ci(info.device_name, "adreno") ||
                   contains_ci(effective_arch, "adreno");

    const bool explicitly_non_apple =
        contains_ci(info.device_name, "intel") ||
        contains_ci(info.device_name, "amd") ||
        contains_ci(info.device_name, "radeon") ||
        contains_ci(info.device_name, "nvidia") ||
        contains_ci(info.device_name, "adreno") ||
        contains_ci(info.device_name, "mali");

    if (opts.is_apple_silicon_override.has_value()) {
        df.is_apple_silicon = *opts.is_apple_silicon_override;
    } else if (!is_cpu_dev && !explicitly_non_apple &&
               (contains_ci(info.device_name, "apple") || contains_ci(effective_arch, "apple"))) {
        df.is_apple_silicon = true;
    } else {
#if defined(__APPLE__) && (defined(__arm64__) || defined(__aarch64__))
        df.is_apple_silicon =
            !is_cpu_dev &&
            (df.resolved_backend == BackendKind::Metal) &&
            !explicitly_non_apple;
#else
        df.is_apple_silicon = false;
#endif
    }

    const bool topo_uma =
        (info.topology == DeviceTopologyClass::strong_uma_gpu ||
         info.topology == DeviceTopologyClass::weak_igpu);
    // Apple Silicon Metal is ALWAYS unified memory (even when backend reports GGML_BACKEND_DEVICE_TYPE_GPU).
    df.is_unified_memory =
        !is_cpu_dev &&
        (df.is_apple_silicon || topo_uma || (!info.discrete_gpu && df.resolved_backend != BackendKind::Cpu));

    // Only classify genuinely mobile GPUs (never misclassify desktop x86/Linux weak_igpu as mobile!).
    df.is_mobile_gpu =
        df.is_adreno ||
        contains_ci(info.device_name, "mali") ||
        contains_ci(info.device_name, "immortalis") ||
        contains_ci(info.device_name, "powervr");
    if (opts.is_android_mobile_override.has_value()) {
        df.is_android_mobile = *opts.is_android_mobile_override;
    } else {
#ifdef __ANDROID__
        df.is_android_mobile = !is_cpu_dev;
#else
        df.is_android_mobile = df.is_mobile_gpu && df.is_unified_memory;
#endif
    }

    df.is_amd_rdna3 = !df.gpu_arch_is_device_label && is_amd_rdna3_arch(effective_arch);
    df.is_amd_cdna_mfma = !df.gpu_arch_is_device_label && is_amd_cdna_arch(effective_arch);

    df.has_host_cached_d2h = info.supports_host_cached_d2h;
    const bool backend_supports_pinned =
        (df.resolved_backend == BackendKind::Hip ||
         df.resolved_backend == BackendKind::Cuda ||
         df.resolved_backend == BackendKind::Vulkan ||
         contains_ci(info.backend_name, "host_mock"));
    df.has_pinned_dma = opts.has_pinned_dma_override.value_or(backend_supports_pinned);

    // Runtime Metal direct shared access is strictly gated on Metal + Apple Silicon UMA + verified probe.
    df.has_metal_direct_shared =
        (df.resolved_backend == BackendKind::Metal) &&
        df.is_apple_silicon && df.is_unified_memory && opts.has_metal_direct_shared;
    return df;
}

DeviceFacts sample_device_facts_from_info(const DeviceInfo & info,
                                          std::int32_t device_idx,
                                          std::uint32_t mem_pool_id,
                                          bool is_primary_display,
                                          bool has_metal_direct_shared) {
    DeviceFactsProbeOptions opts{};
    opts.is_primary_display = is_primary_display;
    opts.has_metal_direct_shared = has_metal_direct_shared;
    return sample_device_facts_from_info(info, device_idx, mem_pool_id, opts);
}

void sample_model_traits_from_expert_source(const ExpertSource & source,
                                            ModelTraits & out,
                                            std::string * out_gguf_arch_tag) {
    // Reset all fields cleanly so reusing ModelTraits across model reloads never leaks stale data.
    out = ModelTraits{};
    // ExpertSource metadata alone cannot confirm standard SiLU activation; require engine facts.
    out.ffn_activation = FfnActivation::Other;
    out.engine_facts_populated = false;

    if (out_gguf_arch_tag) {
        *out_gguf_arch_tag = source.architecture();
    }

    const std::size_t n_phys_layers = source.layers();
    out.n_layer_physical = static_cast<std::uint32_t>(n_phys_layers);
    out.n_layer_logical = static_cast<std::uint32_t>(n_phys_layers);
    out.is_moe = (source.moe_layer_count() > 0 && source.experts() > 0);
    out.n_expert = static_cast<std::uint32_t>(source.experts());
    out.n_expert_used = static_cast<std::uint32_t>(source.top_k());
    out.sparsity_class = classify_sparsity(out.is_moe, out.n_expert);
    out.has_expert_bias = source.has_expert_bias();
    out.has_expert_scale = source.has_expert_scale();
    out.has_expert_input_scale = source.has_expert_input_scale();
    out.has_scaled_quant_experts = source.has_scaled_quant_experts();
    out.has_aos_sidecar = !source.aos_cache_path().empty() || source.has_aos_cache();
    out.aos_sidecar_valid = source.has_aos_cache();
    out.aos_active_sidecar_path = source.aos_cache_path();
    out.aos_active_sidecar_origin = source.aos_cache_origin();
    if (out.is_moe) {
        try {
            out.aos_model_fingerprint_hex16 =
                format_aos_fingerprint_hex16(source.aos_model_fingerprint());
        } catch (...) {
            out.aos_model_fingerprint_hex16.clear();
        }
        const AosSidecarEstimate aos_est = estimate_aos_sidecar_bytes(source);
        out.aos_est_all_moe_bytes = aos_est.estimated_file_bytes;
        out.aos_packable_experts = static_cast<std::uint32_t>(aos_est.packable_experts);
    }

    ExpertLayout first_layout = ExpertLayout::none;
    bool any_ungated = false;
    bool mixed_layouts = false;
    std::uint64_t distinct_expert_types = 0ULL;
    std::uint64_t active_expert_bytes_b1 = 0ULL;

    for (std::size_t l = 0; l < n_phys_layers; ++l) {
        if (!source.is_moe_layer(l)) {
            continue;
        }
        fold_expert_layout(source.layer_layout(l), first_layout, any_ungated, mixed_layouts);

        const std::size_t lk = source.layer_top_k(l);
        std::uint64_t single_expert_bytes = 0ULL;
        for (const auto role : roles) {
            if (!source.has_role(l, role)) {
                continue;
            }
            const auto blk = source.block(l, 0, role);
            const std::uint64_t bit = quant_type_dense_bit(blk.type);
            if (bit != 0ULL) {
                out.expert_quant_mask |= bit;
                distinct_expert_types |= bit;
            }
            // Record storage weight dtype separately from engine execution predicate has_mmid_down_bf16.
            if (role == Role::down && blk.type == GGML_TYPE_BF16) {
                out.has_bf16_down_weight = true;
            }
            single_expert_bytes = sat_add_u64(single_expert_bytes, blk.bytes);
        }
        if (lk > 0 && single_expert_bytes > 0) {
            const std::uint64_t layer_active =
                (single_expert_bytes > (std::numeric_limits<std::uint64_t>::max() / lk))
                    ? std::numeric_limits<std::uint64_t>::max()
                    : (single_expert_bytes * static_cast<std::uint64_t>(lk));
            active_expert_bytes_b1 = sat_add_u64(active_expert_bytes_b1, layer_active);
        }
    }

    out.has_any_ungated_moe_layer = any_ungated;
    out.has_mixed_expert_layouts = mixed_layouts;
    out.expert_layout = any_ungated ? ExpertLayout::ungated_2role : first_layout;

    // More than one bit set in distinct_expert_types => mixed-quant experts.
    out.is_mixed_quant_experts =
        (distinct_expert_types != 0ULL) && ((distinct_expert_types & (distinct_expert_types - 1ULL)) != 0ULL);
    out.total_expert_bytes = source.expert_bytes();
    out.total_non_expert_bytes = source.gpu_resident_non_expert_bytes();
    out.ple_static_table_bytes = source.host_lookup_table_bytes();
    out.has_lazy_ple_table = (source.host_lookup_table_bytes() > 0ULL);
    out.has_engram_or_ngram_table = (source.host_lookup_table_bytes() > 0ULL);
    out.ple_table_included_in_non_expert_bytes = false;
    out.nextn_weight_bytes = source.nextn_mtp_tensor_bytes();
    out.active_weight_bytes_b1 = sat_add_u64(source.gpu_resident_non_expert_bytes(), active_expert_bytes_b1);

    populate_kv_geometry_from_heads(
        source.layer_kv_heads(), source.kv_head_dim_k(), source.kv_head_dim_v(), out);
}

void sample_model_traits_from_engine_facts(const EngineModelFactsInput & engine,
                                           ModelTraits & out,
                                           const ExpertSource * source,
                                           std::string * out_gguf_arch_tag) {
    if (source != nullptr) {
        sample_model_traits_from_expert_source(*source, out, out_gguf_arch_tag);
    } else {
        out = ModelTraits{};
        if (out_gguf_arch_tag) {
            out_gguf_arch_tag->clear();
        }
    }

    if (out_gguf_arch_tag && !engine.gguf_arch_tag.empty()) {
        *out_gguf_arch_tag = engine.gguf_arch_tag;
    }

    // Layer topology: logical vs physical (e.g. cyclic/shared-layer models).
    const std::uint32_t phys_layers =
        (engine.n_layer_physical > 0u)
            ? engine.n_layer_physical
            : (source != nullptr ? static_cast<std::uint32_t>(source->layers()) : engine.n_layer_logical);
    const std::uint32_t log_layers =
        (engine.n_layer_logical > 0u)
            ? engine.n_layer_logical
            : (!engine.logical_to_physical_layer.empty()
                   ? static_cast<std::uint32_t>(engine.logical_to_physical_layer.size())
                   : phys_layers);
    out.n_layer_physical = phys_layers;
    out.n_layer_logical = log_layers;
    out.logical_to_physical_layer = engine.logical_to_physical_layer;

    bool shared_phys = (phys_layers > 0u && log_layers > phys_layers);
    if (!shared_phys && !engine.logical_to_physical_layer.empty()) {
        std::set<std::uint32_t> seen_phys;
        for (const std::uint32_t p : engine.logical_to_physical_layer) {
            if (!seen_phys.insert(p).second) {
                shared_phys = true;
                break;
            }
        }
    }
    out.shared_physical_layers = shared_phys;
    out.per_layer_device_map = engine.per_layer_device_map;

    // MoE & FFN engine semantics (works for both PPR_EXPERTS=0 and PPR_EXPERTS=1).
    if (source == nullptr) {
        out.is_moe = engine.is_moe && engine.n_expert > 0u;
        out.n_expert = out.is_moe ? engine.n_expert : 0u;
        out.n_expert_used = out.is_moe ? engine.n_expert_used : 0u;
        out.sparsity_class = classify_sparsity(out.is_moe, out.n_expert);

        ExpertLayout first_layout = ExpertLayout::none;
        bool any_ungated = false;
        bool mixed_layouts = false;
        if (!engine.per_phys_layer_expert_layout.empty()) {
            for (const auto lay : engine.per_phys_layer_expert_layout) {
                fold_expert_layout(lay, first_layout, any_ungated, mixed_layouts);
            }
        } else {
            fold_expert_layout(engine.fallback_expert_layout, first_layout, any_ungated, mixed_layouts);
        }
        out.has_any_ungated_moe_layer = any_ungated;
        out.has_mixed_expert_layouts = mixed_layouts;
        out.expert_layout = any_ungated ? ExpertLayout::ungated_2role : first_layout;

        out.has_expert_bias = engine.has_expert_bias;
        out.has_expert_scale = engine.has_expert_scale;
        out.has_expert_input_scale = engine.has_expert_input_scale;
        out.has_scaled_quant_experts = engine.has_scaled_quant_experts;
        out.active_weight_bytes_b1 = engine.active_weight_bytes_b1;
        out.total_expert_bytes = engine.total_expert_bytes;
        out.total_non_expert_bytes = engine.total_non_expert_bytes;

        std::uint64_t distinct_exp = 0ULL;
        for (const auto t : engine.expert_weight_types) {
            const std::uint64_t bit = quant_type_dense_bit(t);
            if (bit != 0ULL) {
                out.expert_quant_mask |= bit;
                distinct_exp |= bit;
            }
        }
        out.is_mixed_quant_experts =
            (distinct_exp != 0ULL) && ((distinct_exp & (distinct_exp - 1ULL)) != 0ULL);
    } else {
        if (!engine.per_phys_layer_expert_layout.empty()) {
            ExpertLayout first_layout = out.expert_layout;
            bool any_ungated = out.has_any_ungated_moe_layer;
            bool mixed_layouts = out.has_mixed_expert_layouts;
            for (const auto lay : engine.per_phys_layer_expert_layout) {
                fold_expert_layout(lay, first_layout, any_ungated, mixed_layouts);
            }
            out.has_any_ungated_moe_layer = any_ungated;
            out.has_mixed_expert_layouts = mixed_layouts;
            out.expert_layout = any_ungated ? ExpertLayout::ungated_2role : first_layout;
        }
        if (!engine.expert_weight_types.empty()) {
            for (const auto t : engine.expert_weight_types) {
                const std::uint64_t bit = quant_type_dense_bit(t);
                if (bit != 0ULL) {
                    out.expert_quant_mask |= bit;
                }
            }
            out.is_mixed_quant_experts =
                (out.expert_quant_mask != 0ULL) &&
                ((out.expert_quant_mask & (out.expert_quant_mask - 1ULL)) != 0ULL);
        }
        out.has_expert_bias = out.has_expert_bias || engine.has_expert_bias;
        out.has_expert_scale = out.has_expert_scale || engine.has_expert_scale;
        out.has_expert_input_scale = out.has_expert_input_scale || engine.has_expert_input_scale;
        out.has_scaled_quant_experts = out.has_scaled_quant_experts || engine.has_scaled_quant_experts;
        if (engine.active_weight_bytes_b1 > 0ULL) {
            out.active_weight_bytes_b1 = engine.active_weight_bytes_b1;
        }
        if (engine.total_expert_bytes > 0ULL) {
            out.total_expert_bytes = engine.total_expert_bytes;
        }
        if (engine.total_non_expert_bytes > 0ULL) {
            out.total_non_expert_bytes = engine.total_non_expert_bytes;
        }
    }

    out.has_hybrid_dense_kv = engine.has_hybrid_dense_kv;

    out.n_expert_groups = engine.n_expert_groups;
    if (engine.n_physical_moe_layers > 0u) {
        out.n_physical_moe_layers = engine.n_physical_moe_layers;
    } else if (out.n_physical_moe_layers == 0u && !engine.per_phys_layer_expert_layout.empty()) {
        std::uint32_t active_moe = 0u;
        for (const auto lay : engine.per_phys_layer_expert_layout) {
            if (lay != ExpertLayout::none) {
                ++active_moe;
            }
        }
        out.n_physical_moe_layers = active_moe;
    }
    out.ffn_activation =
        (engine.has_swiglu_clamp && engine.ffn_activation == FfnActivation::StandardSilu)
            ? FfnActivation::ClampedSwiglu
            : engine.ffn_activation;
    // Strictly distinguish engine MMID execution predicate from storage BF16 weight dtype.
    out.has_mmid_down_bf16 = engine.arch_requires_mmid_down_bf16;
    out.has_bf16_down_weight = out.has_bf16_down_weight || engine.has_bf16_down_weight;

    for (const auto t : engine.non_expert_weight_types) {
        const std::uint64_t bit = quant_type_dense_bit(t);
        if (bit != 0ULL) {
            out.non_expert_quant_mask |= bit;
        }
    }

    // Attention & state traits.
    out.attn_topology = engine.attn_topology;
    out.has_kv_rows_native = engine.has_kv_rows_native;
    out.has_bias_indexed = engine.has_bias_indexed;
    out.has_recurrent_state = engine.has_recurrent_state;
    out.has_lazy_ple_table = engine.has_lazy_ple_table;
    out.has_native_sparse_qsa = engine.has_native_sparse_qsa ||
                                (engine.attn_topology == AttnTopology::NativeSparseQsa);
    out.has_valid_qsa_indexer = engine.has_valid_qsa_indexer;
    out.n_embd = engine.n_embd;
    out.n_vocab = engine.n_vocab;
    out.n_hyper_connections = engine.n_hyper_connections;
    out.swa_window = engine.swa_window;
    out.qsa_compress_ratio = engine.qsa_compress_ratio;
    out.indexer_top_k = engine.indexer_top_k;
    out.indexer_head_count = engine.indexer_head_count;
    out.indexer_head_dim = engine.indexer_head_dim;
    out.indexer_kpool_row = engine.indexer_kpool_row;
    out.has_engram_or_ngram_table = engine.has_engram_or_ngram_table || engine.has_lazy_ple_table;
    out.ple_ngram_size = engine.ple_ngram_size;
    out.ple_static_table_bytes = engine.ple_static_table_bytes;
    out.ple_table_included_in_non_expert_bytes = engine.ple_table_included_in_non_expert_bytes;
    out.estimated_recurrent_state_bytes = engine.estimated_recurrent_state_bytes;
    out.estimated_swa_kv_bytes = engine.estimated_swa_kv_bytes;
    out.estimated_ple_history_bytes = engine.estimated_ple_history_bytes;
    out.estimated_replay_scratch_bytes = engine.estimated_replay_scratch_bytes;
    out.estimated_indexer_kv_bytes = engine.estimated_indexer_kv_bytes;
    out.estimated_draft_indexer_kv_bytes = engine.estimated_draft_indexer_kv_bytes;
    out.nextn_weight_bytes = engine.nextn_weight_bytes;
    out.estimated_draft_kv_bytes = engine.estimated_draft_kv_bytes;
    out.kv_full_layers_certainty = engine.kv_full_layers_certainty;
    out.swa_layers_certainty = engine.swa_layers_certainty;
    out.recurrent_layers_certainty = engine.recurrent_layers_certainty;

    if (!engine.per_layer_kv.empty()) {
        out.n_layer_kv_full = 0u;
        out.n_layer_kv_swa = 0u;
        out.n_layer_recurrent = 0u;
        out.n_layer_trunk = 0u;
        out.n_layer_trunk_full_attn = 0u;
        out.n_layer_trunk_qsa = 0u;
        out.n_layer_trunk_swa = 0u;
        out.n_layer_trunk_recurrent = 0u;
        out.n_layer_nextn_draft = 0u;
        out.n_ple_layers = 0u;
        out.has_k_only_kv_layout = false;
        out.has_corrupt_kv_shape = false;
        out.layer_resources.clear();
        out.layer_resources.reserve(engine.per_layer_kv.size());
        out.kv_head_dim_k = engine.kv_head_dim_k;
        out.kv_head_dim_v = engine.kv_head_dim_v;
        out.kv_row_elements_k = 0u;
        out.kv_row_elements_v = 0u;
        out.kv_max_row_elements_v = 0u;
        out.kv_v_transposed = engine.kv_v_transposed;
        out.kv_row_align_gcd = 0u;
        out.kv_geometry_valid = false;
        out.kv_geometry_from_engine = true;

        std::uint32_t max_v_eff = engine.kv_n_embd_v_gqa_max;
        if (engine.kv_v_transposed && max_v_eff == 0u) {
            for (const auto & lk : engine.per_layer_kv) {
                if (lk.role == LayerRole::Trunk &&
                    (!lk.is_recurrent || lk.has_attention_kv) &&
                    lk.kv_layout != KvStorageLayout::KOnlyDeclared) {
                    max_v_eff = std::max(max_v_eff, lk.n_embd_v_gqa);
                }
            }
        }

        std::vector<KvLayerGeometry> geoms;
        geoms.reserve(engine.per_layer_kv.size());
        bool any_corrupt_kv = false;
        bool any_unknown_v = false;
        std::uint64_t sum_recr_per_seq = 0ULL;
        std::uint64_t sum_ple_per_seq = 0ULL;
        std::uint64_t sum_replay_scratch = 0ULL;

        for (std::size_t idx = 0u; idx < engine.per_layer_kv.size(); ++idx) {
            const auto & lk = engine.per_layer_kv[idx];
            LayerResourceDescriptor desc{};
            desc.logical_slot_idx = static_cast<std::uint32_t>(idx);
            if (lk.has_physical_block_idx) {
                desc.physical_block_idx = lk.physical_block_idx;
            } else if (idx < engine.logical_to_physical_layer.size()) {
                desc.physical_block_idx = engine.logical_to_physical_layer[idx];
            } else {
                desc.physical_block_idx = static_cast<std::uint32_t>(idx);
            }
            desc.role = lk.role;
            desc.kv_source_layer = lk.kv_source_layer;
            desc.head_count_q = lk.head_count_q;
            desc.head_count_kv = lk.head_count_kv;
            desc.qsa_compress_ratio = lk.qsa_compress_ratio;
            desc.has_ple_or_table = lk.has_ple_or_table;
            desc.has_indexer_cache = lk.has_indexer_cache;
            desc.indexer_row_elems = lk.indexer_row_elems;
            desc.recurrent_state_bytes_per_seq = lk.recurrent_state_bytes_per_seq;
            desc.conv_state_bytes_per_seq = lk.conv_state_bytes_per_seq;
            desc.replay_scratch_bytes = lk.replay_scratch_bytes;
            desc.ple_history_bytes_per_seq = lk.ple_history_bytes_per_seq;

            const bool has_recr_or_conv =
                lk.is_recurrent ||
                lk.has_conv_or_recurrent ||
                lk.recurrent_state_bytes_per_seq > 0ULL ||
                lk.conv_state_bytes_per_seq > 0ULL;
            desc.has_recurrent_or_conv = has_recr_or_conv;

            const bool participates_in_attn = (!lk.is_recurrent) || lk.has_attention_kv;

            if (lk.role == LayerRole::NextNDraft) {
                ++out.n_layer_nextn_draft;
                if (participates_in_attn) {
                    const std::uint32_t k_dim = lk.n_embd_k_gqa;
                    const std::uint32_t v_raw = lk.n_embd_v_gqa;
                    desc.key_dim = k_dim;
                    desc.val_dim = (lk.kv_layout == KvStorageLayout::KOnlyDeclared) ? 0u : v_raw;
                    desc.kv_layout = lk.kv_layout;
                    if (k_dim > 0u) {
                        desc.has_swa = lk.is_swa;
                        desc.has_full_attn = !lk.is_swa;
                        desc.has_native_sparse_qsa = lk.has_native_sparse_qsa || (lk.qsa_compress_ratio > 1u);
                        const std::uint64_t elems = static_cast<std::uint64_t>(desc.key_dim) +
                                                    static_cast<std::uint64_t>(desc.val_dim);
                        desc.kv_bytes_per_token_f16 = sat_mul_u64(elems, 2ULL);
                    }
                }
                out.layer_resources.push_back(desc);
                continue;
            }

            ++out.n_layer_trunk;
            if (has_recr_or_conv) {
                ++out.n_layer_recurrent;
                ++out.n_layer_trunk_recurrent;
                out.has_recurrent_state = true;
                sum_recr_per_seq = sat_add_u64(
                    sum_recr_per_seq,
                    sat_add_u64(lk.recurrent_state_bytes_per_seq, lk.conv_state_bytes_per_seq));
                sum_replay_scratch = sat_add_u64(sum_replay_scratch, lk.replay_scratch_bytes);
            }
            if (lk.has_ple_or_table) {
                ++out.n_ple_layers;
                out.has_engram_or_ngram_table = true;
                sum_ple_per_seq = sat_add_u64(sum_ple_per_seq, lk.ple_history_bytes_per_seq);
            }

            if (participates_in_attn) {
                const std::uint32_t k_dim = lk.n_embd_k_gqa;
                const std::uint32_t v_raw = lk.n_embd_v_gqa;
                const std::uint32_t v_dim = engine.kv_v_transposed ? max_v_eff : v_raw;

                if (lk.kv_layout == KvStorageLayout::CorruptShape ||
                    (k_dim == 0u && v_raw > 0u) ||
                    (lk.kv_layout == KvStorageLayout::KOnlyDeclared && k_dim == 0u)) {
                    desc.kv_layout = KvStorageLayout::CorruptShape;
                    desc.key_dim = k_dim;
                    desc.val_dim = v_raw;
                    any_corrupt_kv = true;
                    out.has_corrupt_kv_shape = true;
                } else if (lk.kv_layout == KvStorageLayout::KOnlyDeclared) {
                    // Valid declared K-only layout (e.g. MLA omitting V): still validate K and quant axis.
                    desc.kv_layout = KvStorageLayout::KOnlyDeclared;
                    desc.key_dim = k_dim;
                    desc.val_dim = 0u;
                    desc.kv_bytes_per_token_f16 = sat_mul_u64(static_cast<std::uint64_t>(k_dim), 2ULL);
                    out.has_k_only_kv_layout = true;
                    if (lk.is_swa) {
                        desc.has_swa = true;
                        ++out.n_layer_kv_swa;
                        ++out.n_layer_trunk_swa;
                    } else {
                        desc.has_full_attn = true;
                        ++out.n_layer_kv_full;
                        ++out.n_layer_trunk_full_attn;
                        if (lk.has_native_sparse_qsa || lk.qsa_compress_ratio > 1u) {
                            desc.has_native_sparse_qsa = true;
                            ++out.n_layer_trunk_qsa;
                            out.has_native_sparse_qsa = true;
                        }
                        out.kv_row_elements_k = std::max(out.kv_row_elements_k, k_dim);
                        if (out.kv_head_dim_k == 0u && lk.head_dim_k > 0u) {
                            out.kv_head_dim_k = lk.head_dim_k;
                        }
                        geoms.push_back(KvLayerGeometry{k_dim, 0u});
                    }
                } else if (lk.kv_layout == KvStorageLayout::UnknownV ||
                           (k_dim > 0u && v_dim == 0u)) {
                    // V dimension is absent without an explicit K-only declaration: refuse lossy V assumptions.
                    desc.kv_layout = KvStorageLayout::UnknownV;
                    desc.key_dim = k_dim;
                    desc.val_dim = 0u;
                    desc.kv_bytes_per_token_f16 = sat_mul_u64(static_cast<std::uint64_t>(k_dim), 2ULL);
                    any_unknown_v = true;
                    if (lk.is_swa) {
                        desc.has_swa = true;
                        ++out.n_layer_kv_swa;
                        ++out.n_layer_trunk_swa;
                    } else {
                        desc.has_full_attn = true;
                        ++out.n_layer_kv_full;
                        ++out.n_layer_trunk_full_attn;
                    }
                } else if (k_dim > 0u && v_dim > 0u) {
                    desc.kv_layout = KvStorageLayout::StandardKV;
                    desc.key_dim = k_dim;
                    desc.val_dim = v_raw;
                    desc.kv_bytes_per_token_f16 = sat_mul_u64(
                        sat_add_u64(static_cast<std::uint64_t>(k_dim), static_cast<std::uint64_t>(v_raw)),
                        2ULL);
                    if (lk.is_swa) {
                        desc.has_swa = true;
                        ++out.n_layer_kv_swa;
                        ++out.n_layer_trunk_swa;
                    } else {
                        desc.has_full_attn = true;
                        ++out.n_layer_kv_full;
                        ++out.n_layer_trunk_full_attn;
                        if (lk.has_native_sparse_qsa || lk.qsa_compress_ratio > 1u) {
                            desc.has_native_sparse_qsa = true;
                            ++out.n_layer_trunk_qsa;
                            out.has_native_sparse_qsa = true;
                            if (out.qsa_compress_ratio == 0u && lk.qsa_compress_ratio > 1u) {
                                out.qsa_compress_ratio = lk.qsa_compress_ratio;
                            }
                        }
                        out.kv_row_elements_k = std::max(out.kv_row_elements_k, k_dim);
                        out.kv_row_elements_v = std::max(out.kv_row_elements_v, v_raw);
                        out.kv_max_row_elements_v = std::max(out.kv_max_row_elements_v, v_dim);
                        if (out.kv_head_dim_k == 0u && lk.head_dim_k > 0u) {
                            out.kv_head_dim_k = lk.head_dim_k;
                        }
                        if (out.kv_head_dim_v == 0u && lk.head_dim_v > 0u) {
                            out.kv_head_dim_v = lk.head_dim_v;
                        }
                        geoms.push_back(KvLayerGeometry{k_dim, v_dim});
                    }
                }
            }

            out.layer_resources.push_back(desc);
        }

        if (out.estimated_recurrent_state_bytes == 0ULL && sum_recr_per_seq > 0ULL) {
            out.estimated_recurrent_state_bytes = sum_recr_per_seq;
        }
        if (out.estimated_ple_history_bytes == 0ULL && sum_ple_per_seq > 0ULL) {
            out.estimated_ple_history_bytes = sum_ple_per_seq;
        }
        if (out.estimated_replay_scratch_bytes == 0ULL && sum_replay_scratch > 0ULL) {
            out.estimated_replay_scratch_bytes = sum_replay_scratch;
        }
        if (out.has_native_sparse_qsa && out.n_layer_trunk_full_attn > out.n_layer_trunk_qsa) {
            out.has_hybrid_dense_kv = true;
        }

        if (any_corrupt_kv) {
            out.kv_row_align_gcd = 0u;
            out.kv_geometry_valid = false;
            out.kv_full_layers_certainty = CountCertainty::Malformed;
        } else if (any_unknown_v) {
            out.kv_row_align_gcd = 0u;
            out.kv_geometry_valid = false;
            if (out.kv_full_layers_certainty == CountCertainty::Unknown) {
                if (out.n_layer_kv_full > 0u) {
                    out.kv_full_layers_certainty = CountCertainty::Determined;
                } else if (out.n_layer_trunk > 0u &&
                           (out.n_layer_trunk_swa + out.n_layer_trunk_recurrent) >= out.n_layer_trunk) {
                    out.kv_full_layers_certainty = CountCertainty::KnownZero;
                }
            }
        } else {
            out.kv_row_align_gcd = compute_kv_row_align_gcd(geoms);
            out.kv_geometry_valid = (!geoms.empty() && out.kv_row_align_gcd > 0u);
            if (out.kv_full_layers_certainty == CountCertainty::Unknown) {
                if (out.n_layer_kv_full > 0u) {
                    out.kv_full_layers_certainty = CountCertainty::Determined;
                } else if (out.n_layer_trunk > 0u &&
                           (out.n_layer_trunk_swa + out.n_layer_trunk_recurrent) >= out.n_layer_trunk) {
                    out.kv_full_layers_certainty = CountCertainty::KnownZero;
                }
            }
        }
        if (out.swa_layers_certainty == CountCertainty::Unknown) {
            out.swa_layers_certainty = (out.n_layer_kv_swa == 0u)
                ? CountCertainty::KnownZero : CountCertainty::Determined;
        }
        if (out.recurrent_layers_certainty == CountCertainty::Unknown) {
            out.recurrent_layers_certainty = (out.n_layer_recurrent == 0u)
                ? CountCertainty::KnownZero : CountCertainty::Determined;
        }
    } else if (engine.kv_v_transposed) {
        out.kv_v_transposed = true;
        if (engine.kv_n_embd_v_gqa_max > 0u) {
            out.kv_max_row_elements_v = std::max(out.kv_max_row_elements_v, engine.kv_n_embd_v_gqa_max);
        }
    }

    // Speculative compatibility traits.
    out.n_layer_nextn = engine.n_layer_nextn;
    if (out.n_layer_nextn_draft < engine.n_layer_nextn) {
        out.n_layer_nextn_draft = engine.n_layer_nextn;
    }
    if (out.n_layer_trunk == 0u && out.n_layer_logical > 0u) {
        out.n_layer_trunk = out.n_layer_logical;
    }
    out.arch_supports_mtp_graph = engine.arch_supports_mtp_graph;
    out.arch_supports_eagle3_layer_inp = engine.arch_supports_eagle3_layer_inp;
    out.arch_supports_eagle3_nextn = engine.arch_supports_eagle3_nextn;
    if (engine.has_explicit_recurrent_rollback_caps) {
        out.recurrent_rollback_caps = engine.recurrent_rollback_caps;
        out.has_explicit_recurrent_rollback_caps = true;
    } else if (out.has_recurrent_state || out.n_layer_recurrent > 0u || out.n_layer_trunk_recurrent > 0u) {
        out.recurrent_rollback_caps.has_recurrent_layers = true;
    }
    out.engine_facts_populated = true;
}

HostEnvFacts sample_host_env_facts(const HostEnvProbeOptions & opts) {
    ErrnoGuard eg;
    HostEnvFacts out{};

    const DesktopEnvironmentProbe desktop =
        opts.desktop_probe.has_value() ? *opts.desktop_probe : probe_desktop_environment();
    out.has_desktop_compositor = desktop.desktop_active;
    out.desktop_reserve_active = opts.guard_active_override.value_or(desktop.desktop_active);

    if (opts.initial_avail_host_override.has_value()) {
        out.host_ram_avail_bytes = *opts.initial_avail_host_override;
        out.host_ram_avail_known = true;
        out.host_ram_physical_avail_bytes = *opts.initial_avail_host_override;
        out.host_ram_physical_avail_known = true;
        if (opts.cgroup_limit_override.has_value()) {
            out.cgroup_v2_mem_limit_bytes = *opts.cgroup_limit_override;
            out.cgroup_v2_limit_active = (*opts.cgroup_limit_override > 0ULL);
        } else if (opts.host_memory.has_value()) {
            out.cgroup_v2_mem_limit_bytes = opts.host_memory->cgroup_limit.value_or(0ULL);
            out.cgroup_v2_avail_bytes = opts.host_memory->cgroup_available.value_or(0ULL);
            out.cgroup_v2_avail_known = opts.host_memory->cgroup_available.has_value();
            out.cgroup_v2_limit_active = opts.host_memory->cgroup_limit.has_value();
            if (opts.host_memory->available.has_value()) {
                out.host_ram_physical_avail_bytes = *opts.host_memory->available;
                out.host_ram_physical_avail_known = true;
            }
        }
    } else if (opts.host_memory.has_value()) {
        out.cgroup_v2_mem_limit_bytes =
            opts.cgroup_limit_override.value_or(opts.host_memory->cgroup_limit.value_or(0ULL));
        out.cgroup_v2_avail_bytes = opts.host_memory->cgroup_available.value_or(0ULL);
        out.cgroup_v2_avail_known =
            !opts.cgroup_limit_override.has_value() && opts.host_memory->cgroup_available.has_value();
        out.cgroup_v2_limit_active =
            (opts.cgroup_limit_override.has_value() && *opts.cgroup_limit_override > 0ULL) ||
            opts.host_memory->cgroup_limit.has_value();
        out.host_ram_physical_avail_known = opts.host_memory->available.has_value();
        out.host_ram_physical_avail_bytes = opts.host_memory->available.value_or(0ULL);
        const auto eff = opts.host_memory->effective();
        out.host_ram_avail_known = eff.has_value();
        out.host_ram_avail_bytes = eff.value_or(0ULL);
        if (opts.cgroup_limit_override.has_value() && *opts.cgroup_limit_override > 0ULL) {
            out.host_ram_avail_bytes = out.host_ram_avail_known
                ? std::min(out.host_ram_avail_bytes, *opts.cgroup_limit_override)
                : *opts.cgroup_limit_override;
            out.host_ram_avail_known = true;
        }
    } else if (opts.settled_host_budget_plan.has_value() &&
               opts.settled_host_budget_plan->initial_avail_host_bytes > 0ULL) {
        out.cgroup_v2_mem_limit_bytes = opts.cgroup_limit_override.value_or(0ULL);
        out.cgroup_v2_limit_active = (out.cgroup_v2_mem_limit_bytes > 0ULL);
        out.host_ram_avail_bytes = opts.settled_host_budget_plan->initial_avail_host_bytes;
        out.host_ram_avail_known = true;
        out.host_ram_physical_avail_bytes = opts.settled_host_budget_plan->initial_avail_host_bytes;
        out.host_ram_physical_avail_known = true;
        if (opts.cgroup_limit_override.has_value() && *opts.cgroup_limit_override > 0ULL) {
            out.host_ram_avail_bytes = std::min(out.host_ram_avail_bytes, *opts.cgroup_limit_override);
        }
    } else {
        const HostMemory mem = inspect_host_memory();
        const CgroupV2MemoryReading cg = probe_live_cgroup_v2_memory();
        out.cgroup_v2_mem_limit_bytes =
            opts.cgroup_limit_override.value_or(
                cg.limit_bytes.value_or(mem.cgroup_limit.value_or(0ULL)));
        out.cgroup_v2_mem_current_bytes = cg.current_bytes.value_or(0ULL);
        out.cgroup_v2_missing_current = cg.missing_current_at_limited_level;
        out.cgroup_v2_avail_bytes =
            cg.incremental_avail_bytes.value_or(mem.cgroup_available.value_or(0ULL));
        out.cgroup_v2_avail_known =
            !opts.cgroup_limit_override.has_value() &&
            (cg.incremental_avail_bytes.has_value() || mem.cgroup_available.has_value());
        if (!opts.cgroup_limit_override.has_value()) {
            out.cgroup_v2_levels = cg.limited_levels;
        }
        out.cgroup_v2_limit_active =
            (opts.cgroup_limit_override.has_value() && *opts.cgroup_limit_override > 0ULL) ||
            cg.limit_bytes.has_value() || mem.cgroup_limit.has_value();
        out.host_ram_physical_avail_known = mem.available.has_value();
        out.host_ram_physical_avail_bytes = mem.available.value_or(0ULL);
        const auto eff = mem.effective();
        out.host_ram_avail_known = eff.has_value();
        out.host_ram_avail_bytes = eff.value_or(0ULL);
        if (cg.incremental_avail_bytes.has_value()) {
            out.host_ram_avail_bytes = out.host_ram_avail_known
                ? std::min(out.host_ram_avail_bytes, *cg.incremental_avail_bytes)
                : *cg.incremental_avail_bytes;
            out.host_ram_avail_known = true;
        }
        if (opts.cgroup_limit_override.has_value() && *opts.cgroup_limit_override > 0ULL) {
            out.host_ram_avail_bytes = out.host_ram_avail_known
                ? std::min(out.host_ram_avail_bytes, *opts.cgroup_limit_override)
                : *opts.cgroup_limit_override;
            out.host_ram_avail_known = true;
        }
    }

    out.host_ram_total_bytes = opts.host_ram_total_override.has_value()
        ? *opts.host_ram_total_override
        : query_host_ram_total_bytes();
    out.android_lmkd_pressure_reserve_bytes = opts.android_lmkd_pressure_reserve_override.has_value()
        ? *opts.android_lmkd_pressure_reserve_override
        : probe_live_android_lmkd_pressure_reserve_bytes();
    out.os_safety_reserve_bytes = compute_os_safety_reserve_bytes(
        out.host_ram_avail_bytes, out.desktop_reserve_active, opts.fixed_overhead_bytes);

    if (opts.settled_host_budget_plan.has_value()) {
        out.has_settled_host_budget = true;
        out.settled_os_safety_reserve_bytes = opts.settled_host_budget_plan->os_safety_reserve_bytes;
    }

    // Conservative physical storage topology matching kv_spill_arena.cpp:
    // Default same_physical_disk = true whenever either endpoint is unknown/unresolvable;
    // only report split-disk (false) when BOTH device IDs resolve non-empty and differ.
    out.model_block_dev_id = resolve_storage_disk_id(opts.model_path, /*must_exist=*/true);
    out.kv_disk_block_dev_id = resolve_storage_disk_id(opts.kv_disk_dir, /*must_exist=*/false);
    if (!out.model_block_dev_id.empty() && !out.kv_disk_block_dev_id.empty()) {
        out.storage_topology_known = true;
        out.same_physical_disk = (out.model_block_dev_id == out.kv_disk_block_dev_id);
    } else {
        out.storage_topology_known = false;
        out.same_physical_disk = true;
    }

    const std::string & fs_ref_path = !opts.kv_disk_dir.empty() ? opts.kv_disk_dir : opts.model_path;
    if (opts.fs_block_size_override.has_value()) {
        out.fs_block_size = *opts.fs_block_size_override;
    } else if (fs_ref_path.empty() &&
               opts.io_capability_probe.has_value() &&
               opts.io_capability_probe->o_direct_alignment >= 512u &&
               opts.io_capability_probe->o_direct_alignment <= (1ULL << 20)) {
        out.fs_block_size = static_cast<std::uint32_t>(opts.io_capability_probe->o_direct_alignment);
    } else {
        out.fs_block_size = probe_fs_block_size(fs_ref_path);
    }

    // Never issue extra io_uring syscalls or infer O_DIRECT from statfs/platform alone.
    // Unverified capabilities stay TriStateCap::Unknown and report false on bool mirrors.
    if (opts.io_uring_cap.has_value()) {
        out.io_uring_cap = *opts.io_uring_cap;
    } else if (opts.io_capability_probe.has_value()) {
        const auto & p = *opts.io_capability_probe;
        const bool probe_checked_uring =
            p.io_uring_available || p.io_uring_errno != 0 || !p.reason.empty();
        if (probe_checked_uring) {
            out.io_uring_cap = p.io_uring_available
                ? TriStateCap::Supported
                : TriStateCap::Unsupported;
        }
    } else {
        out.io_uring_cap = TriStateCap::Unknown;
    }
    out.io_uring_available = (out.io_uring_cap == TriStateCap::Supported);

    if (opts.model_o_direct_cap.has_value()) {
        out.model_o_direct_cap = *opts.model_o_direct_cap;
    } else if (opts.io_capability_probe.has_value()) {
        const auto & p = *opts.io_capability_probe;
        const bool probe_checked_od =
            opts.io_capability_probe_checked_o_direct ||
            p.o_direct_available ||
            p.o_direct_errno != 0 ||
            p.reason.find("+o_direct_") != std::string::npos;
        if (probe_checked_od) {
            out.model_o_direct_cap = p.o_direct_available
                ? TriStateCap::Supported
                : TriStateCap::Unsupported;
        }
    }

    if (opts.aos_o_direct_cap.has_value()) {
        out.aos_o_direct_cap = *opts.aos_o_direct_cap;
    }
    if (opts.kv_o_direct_cap.has_value()) {
        out.kv_o_direct_cap = *opts.kv_o_direct_cap;
    }

    const bool need_model_od = !opts.model_path.empty() || out.model_o_direct_cap != TriStateCap::Unknown;
    const bool need_aos_od = out.aos_o_direct_cap != TriStateCap::Unknown;
    const bool need_kv_od = !opts.kv_disk_dir.empty() || out.kv_o_direct_cap != TriStateCap::Unknown;
    TriStateCap combined_od = TriStateCap::Unknown;
    bool has_any_od = false;
    auto fold_od = [&](TriStateCap c) noexcept {
        combined_od = has_any_od ? combine_tri_state_cap(combined_od, c) : c;
        has_any_od = true;
    };
    if (need_model_od) {
        fold_od(out.model_o_direct_cap);
    }
    if (need_aos_od) {
        fold_od(out.aos_o_direct_cap);
    }
    if (need_kv_od) {
        fold_od(out.kv_o_direct_cap);
    }
    out.o_direct_supported = has_any_od && (combined_od == TriStateCap::Supported);
    return out;
}

const std::vector<ScatteredEnvDescriptor> & scattered_env_registry() {
    static const std::vector<ScatteredEnvDescriptor> kRegistry = []() {
        std::vector<ScatteredEnvDescriptor> items = {
            // 29 scattered PPR_* environment variables in src/ and include/ppr/
            {"PPR_ADRENO_MAX_UBATCH", "pass.guard.hw_compat.adreno_max_ubatch",
             ScatteredEnvScope::SrcInclude, "src/llama_hetero.cpp", false},
            {"PPR_ASYNC_DUAL_BRANCH", "pass.moe.async_pipeline.dual_branch",
             ScatteredEnvScope::SrcInclude, "src/llama_hetero_dispatch.cpp", false},
            {"PPR_COLD_HS_COST_ROUTE", "pass.moe.cold_cpu.hs_cost_route",
             ScatteredEnvScope::SrcInclude, "src/llama_hetero.cpp", false},
            {"PPR_COLD_NVME_ASYNC_PATH", "pass.moe.cold_cpu.nvme_async_path",
             ScatteredEnvScope::SrcInclude, "src/llama_hetero.cpp", false},
            {"PPR_CS_BUDGET", "pass.cap.joint_solver.cs_budget",
             ScatteredEnvScope::SrcInclude, "src/llama_hetero.cpp", false},
            {"PPR_HETERO_MULTI_SEQ_PLACE", "pass.moe.paged_pool.multi_seq_place",
             ScatteredEnvScope::SrcInclude, "src/llama_hetero.cpp", false},
            {"PPR_HETERO_SLOT_REBALANCE", "pass.moe.paged_pool.slot_rebalance",
             ScatteredEnvScope::SrcInclude, "src/llama_hetero.cpp", false},
            {"PPR_HETERO_STAGE_TRACE", "obs.telemetry.hetero_stage_trace",
             ScatteredEnvScope::SrcInclude, "src/llama_hetero.cpp", false},
            {"PPR_HETERO_TRACE_OUT", "obs.telemetry.hetero_trace_out",
             ScatteredEnvScope::SrcInclude, "src/llama_hetero.cpp", false},
            {"PPR_HETERO_TRACE_ROCTX", "obs.telemetry.hetero_trace_roctx",
             ScatteredEnvScope::SrcInclude, "src/llama_hetero.cpp", false},
            {"PPR_HOST_HS_BUDGET", "pass.cap.joint_solver.hs_budget",
             ScatteredEnvScope::SrcInclude, "src/llama_hetero.cpp", false},
            {"PPR_HOTSPOT_PREFILL_VRAM", "pass.moe.vram_policy.hotspot_prefill_vram",
             ScatteredEnvScope::SrcInclude, "src/llama_hetero.cpp", false},
            {"PPR_HOTSPOT_PROFILE", "pass.moe.vram_policy.hotspot_profile",
             ScatteredEnvScope::SrcInclude, "src/llama_hetero.cpp", false},
            {"PPR_HS_BUDGET", "pass.cap.joint_solver.hs_budget",
             ScatteredEnvScope::SrcInclude, "src/llama_hetero.cpp", false},
            {"PPR_HS_WARMER", "pass.moe.vram_policy.hs_warmer",
             ScatteredEnvScope::SrcInclude, "src/llama_hetero_internal.hpp", false},
            {"PPR_L2_DEVICE_TIMING", "obs.telemetry.l2_device_timing",
             ScatteredEnvScope::SrcInclude, "src/llama_hetero.cpp", false},
            {"PPR_METAL_DIRECT_SHARED", "pass.guard.hw_compat.metal_direct_shared",
             ScatteredEnvScope::SrcInclude, "src/llama_hetero.cpp, src/llama_hetero_elastic.cpp", false},
            {"PPR_PINNED_HS_CAP_MIB", "pass.moe.async_pipeline.pinned_hs_cap_mib",
             ScatteredEnvScope::SrcInclude, "src/llama_hetero_internal.hpp", false},
            {"PPR_ROUTE_BLOCK_TRACE", "obs.telemetry.route_block_trace",
             ScatteredEnvScope::SrcInclude, "src/llama_hetero.cpp", false},
            {"PPR_SLOT_SCHED_CLUSTER_QUANTUM", "pass.sched.slot_batching.cluster_quantum",
             ScatteredEnvScope::SrcInclude, "src/slot_microbatch_sched.cpp", false},
            {"PPR_SLOT_SCHED_MAX_DECODE_BATCH", "pass.sched.slot_batching.max_decode_batch",
             ScatteredEnvScope::SrcInclude, "src/slot_microbatch_sched.cpp", false},
            {"PPR_SLOT_SCHED_MAX_PREFILL_WAIT", "pass.sched.slot_batching.max_prefill_wait",
             ScatteredEnvScope::SrcInclude, "src/slot_microbatch_sched.cpp", false},
            {"PPR_SLOT_SCHED_MAX_WAIT", "pass.sched.slot_batching.max_wait",
             ScatteredEnvScope::SrcInclude, "src/slot_microbatch_sched.cpp", false},
            {"PPR_SPEC_ADAPTIVE_CAP_D", "pass.spec.runtime_control.adaptive_cap_d",
             ScatteredEnvScope::SrcInclude, "src/spec_adaptive_draft.cpp", false},
            {"PPR_SPEC_ADAPTIVE_POLICY", "pass.spec.runtime_control.adaptive_policy",
             ScatteredEnvScope::SrcInclude, "src/spec_adaptive_draft.cpp", false},
            {"PPR_SPEC_COLD_CPU", "pass.moe.cold_cpu.spec_cold_cpu",
             ScatteredEnvScope::SrcInclude, "src/llama_hetero.cpp", false},
            {"PPR_SPEC_SLEEP_MODE", "pass.spec.runtime_control.sleep_mode",
             ScatteredEnvScope::SrcInclude, "src/spec_adaptive_draft.cpp", false},
            {"PPR_VK_ASYNC_H2D_MIN_BYTES", "pass.moe.async_pipeline.vk_async_h2d_min_bytes",
             ScatteredEnvScope::SrcInclude, "src/llama_hetero.cpp", false},
            {"PPR_VRAM_CS_BUDGET", "pass.cap.joint_solver.cs_budget",
             ScatteredEnvScope::SrcInclude, "src/llama_hetero.cpp", false},

            // 3 engine adapter patch-unique PPR_* environment variables
            {"PPR_EXPERTS", "pass.guard.device_placement.ppr_experts",
             ScatteredEnvScope::EnginePatch, "engine/llama-cpu-ondemand.patch", false},
            {"PPR_INTERNAL_AUTO_DRAFT", "pass.spec.auto_select.internal_auto_draft",
             ScatteredEnvScope::EnginePatch, "engine/llama-cpu-ondemand.patch", false},
            {"PPR_KV_PINNED_SCRATCH", "pass.kv.tiered_m3.pinned_scratch",
             ScatteredEnvScope::EnginePatch, "engine/llama-cpu-ondemand.patch", false},

            // 2 engine diagnostic trace patch variables (audited separately from adapter count)
            {"PPR_TRACE_LAYER", "engine_diagnostic.router_trace_layer",
             ScatteredEnvScope::EngineDiagnosticException, "engine/router-trace.patch", true},
            {"PPR_TRACE_OUT", "engine_diagnostic.router_trace_out",
             ScatteredEnvScope::EngineDiagnosticException, "engine/router-trace.patch", false},

            // 5 backend-only read-only exceptions (not managed by frontend pass schemas)
            {"PPR_CUDA_GRAPH_STATS", "backend_exception.cuda_graph_stats",
             ScatteredEnvScope::BackendReadOnlyException,
             "engine/ggml-ext/backends/cuda/sched-async-h2d.patch, engine/ggml-ext/backends/hip/sched-async-h2d.patch",
             false},
            {"PPR_HIP_GRAPH_STATS", "backend_exception.hip_graph_stats",
             ScatteredEnvScope::BackendReadOnlyException,
             "engine/ggml-ext/backends/cuda/sched-async-h2d.patch, engine/ggml-ext/backends/hip/sched-async-h2d.patch",
             false},
            {"GGML_METAL_SHARED_BUFFERS_DISABLE", "backend_exception.metal_shared_buffers_disable",
             ScatteredEnvScope::BackendReadOnlyException, "src/ggml_ext_bridge.cpp", false},
            {"GGML_VK_DISABLE_F16", "backend_exception.vulkan_disable_f16",
             ScatteredEnvScope::BackendReadOnlyException, "engine/llama-cpu-ondemand.patch", false},
            {"GGML_VK_DISABLE_INKLING2_FUSION", "backend_exception.vulkan_disable_fused_ops",
             ScatteredEnvScope::BackendReadOnlyException,
             "engine/ggml-ext/backends/vulkan/inkling2-fusion.patch", true},

            // 4 host desktop/session detection environment variables
            {"DISPLAY", "host_session.display",
             ScatteredEnvScope::HostSessionEnv, "src/device_backend.cpp", false},
            {"WAYLAND_DISPLAY", "host_session.wayland_display",
             ScatteredEnvScope::HostSessionEnv, "src/device_backend.cpp", false},
            {"XDG_RUNTIME_DIR", "host_session.xdg_runtime_dir",
             ScatteredEnvScope::HostSessionEnv, "src/device_backend.cpp", false},
            {"XDG_SESSION_TYPE", "host_session.xdg_session_type",
             ScatteredEnvScope::HostSessionEnv, "src/device_backend.cpp", false},
        };
        std::sort(items.begin(), items.end(),
                  [](const ScatteredEnvDescriptor & a, const ScatteredEnvDescriptor & b) {
                      return a.env_name < b.env_name;
                  });
        return items;
    }();
    return kRegistry;
}

ScatteredEnvSnapshot sample_scattered_env_snapshot() {
    ScatteredEnvSnapshot snap{};
    const auto & reg = scattered_env_registry();
    snap.entries.reserve(reg.size());
    for (const auto & desc : reg) {
        ScatteredEnvObservation obs{};
        obs.env_name = desc.env_name;
        obs.canonical_target = desc.canonical_target;
        obs.scope = desc.scope;
        obs.reader_location = desc.reader_location;
        obs.has_static_latch = desc.has_static_latch;
        // Read-only verbatim capture; never parses or tightens legacy validation here.
        if (const char * v = std::getenv(desc.env_name.data())) {
            obs.present = true;
            obs.raw_value = v;
        }
        snap.entries.push_back(std::move(obs));
    }
    return snap;
}

const ScatteredEnvObservation * ScatteredEnvSnapshot::find(std::string_view env_name) const noexcept {
    const auto it = std::lower_bound(
        entries.begin(), entries.end(), env_name,
        [](const ScatteredEnvObservation & entry, std::string_view key) {
            return entry.env_name < key;
        });
    if (it != entries.end() && it->env_name == env_name) {
        return &(*it);
    }
    return nullptr;
}

std::size_t ScatteredEnvSnapshot::count_present(ScatteredEnvScope scope) const noexcept {
    std::size_t n = 0;
    for (const auto & e : entries) {
        if (e.scope == scope && e.present) {
            ++n;
        }
    }
    return n;
}

const char * classify_host_os_name() noexcept {
#if defined(__ANDROID__)
    return "android";
#elif defined(__APPLE__)
    return "macos";
#elif defined(__linux__)
    return "linux";
#elif defined(_WIN32)
    return "windows";
#else
    return "other";
#endif
}

bool is_valid_host_os_name(std::string_view os) noexcept {
    return os == "linux" || os == "macos" || os == "android" || os == "windows" || os == "other";
}

const char * classify_host_os_name(const HostEnvFacts & host) noexcept {
    if (!host.host_os_override.empty()) {
        if (host.host_os_override == "android") return "android";
        if (host.host_os_override == "macos")   return "macos";
        if (host.host_os_override == "linux")   return "linux";
        if (host.host_os_override == "windows") return "windows";
        if (host.host_os_override == "other")   return "other";
    }
    return classify_host_os_name();
}

UmaBudgetPlatform classify_host_uma_budget_platform(const HostEnvFacts & host) noexcept {
    if (!host.host_os_override.empty()) {
        if (host.host_os_override == "android") return UmaBudgetPlatform::AndroidMobileUma;
        if (host.host_os_override == "linux")   return UmaBudgetPlatform::LinuxDesktopUma;
        if (host.host_os_override == "windows") return UmaBudgetPlatform::WindowsDesktopUma;
        if (host.host_os_override == "macos") {
#if defined(__APPLE__) && defined(__aarch64__)
            return UmaBudgetPlatform::AppleSiliconUma;
#else
            return UmaBudgetPlatform::OtherUma;
#endif
        }
        if (host.host_os_override == "other")   return UmaBudgetPlatform::OtherUma;
    }
#if defined(__ANDROID__)
    return UmaBudgetPlatform::AndroidMobileUma;
#elif defined(__APPLE__) && defined(__aarch64__)
    return UmaBudgetPlatform::AppleSiliconUma;
#elif defined(__linux__)
    return UmaBudgetPlatform::LinuxDesktopUma;
#elif defined(_WIN32)
    return UmaBudgetPlatform::WindowsDesktopUma;
#else
    return UmaBudgetPlatform::OtherUma;
#endif
}

UmaBudgetPlatform classify_device_uma_budget_platform(const DeviceFacts & dev,
                                                      const HostEnvFacts * host) noexcept {
    if (!dev.is_unified_memory) {
        return UmaBudgetPlatform::DiscreteGpu;
    }
    if (dev.is_android_mobile || dev.is_mobile_gpu || dev.is_adreno) {
        return UmaBudgetPlatform::AndroidMobileUma;
    }
    if (dev.is_apple_silicon) {
        return UmaBudgetPlatform::AppleSiliconUma;
    }
    if (host != nullptr && !host->host_os_override.empty()) {
        if (host->host_os_override == "android") return UmaBudgetPlatform::AndroidMobileUma;
        if (host->host_os_override == "linux")   return UmaBudgetPlatform::LinuxDesktopUma;
        if (host->host_os_override == "windows") return UmaBudgetPlatform::WindowsDesktopUma;
        if (host->host_os_override == "macos")   return UmaBudgetPlatform::OtherUma;
        if (host->host_os_override == "other")   return UmaBudgetPlatform::OtherUma;
    }
#if defined(__ANDROID__)
    return UmaBudgetPlatform::AndroidMobileUma;
#elif defined(__APPLE__) && defined(__aarch64__)
    return UmaBudgetPlatform::AppleSiliconUma;
#elif defined(__linux__)
    return UmaBudgetPlatform::LinuxDesktopUma;
#elif defined(_WIN32)
    return UmaBudgetPlatform::WindowsDesktopUma;
#else
    return UmaBudgetPlatform::OtherUma;
#endif
}

UmaBudgetPlatform classify_primary_uma_budget_platform(const ExecutionFacts & facts) noexcept {
    auto rank = [](UmaBudgetPlatform p) noexcept -> int {
        switch (p) {
            case UmaBudgetPlatform::DiscreteGpu:       return 0;
            case UmaBudgetPlatform::AppleSiliconUma:   return 1;
            case UmaBudgetPlatform::LinuxDesktopUma:   return 2;
            case UmaBudgetPlatform::OtherUma:          return 3;
            case UmaBudgetPlatform::WindowsDesktopUma: return 4;
            case UmaBudgetPlatform::AndroidMobileUma:  return 5;
        }
        return 0;
    };
    if (facts.topology.devices.empty()) {
        return classify_host_uma_budget_platform(facts.host);
    }
    const DeviceFacts * primary_dev = &facts.topology.devices.front();
    if (facts.topology.primary_device_idx >= 0) {
        for (const auto & dev : facts.topology.devices) {
            if (dev.device_idx == facts.topology.primary_device_idx) {
                primary_dev = &dev;
                break;
            }
        }
    }
    const std::uint32_t primary_pool_id = primary_dev->mem_pool_id;
    UmaBudgetPlatform best = UmaBudgetPlatform::DiscreteGpu;
    bool any_uma_in_primary_pool = false;
    for (const auto & dev : facts.topology.devices) {
        if (dev.mem_pool_id != primary_pool_id) {
            continue;
        }
        const UmaBudgetPlatform plat = classify_device_uma_budget_platform(dev, &facts.host);
        if (plat != UmaBudgetPlatform::DiscreteGpu) {
            any_uma_in_primary_pool = true;
            if (rank(plat) > rank(best)) {
                best = plat;
            }
        }
    }
    return any_uma_in_primary_pool ? best : UmaBudgetPlatform::DiscreteGpu;
}

} // namespace ppr
