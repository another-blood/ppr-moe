#pragma once

#include "ppr/llama_hetero.hpp"
#include "ppr/ggml_ext_bridge.hpp"
#include "ppr/llama_ondemand.hpp"
#include "ppr/vulkan_device_backend.hpp"
#include "ppr/runtime_config.hpp"
#include "ppr/startup_capacity.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <unistd.h>
#include <utility>
#ifdef __linux__
#include <sys/syscall.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif


namespace ppr {
namespace hetero_detail {


using Clock = std::chrono::steady_clock;

inline std::uint64_t steady_now_ns() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now().time_since_epoch()).count());
}

inline bool env_flag_enabled(const char * name) noexcept {
    const char * val = std::getenv(name);
    if (!val || !*val) {
        return false;
    }
    return std::strcmp(val, "1") == 0 || std::strcmp(val, "on") == 0 ||
           std::strcmp(val, "ON") == 0 || std::strcmp(val, "true") == 0 ||
           std::strcmp(val, "TRUE") == 0;
}

inline bool ascii_iequals(const char * a, const char * b) noexcept {
    if (!a || !b) return false;
    while (*a && *b) {
        unsigned char ca = static_cast<unsigned char>(*a++);
        unsigned char cb = static_cast<unsigned char>(*b++);
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return *a == '\0' && *b == '\0';
}

inline bool ascii_contains_icase(const std::string & haystack, const char * needle) noexcept {
    if (!needle || !*needle) return true;
    const std::size_t nlen = std::strlen(needle);
    if (haystack.size() < nlen) return false;
    for (std::size_t i = 0; i + nlen <= haystack.size(); ++i) {
        bool match = true;
        for (std::size_t j = 0; j < nlen; ++j) {
            unsigned char ca = static_cast<unsigned char>(haystack[i + j]);
            unsigned char cb = static_cast<unsigned char>(needle[j]);
            if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca - 'A' + 'a');
            if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb - 'A' + 'a');
            if (ca != cb) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

inline std::size_t runtime_host_page_size() noexcept {
    const long ps = ::sysconf(_SC_PAGESIZE);
    return (ps >= 4096) ? static_cast<std::size_t>(ps) : 4096u;
}

inline bool env_flag_disabled(const char * name) noexcept {
    const char * val = std::getenv(name);
    if (!val || !*val) {
        return false;
    }
    return ascii_iequals(val, "0") || ascii_iequals(val, "off") || ascii_iequals(val, "false");
}

inline HeteroHsWarmerMode parse_hs_warmer_env(bool & out_explicit) {
    out_explicit = false;
    const char * val = std::getenv("PPR_HS_WARMER");
    if (!val || !*val) {
        return HeteroHsWarmerMode::auto_select;
    }
    out_explicit = true;
    if (ascii_iequals(val, "auto")) {
        return HeteroHsWarmerMode::auto_select;
    }
    if (ascii_iequals(val, "off") || ascii_iequals(val, "0") || ascii_iequals(val, "false")) {
        return HeteroHsWarmerMode::off;
    }
    if (ascii_iequals(val, "sync")) {
        return HeteroHsWarmerMode::sync;
    }
    if (ascii_iequals(val, "on") || ascii_iequals(val, "1") || ascii_iequals(val, "true")) {
        return HeteroHsWarmerMode::on;
    }
    throw Error(Failure::invalid_group,
                std::string("invalid PPR_HS_WARMER value '") + val +
                "' (expected off|auto|on|sync)");
}

inline std::optional<std::uint64_t> parse_pinned_hs_cap_env(bool & out_explicit) {
    out_explicit = false;
    const char * val = std::getenv("PPR_PINNED_HS_CAP_MIB");
    if (!val || !*val) {
        return std::nullopt;
    }
    out_explicit = true;
    if (ascii_iequals(val, "auto")) {
        return std::nullopt;
    }
    if (ascii_iequals(val, "off") || ascii_iequals(val, "false") || ascii_iequals(val, "0")) {
        return 0ULL;
    }
    if (val[0] == '-' || val[0] == '+' || val[0] == ' ' || val[0] == '\t') {
        throw Error(Failure::invalid_group,
                    std::string("invalid PPR_PINNED_HS_CAP_MIB value '") + val +
                    "' (expected auto|off|0|<unsigned MiB>)");
    }
    char * end = nullptr;
    errno = 0;
    const unsigned long long mib = std::strtoull(val, &end, 10);
    if (errno != 0 || !end || *end != '\0') {
        throw Error(Failure::invalid_group,
                    std::string("invalid PPR_PINNED_HS_CAP_MIB value '") + val +
                    "' (expected auto|off|0|<unsigned MiB>)");
    }
    if (mib > (std::numeric_limits<std::uint64_t>::max() >> 20)) {
        throw Error(Failure::invalid_group,
                    std::string("PPR_PINNED_HS_CAP_MIB overflow: '") + val + "'");
    }
    return static_cast<std::uint64_t>(mib) << 20;
}

class RoctxScope {
public:
    RoctxScope(int (*push_fn)(const char *), int (*pop_fn)(), const char * label) noexcept
        : pop_fn_(push_fn && pop_fn && label ? pop_fn : nullptr) {
        if (pop_fn_) {
            push_fn(label);
        }
    }
    ~RoctxScope() noexcept {
        if (pop_fn_) {
            pop_fn_();
        }
    }
    RoctxScope(const RoctxScope &) = delete;
    RoctxScope & operator=(const RoctxScope &) = delete;

private:
    int (*pop_fn_)() = nullptr;
};

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

inline std::size_t align_up_sz(std::size_t value, std::size_t alignment) {
    if (alignment <= 1) {
        return value;
    }
    const std::size_t rem = value % alignment;
    return rem == 0 ? value : capacity_add(value, alignment - rem);
}

inline const char * vram_policy_name(HeteroVramPolicy policy) noexcept {
    return hetero_vram_policy_name(policy);
}

inline std::size_t max_role_bytes_in(const ExpertSource & source) {
    std::size_t maximum = 0;
    for (std::size_t l = 0; l < source.layers(); ++l) {
        for (const auto role : roles) {
            if (source.has_role(l, role)) {
                maximum = std::max(maximum, source.block(l, 0, role).bytes);
            }
        }
    }
    return maximum;
}

inline std::size_t max_expert_stride_in(const ExpertSource & source) {
    std::size_t maximum = 0;
    for (std::size_t l = 0; l < source.layers(); ++l) {
        if (!source.is_moe_layer(l)) {
            continue;
        }
        std::size_t s = 0;
        for (const auto role : roles) {
            if (source.has_role(l, role)) {
                s = capacity_add(s, source.block(l, 0, role).bytes);
            }
        }
        maximum = std::max(maximum, s);
    }
    return maximum;
}

struct LiveVramReading {
    std::uint64_t total_bytes = 0;
    std::uint64_t api_free_bytes = 0;
    std::uint64_t sysfs_free_bytes = 0;
    std::uint64_t effective_free_bytes = 0;
    bool sysfs_available = false;
    std::string sysfs_card;
};

inline bool is_weak_igpu_description(std::string_view desc) noexcept {
    std::string lower(desc.size(), '\0');
    for (std::size_t i = 0; i < desc.size(); ++i) {
        lower[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(desc[i])));
    }
    return lower.find("raphael") != std::string::npos ||
           lower.find("mendocino") != std::string::npos ||
           lower.find("llvmpipe") != std::string::npos ||
           lower.find("lavapipe") != std::string::npos ||
           lower.find("swiftshader") != std::string::npos;
}

inline std::optional<std::uint64_t> query_host_mem_available_opt() noexcept {
    // Respect cgroup v2 memory.max - memory.current on Linux, and Mach VM non-overlapping free+inactive on macOS.
    return inspect_host_memory().effective();
}

inline std::uint64_t query_linux_mem_available_bytes() noexcept {
    return query_host_mem_available_opt().value_or(0);
}

inline bool is_metal_uma_device(ggml_backend_dev_t dev) noexcept {
    if (!dev) {
        return false;
    }
    const char * dname = ggml_backend_dev_name(dev);
    const char * ddesc = ggml_backend_dev_description(dev);
    const bool is_metal = dname &&
        (std::strncmp(dname, "MTL", 3) == 0 || std::strncmp(dname, "Metal", 5) == 0);
    if (!is_metal) {
        return false;
    }
#if defined(__APPLE__) && (defined(__arm64__) || defined(__aarch64__))
    (void) ddesc;
    return true;
#else
    return ddesc != nullptr && std::strstr(ddesc, "Apple") != nullptr;
#endif
}

inline LiveVramReading query_effective_live_vram(ggml_backend_dev_t dev) noexcept {
    LiveVramReading r;
    std::size_t free_b = 0;
    std::size_t total_b = 0;
    ggml_backend_dev_memory(dev, &free_b, &total_b);
    r.total_bytes = static_cast<std::uint64_t>(total_b);
    r.api_free_bytes = static_cast<std::uint64_t>(free_b);
    r.effective_free_bytes = r.api_free_bytes;
    const bool is_uma_dev = (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU) ||
                            is_metal_uma_device(dev);
    const bool is_discrete = !is_uma_dev && (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU);
    if (is_discrete && r.total_bytes > 0) {
        const SysfsVramInfo sysfs = query_linux_drm_vram_info("", r.total_bytes);
        if (sysfs.available) {
            r.sysfs_available = true;
            r.sysfs_free_bytes = sysfs.free_vram_bytes;
            r.sysfs_card = sysfs.card_name;
            r.effective_free_bytes = std::min(r.api_free_bytes, r.sysfs_free_bytes);
        }
    } else if (is_uma_dev && r.total_bytes > 0) {
        // On strong UMA GPUs (AMD/Intel iGPU, Adreno, Apple Silicon Metal), clamp free pool by
        // live OS available RAM (including an explicit 0-byte cgroup ceiling) so unified allocations
        // never starve the OS or compositor.
        const auto mem_avail_opt = query_host_mem_available_opt();
        if (mem_avail_opt.has_value()) {
            r.effective_free_bytes = std::min(r.api_free_bytes, *mem_avail_opt);
        }
    }
    return r;
}

// Probes whether `dev` + `buft` natively supports MUL_MAT_ID(_EXT) for `(il, role)` at exact
// slot count `n_slots` and batch size `n_tokens`, preserving NVFP4 BF16 acc and prec_a4=false Q8 src1.
inline bool gpu_supports_mmid_role(ggml_backend_dev_t dev,
                            ggml_backend_buffer_type_t buft,
                            const ExpertSource & source,
                            std::size_t il,
                            Role role,
                            std::int64_t n_slots,
                            std::int64_t n_tokens) {
    if (!dev || !buft || n_slots <= 0 || n_tokens <= 0) {
        return true;
    }
    const auto blk = source.block(il, 0, role);
    const auto ws = source.scale_info(il, role, ScaleKind::weight);
    const auto xs = source.scale_info(il, role, ScaleKind::input);
    ggml_context * pctx = ggml_init({ggml_tensor_overhead() * 16, nullptr, true});
    if (!pctx) {
        throw Error(Failure::allocation, "failed to create MUL_MAT_ID support probe context");
    }
    const std::int64_t top_k = std::max<std::int64_t>(1, static_cast<std::int64_t>(source.layer_top_k(il)));
    ggml_tensor * pw = ggml_new_tensor_3d(pctx, blk.type, blk.shape[0], blk.shape[1], n_slots);
    ggml_tensor * px = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, blk.shape[0], 1, n_tokens);
    ggml_tensor * pids = ggml_new_tensor_2d(pctx, GGML_TYPE_I32, top_k, n_tokens);
    ggml_tensor * pws = nullptr;
    if (ws.present) {
        if (ws.is_scalar()) {
            pws = ggml_new_tensor_1d(pctx, GGML_TYPE_F32, 1);
        } else if (ws.rows_per_expert == 1) {
            pws = ggml_new_tensor_1d(pctx, GGML_TYPE_F32, n_slots);
        } else {
            pws = ggml_new_tensor_2d(pctx, GGML_TYPE_F32,
                                     static_cast<std::int64_t>(ws.rows_per_expert), n_slots);
        }
    }
    ggml_tensor * pxs = nullptr;
    if (xs.present) {
        pxs = xs.is_scalar()
            ? ggml_new_tensor_1d(pctx, GGML_TYPE_F32, 1)
            : ggml_new_tensor_1d(pctx, GGML_TYPE_F32, n_slots);
    }
    ggml_backend_buffer_t dummy_buf = ggml_backend_buft_alloc_buffer(buft, 0);
    if (dummy_buf) {
        pw->buffer = dummy_buf;
        if (pws) pws->buffer = dummy_buf;
        if (pxs) pxs->buffer = dummy_buf;
    }
    ggml_tensor * pop = ggml_mul_mat_id_ext(pctx, pw, px, pids, pws, pxs);
    if (blk.type == GGML_TYPE_NVFP4) {
        ggml_prec_set_acc(pop, GGML_PREC_BF16);
    }
    if (source.role_prec_a4_disabled(il, role)) {
        ggml_prec_set_src(pop, GGML_PREC_Q8, 1);
    }
    const bool supported = ggml_ext::OpBridge::supports_op(dev, pop);
    if (dummy_buf) {
        pw->buffer = nullptr;
        if (pws) pws->buffer = nullptr;
        if (pxs) pxs->buffer = nullptr;
        ggml_backend_buffer_free(dummy_buf);
    }
    ggml_free(pctx);
    return supported;
}

inline ggml_tensor make_device_byte_slice_view(ggml_tensor * base,
                                        std::size_t byte_offset,
                                        std::size_t nbytes) noexcept {
    ggml_tensor v{};
    v.type = GGML_TYPE_I8;
    v.buffer = base->view_src ? base->view_src->buffer : base->buffer;
    v.ne[0] = static_cast<std::int64_t>(nbytes);
    v.ne[1] = 1;
    v.ne[2] = 1;
    v.ne[3] = 1;
    v.nb[0] = 1;
    v.nb[1] = nbytes;
    v.nb[2] = nbytes;
    v.nb[3] = nbytes;
    v.op = GGML_OP_NONE;
    v.view_src = nullptr;
    v.view_offs = 0;
    v.data = static_cast<unsigned char *>(base->data) + byte_offset;
    return v;
}

inline std::uint32_t sat_add_u32(std::uint32_t a, std::uint32_t b) noexcept {
    const std::uint64_t sum = static_cast<std::uint64_t>(a) + static_cast<std::uint64_t>(b);
    return sum > UINT32_MAX ? UINT32_MAX : static_cast<std::uint32_t>(sum);
}

} // namespace hetero_detail
} // namespace ppr
