#include "ppr/llama_hetero.hpp"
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
#include <sstream>
#include <unistd.h>
#include <utility>
#ifdef __linux__
#include <sys/syscall.h>
#endif
#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace ppr {
namespace {

using Clock = std::chrono::steady_clock;

inline std::uint64_t steady_now_ns() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now().time_since_epoch()).count());
}

bool env_flag_enabled(const char * name) noexcept {
    const char * val = std::getenv(name);
    if (!val || !*val) {
        return false;
    }
    return std::strcmp(val, "1") == 0 || std::strcmp(val, "on") == 0 ||
           std::strcmp(val, "ON") == 0 || std::strcmp(val, "true") == 0 ||
           std::strcmp(val, "TRUE") == 0;
}

bool ascii_iequals(const char * a, const char * b) noexcept {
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

bool ascii_contains_icase(const std::string & haystack, const char * needle) noexcept {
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

std::size_t runtime_host_page_size() noexcept {
    const long ps = ::sysconf(_SC_PAGESIZE);
    return (ps >= 4096) ? static_cast<std::size_t>(ps) : 4096u;
}

bool env_flag_disabled(const char * name) noexcept {
    const char * val = std::getenv(name);
    if (!val || !*val) {
        return false;
    }
    return ascii_iequals(val, "0") || ascii_iequals(val, "off") || ascii_iequals(val, "false");
}

HeteroHsWarmerMode parse_hs_warmer_env(bool & out_explicit) {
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

std::optional<std::uint64_t> parse_pinned_hs_cap_env(bool & out_explicit) {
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

std::size_t align_up_sz(std::size_t value, std::size_t alignment) {
    if (alignment <= 1) {
        return value;
    }
    const std::size_t rem = value % alignment;
    return rem == 0 ? value : capacity_add(value, alignment - rem);
}

const char * vram_policy_name(HeteroVramPolicy policy) noexcept {
    return hetero_vram_policy_name(policy);
}

std::size_t max_role_bytes_in(const ExpertSource & source) {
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

std::size_t max_expert_stride_in(const ExpertSource & source) {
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

bool is_weak_igpu_description(std::string_view desc) noexcept {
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

std::optional<std::uint64_t> query_host_mem_available_opt() noexcept {
    // Respect cgroup v2 memory.max - memory.current on Linux, and Mach VM non-overlapping free+inactive on macOS.
    return inspect_host_memory().effective();
}

std::uint64_t query_linux_mem_available_bytes() noexcept {
    return query_host_mem_available_opt().value_or(0);
}

bool is_metal_uma_device(ggml_backend_dev_t dev) noexcept {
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

LiveVramReading query_effective_live_vram(ggml_backend_dev_t dev) noexcept {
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

// Default ColdExpertExecutor: zero-copy AVX-512/NEON quantized FFN directly over Host HS SlotPool.
class CpuColdExecutor final : public ColdExpertExecutor {
public:
    CpuColdExecutor(std::shared_ptr<const ExpertSource> source,
                    std::size_t max_pool_slots,
                    int threads,
                    std::size_t max_batch_tokens = 1)
        : source_(std::move(source)),
          threads_(std::max(1, threads)),
          max_batch_tokens_(std::clamp<std::size_t>(max_batch_tokens, 1, HeteroExperts::kMaxColdCpuBatchTokens)),
          graph_ctx_(nullptr, &ggml_free),
          threadpool_(nullptr, &ggml_threadpool_free) {
        constexpr std::size_t kGraphNodes = 32;
        constexpr std::size_t kTensorAlign = 64;
        const std::size_t ctx_bytes = ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(kGraphNodes, false);
        graph_ctx_.reset(ggml_init({ctx_bytes, nullptr, true}));
        if (!graph_ctx_) {
            throw Error(Failure::allocation, "CpuColdExecutor failed to create ggml_context");
        }

        auto tp_params = ggml_threadpool_params_default(threads_);
        tp_params.poll = 0; // Sleep cleanly between cold layers (zero spin against GPU driver / io_uring).
        threadpool_.reset(ggml_threadpool_new(&tp_params));
        if (!threadpool_) {
            throw Error(Failure::allocation, "CpuColdExecutor failed to create ggml_threadpool");
        }

        // Measure worst-case tensor & compute workspace sizes across all MoE layers for up to max_batch_tokens_.
        std::size_t max_tensor_bytes = 0;
        std::size_t max_work_bytes = 0;
        for (std::size_t l = 0; l < source_->layers(); ++l) {
            if (!source_->is_moe_layer(l)) {
                continue;
            }
            const auto layout = source_->layer_layout(l);
            const std::size_t top_k = source_->layer_top_k(l);
            ggml_reset(graph_ctx_.get());
            std::array<ggml_tensor *, 3> exps{nullptr, nullptr, nullptr};
            for (const auto role : roles) {
                if (!source_->has_role(l, role)) {
                    continue;
                }
                const auto blk = source_->block(l, 0, role);
                if (!cpu_supports_expert_type(blk.type)) {
                    throw Error(Failure::unsupported,
                                std::string("CpuColdExecutor does not support expert block type ") +
                                ggml_type_name(blk.type));
                }
                exps[static_cast<std::size_t>(role)] = ggml_new_tensor_3d(
                    graph_ctx_.get(), blk.type, blk.shape[0], blk.shape[1],
                    static_cast<std::int64_t>(max_pool_slots));
            }
            const auto scales = build_scale_tensors(graph_ctx_.get(), l, max_pool_slots, nullptr);
            ggml_tensor * in_ref = exps[0] ? exps[0] : exps[1];
            auto * x = ggml_new_tensor_3d(graph_ctx_.get(), GGML_TYPE_F32, in_ref->ne[0], 1,
                                          static_cast<std::int64_t>(max_batch_tokens_));
            auto * ids = ggml_new_tensor_2d(graph_ctx_.get(), GGML_TYPE_I32,
                                            static_cast<std::int64_t>(top_k),
                                            static_cast<std::int64_t>(max_batch_tokens_));
            std::size_t need_t = align_up_sz(ggml_nbytes(ids), kTensorAlign);
            auto make_mmid = [&](std::size_t r, ggml_tensor * cur_x) -> ggml_tensor * {
                auto * res = ggml_mul_mat_id_ext(graph_ctx_.get(), exps[r], cur_x, ids, scales[r][0], scales[r][1]);
                if (exps[r]->type == GGML_TYPE_NVFP4) {
                    ggml_prec_set_acc(res, GGML_PREC_BF16);
                }
                if (source_->role_prec_a4_disabled(l, static_cast<Role>(r))) {
                    ggml_prec_set_src(res, GGML_PREC_Q8, 1);
                }
                return res;
            };
            ggml_tensor * act = nullptr;
            if (layout == ExpertLayout::fused_gate_up_2role) {
                auto * gate_up = make_mmid(0, x);
                const std::int64_t n_ff = gate_up->ne[0] / 2;
                auto * gate = ggml_view_3d(graph_ctx_.get(), gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                                           gate_up->nb[1], gate_up->nb[2], 0);
                auto * up = ggml_view_3d(graph_ctx_.get(), gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                                         gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
                act = ggml_swiglu_split(graph_ctx_.get(), gate, up);
                need_t = capacity_add(need_t, align_up_sz(ggml_nbytes(gate_up), kTensorAlign));
                need_t = capacity_add(need_t, align_up_sz(ggml_nbytes(act), kTensorAlign));
            } else if (layout == ExpertLayout::ungated_2role) {
                auto * up = make_mmid(1, x);
                auto * relu = ggml_relu(graph_ctx_.get(), up);
                act = ggml_sqr(graph_ctx_.get(), relu);
                need_t = capacity_add(need_t, align_up_sz(ggml_nbytes(up), kTensorAlign));
                need_t = capacity_add(need_t, align_up_sz(ggml_nbytes(relu), kTensorAlign));
                need_t = capacity_add(need_t, align_up_sz(ggml_nbytes(act), kTensorAlign));
            } else {
                auto * gate = make_mmid(0, x);
                auto * up = make_mmid(1, x);
                act = ggml_swiglu_split(graph_ctx_.get(), gate, up);
                need_t = capacity_add(need_t, align_up_sz(ggml_nbytes(gate), kTensorAlign));
                need_t = capacity_add(need_t, align_up_sz(ggml_nbytes(up), kTensorAlign));
                need_t = capacity_add(need_t, align_up_sz(ggml_nbytes(act), kTensorAlign));
            }
            auto * out = make_mmid(2, act);
            need_t = capacity_add(need_t, align_up_sz(ggml_nbytes(out), kTensorAlign));
            max_tensor_bytes = std::max(max_tensor_bytes, need_t);

            auto * gf = ggml_new_graph_custom(graph_ctx_.get(), kGraphNodes, false);
            ggml_build_forward_expand(gf, out);
            const auto plan = ggml_graph_plan(gf, threads_, threadpool_.get());
            max_work_bytes = std::max(max_work_bytes, plan.work_size);
        }

        const std::size_t t_alloc = align_up_sz(capacity_add(max_tensor_bytes, 4096), 4096);
        const std::size_t w_alloc = align_up_sz(capacity_add(max_work_bytes, 65536), 4096);
        ledger_ = AllocationLedger::create(capacity_add(capacity_add(t_alloc, w_alloc), 65536));
        tensor_memory_ = ledger_->allocate(t_alloc);
        work_memory_ = ledger_->allocate(w_alloc);
    }

    ~CpuColdExecutor() override {
        // Join threadpool workers BEFORE freeing tensor_memory_ / work_memory_.
        threadpool_.reset();
    }

    int threads() const noexcept override { return threads_; }
    std::size_t max_batch_tokens() const noexcept override { return max_batch_tokens_; }

    void execute_subset(std::size_t layer,
                        const void * input_f32,
                        const SlotPool::DecodeLease & lease,
                        const std::int32_t * phys_slots,
                        const std::uint8_t * target_ranks,
                        std::size_t count,
                        void * output_f32,
                        std::size_t output_row_stride) override {
        if (count == 0) {
            return;
        }
        constexpr std::size_t kGraphNodes = 32;
        constexpr std::size_t kTensorAlign = 64;
        auto * ctx = graph_ctx_.get();
        ggml_reset(ctx);

        const auto layout = source_->layer_layout(layer);
        const auto & ptrs = lease.pool_role_ptrs();
        std::array<ggml_tensor *, 3> exps{nullptr, nullptr, nullptr};
        for (const auto role : roles) {
            if (!source_->has_role(layer, role)) {
                continue;
            }
            const auto blk = source_->block(layer, 0, role);
            auto * t = ggml_new_tensor_3d(ctx, blk.type, blk.shape[0], blk.shape[1],
                                          static_cast<std::int64_t>(lease.class_slots()));
            if (t->nb[1] != blk.row_bytes || t->nb[2] != blk.bytes) {
                throw Error(Failure::unsupported, "CpuColdExecutor tensor layout mismatch");
            }
            t->data = const_cast<void *>(ptrs[static_cast<std::size_t>(role)]);
            exps[static_cast<std::size_t>(role)] = t;
        }
        const auto scales = build_scale_tensors(ctx, layer, lease.class_slots(), &lease);

        ggml_tensor * in_ref = exps[0] ? exps[0] : exps[1];
        auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, in_ref->ne[0], 1, 1);
        x->data = const_cast<void *>(input_f32);
        auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, static_cast<std::int64_t>(count), 1);

        std::size_t off = 0;
        auto alloc_scratch = [&](ggml_tensor * t) {
            const std::size_t bytes = ggml_nbytes(t);
            if (off > tensor_memory_.size() || bytes > tensor_memory_.size() - off) {
                throw Error(Failure::insufficient_budget, "CpuColdExecutor tensor scratch exhausted");
            }
            t->data = static_cast<unsigned char *>(tensor_memory_.data()) + off;
            off += align_up_sz(bytes, kTensorAlign);
        };
        alloc_scratch(ids);

        auto make_mmid = [&](std::size_t r, ggml_tensor * cur_x) -> ggml_tensor * {
            auto * res = ggml_mul_mat_id_ext(ctx, exps[r], cur_x, ids, scales[r][0], scales[r][1]);
            if (exps[r]->type == GGML_TYPE_NVFP4) {
                ggml_prec_set_acc(res, GGML_PREC_BF16);
            }
            if (source_->role_prec_a4_disabled(layer, static_cast<Role>(r))) {
                ggml_prec_set_src(res, GGML_PREC_Q8, 1);
            }
            return res;
        };

        ggml_tensor * act = nullptr;
        if (layout == ExpertLayout::fused_gate_up_2role) {
            auto * gate_up = make_mmid(0, x);
            alloc_scratch(gate_up);
            const std::int64_t n_ff = gate_up->ne[0] / 2;
            auto * gate = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                                       gate_up->nb[1], gate_up->nb[2], 0);
            auto * up = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                                     gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
            act = ggml_swiglu_split(ctx, gate, up);
            alloc_scratch(act);
        } else if (layout == ExpertLayout::ungated_2role) {
            auto * up = make_mmid(1, x);
            alloc_scratch(up);
            auto * relu = ggml_relu(ctx, up);
            alloc_scratch(relu);
            act = ggml_sqr(ctx, relu);
            alloc_scratch(act);
        } else {
            auto * gate = make_mmid(0, x);
            auto * up = make_mmid(1, x);
            act = ggml_swiglu_split(ctx, gate, up);
            alloc_scratch(gate);
            alloc_scratch(up);
            alloc_scratch(act);
        }
        auto * out = make_mmid(2, act);
        alloc_scratch(out);

        std::memcpy(ids->data, phys_slots, count * sizeof(std::int32_t));

        auto * gf = ggml_new_graph_custom(ctx, kGraphNodes, false);
        ggml_build_forward_expand(gf, out);

        auto plan = ggml_graph_plan(gf, threads_, threadpool_.get());
        if (plan.work_size > work_memory_.size()) {
            throw Error(Failure::insufficient_budget, "CpuColdExecutor work buffer exhausted");
        }
        plan.work_data = static_cast<std::uint8_t *>(work_memory_.data());
        if (ggml_graph_compute(gf, &plan) != GGML_STATUS_SUCCESS) {
            throw Error(Failure::compute, "CpuColdExecutor ggml_graph_compute failed");
        }

        const std::size_t row_bytes = static_cast<std::size_t>(exps[2]->ne[1]) * sizeof(float);
        auto * dst = static_cast<unsigned char *>(output_f32);
        const auto * src = static_cast<const unsigned char *>(out->data);
        for (std::size_t i = 0; i < count; ++i) {
            std::memcpy(dst + static_cast<std::size_t>(target_ranks[i]) * output_row_stride,
                        src + i * out->nb[1], row_bytes);
        }
    }

    void execute(std::size_t layer,
                 const void * input_f32,
                 const SlotPool::DecodeLease & lease,
                 const std::int32_t * phys_slot_for_rank,
                 std::size_t top_k,
                 void * output_f32,
                 std::size_t output_row_stride) override {
        const auto blk_down = source_->block(layer, 0, Role::down);
        const std::size_t row_bytes = static_cast<std::size_t>(blk_down.shape[1]) * sizeof(float);
        auto * dst = static_cast<unsigned char *>(output_f32);
        std::vector<std::int32_t> slots;
        std::vector<std::uint8_t> ranks;
        slots.reserve(top_k);
        ranks.reserve(top_k);
        for (std::size_t r = 0; r < top_k; ++r) {
            if (phys_slot_for_rank[r] >= 0) {
                slots.push_back(phys_slot_for_rank[r]);
                ranks.push_back(static_cast<std::uint8_t>(r));
            } else {
                std::memset(dst + r * output_row_stride, 0, row_bytes);
            }
        }
        execute_subset(layer, input_f32, lease, slots.data(), ranks.data(), slots.size(),
                       output_f32, output_row_stride);
    }

    void execute_batch_subset(std::size_t layer,
                              const void * input_f32,
                              std::size_t n_tokens,
                              std::size_t input_row_stride,
                              const SlotPool::DecodeLease & lease,
                              const std::int32_t * phys_slot_matrix,
                              std::size_t top_k,
                              void * output_f32,
                              std::size_t output_rank_stride,
                              std::size_t output_token_stride) override {
        if (n_tokens == 0 || top_k == 0 || !phys_slot_matrix) {
            return;
        }
        if (n_tokens > max_batch_tokens_) {
            throw Error(Failure::invalid_group,
                        "CpuColdExecutor::execute_batch_subset n_tokens exceeds max_batch_tokens");
        }
        const std::size_t total_entries = n_tokens * top_k;
        bool any_active = false;
        for (std::size_t i = 0; i < total_entries; ++i) {
            if (phys_slot_matrix[i] >= 0) {
                any_active = true;
                break;
            }
        }
        if (!any_active) {
            return;
        }

        constexpr std::size_t kGraphNodes = 32;
        constexpr std::size_t kTensorAlign = 64;
        auto * ctx = graph_ctx_.get();
        ggml_reset(ctx);

        const auto layout = source_->layer_layout(layer);
        const auto & ptrs = lease.pool_role_ptrs();
        std::array<ggml_tensor *, 3> exps{nullptr, nullptr, nullptr};
        for (const auto role : roles) {
            if (!source_->has_role(layer, role)) {
                continue;
            }
            const auto blk = source_->block(layer, 0, role);
            auto * t = ggml_new_tensor_3d(ctx, blk.type, blk.shape[0], blk.shape[1],
                                          static_cast<std::int64_t>(lease.class_slots()));
            if (t->nb[1] != blk.row_bytes || t->nb[2] != blk.bytes) {
                throw Error(Failure::unsupported, "CpuColdExecutor tensor layout mismatch");
            }
            t->data = const_cast<void *>(ptrs[static_cast<std::size_t>(role)]);
            exps[static_cast<std::size_t>(role)] = t;
        }
        const auto scales = build_scale_tensors(ctx, layer, lease.class_slots(), &lease);

        ggml_tensor * in_ref = exps[0] ? exps[0] : exps[1];
        auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, in_ref->ne[0], 1,
                                      static_cast<std::int64_t>(n_tokens));
        x->nb[2] = input_row_stride;
        x->nb[3] = x->nb[2] * static_cast<std::size_t>(n_tokens);
        x->data = const_cast<void *>(input_f32);
        auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32,
                                        static_cast<std::int64_t>(top_k),
                                        static_cast<std::int64_t>(n_tokens));

        std::size_t off = 0;
        auto alloc_scratch = [&](ggml_tensor * t) {
            const std::size_t bytes = ggml_nbytes(t);
            if (off > tensor_memory_.size() || bytes > tensor_memory_.size() - off) {
                throw Error(Failure::insufficient_budget, "CpuColdExecutor batch tensor scratch exhausted");
            }
            t->data = static_cast<unsigned char *>(tensor_memory_.data()) + off;
            off += align_up_sz(bytes, kTensorAlign);
        };
        alloc_scratch(ids);

        auto make_mmid = [&](std::size_t r, ggml_tensor * cur_x) -> ggml_tensor * {
            auto * res = ggml_mul_mat_id_ext(ctx, exps[r], cur_x, ids, scales[r][0], scales[r][1]);
            if (exps[r]->type == GGML_TYPE_NVFP4) {
                ggml_prec_set_acc(res, GGML_PREC_BF16);
            }
            if (source_->role_prec_a4_disabled(layer, static_cast<Role>(r))) {
                ggml_prec_set_src(res, GGML_PREC_Q8, 1);
            }
            return res;
        };

        ggml_tensor * act = nullptr;
        if (layout == ExpertLayout::fused_gate_up_2role) {
            auto * gate_up = make_mmid(0, x);
            alloc_scratch(gate_up);
            const std::int64_t n_ff = gate_up->ne[0] / 2;
            auto * gate = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                                       gate_up->nb[1], gate_up->nb[2], 0);
            auto * up = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                                     gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
            act = ggml_swiglu_split(ctx, gate, up);
            alloc_scratch(act);
        } else if (layout == ExpertLayout::ungated_2role) {
            auto * up = make_mmid(1, x);
            alloc_scratch(up);
            auto * relu = ggml_relu(ctx, up);
            alloc_scratch(relu);
            act = ggml_sqr(ctx, relu);
            alloc_scratch(act);
        } else {
            auto * gate = make_mmid(0, x);
            auto * up = make_mmid(1, x);
            act = ggml_swiglu_split(ctx, gate, up);
            alloc_scratch(gate);
            alloc_scratch(up);
            alloc_scratch(act);
        }
        auto * out = make_mmid(2, act);
        alloc_scratch(out);

        std::memcpy(ids->data, phys_slot_matrix, total_entries * sizeof(std::int32_t));

        auto * gf = ggml_new_graph_custom(ctx, kGraphNodes, false);
        ggml_build_forward_expand(gf, out);

        auto plan = ggml_graph_plan(gf, threads_, threadpool_.get());
        if (plan.work_size > work_memory_.size()) {
            throw Error(Failure::insufficient_budget, "CpuColdExecutor batch work buffer exhausted");
        }
        plan.work_data = static_cast<std::uint8_t *>(work_memory_.data());
        if (ggml_graph_compute(gf, &plan) != GGML_STATUS_SUCCESS) {
            throw Error(Failure::compute, "CpuColdExecutor batch ggml_graph_compute failed");
        }

        const std::size_t row_bytes = static_cast<std::size_t>(exps[2]->ne[1]) * sizeof(float);
        auto * dst = static_cast<unsigned char *>(output_f32);
        const auto * src = static_cast<const unsigned char *>(out->data);
        for (std::size_t t = 0; t < n_tokens; ++t) {
            for (std::size_t r = 0; r < top_k; ++r) {
                if (phys_slot_matrix[t * top_k + r] >= 0) {
                    std::memcpy(dst + t * output_token_stride + r * output_rank_stride,
                                src + t * out->nb[2] + r * out->nb[1],
                                row_bytes);
                }
            }
        }
    }

private:
    std::array<std::array<ggml_tensor *, 2>, 3> build_scale_tensors(
        ggml_context * ctx,
        std::size_t layer,
        std::size_t slots,
        const SlotPool::DecodeLease * lease) {
        std::array<std::array<ggml_tensor *, 2>, 3> out{};
        if (!source_->has_expert_scale() && !source_->has_expert_input_scale()) {
            return out;
        }
        for (const auto role : roles) {
            if (!source_->has_role(layer, role)) {
                continue;
            }
            const auto r = static_cast<std::size_t>(role);
            for (const auto kind : {ScaleKind::weight, ScaleKind::input}) {
                const auto k = static_cast<std::size_t>(kind);
                const auto sinfo = source_->scale_info(layer, role, kind);
                if (!sinfo.present) {
                    continue;
                }
                ggml_tensor * st = nullptr;
                if (sinfo.is_scalar()) {
                    st = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                    if (lease) {
                        st->data = const_cast<float *>(source_->scale_data(layer, role, kind));
                    }
                } else {
                    const std::size_t rows = sinfo.rows_per_expert;
                    st = (rows == 1)
                        ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, static_cast<std::int64_t>(slots))
                        : ggml_new_tensor_2d(ctx, GGML_TYPE_F32,
                                             static_cast<std::int64_t>(rows),
                                             static_cast<std::int64_t>(slots));
                    if (lease) {
                        auto & buf = slot_scale_scratch_[r][k];
                        const std::size_t need = slots * rows;
                        if (buf.size() < need) {
                            buf.resize(need, 0.0f);
                        }
                        for (std::size_t i = 0; i < lease->count(); ++i) {
                            const std::size_t ps = lease->physical_slot(i);
                            const std::size_t eid = static_cast<std::size_t>(lease->expert_id(i));
                            const float * sp = source_->expert_scale_ptr(layer, eid, role, kind);
                            std::memcpy(buf.data() + ps * rows, sp, rows * sizeof(float));
                        }
                        st->data = buf.data();
                    }
                }
                out[r][k] = st;
            }
        }
        return out;
    }

    std::shared_ptr<const ExpertSource> source_;
    int threads_ = 1;
    std::size_t max_batch_tokens_ = 1;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> graph_ctx_;
    std::unique_ptr<ggml_threadpool, decltype(&ggml_threadpool_free)> threadpool_;
    std::shared_ptr<AllocationLedger> ledger_;
    AllocationLedger::Allocation tensor_memory_;
    AllocationLedger::Allocation work_memory_;
    std::array<std::array<std::vector<float>, 2>, 3> slot_scale_scratch_;
};

// Probes whether `dev` + `buft` natively supports MUL_MAT_ID(_EXT) for `(il, role)` at exact
// slot count `n_slots` and batch size `n_tokens`, preserving NVFP4 BF16 acc and prec_a4=false Q8 src1.
bool gpu_supports_mmid_role(ggml_backend_dev_t dev,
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
    const bool supported = ggml_backend_dev_supports_op(dev, pop);
    if (dummy_buf) {
        pw->buffer = nullptr;
        if (pws) pws->buffer = nullptr;
        if (pxs) pxs->buffer = nullptr;
        ggml_backend_buffer_free(dummy_buf);
    }
    ggml_free(pctx);
    return supported;
}

} // namespace

std::unique_ptr<ColdExpertExecutor> create_cpu_cold_executor(
    std::shared_ptr<const ExpertSource> source,
    std::size_t max_pool_slots,
    int threads,
    std::size_t max_batch_tokens) {
    return std::make_unique<CpuColdExecutor>(
        std::move(source), max_pool_slots, threads, max_batch_tokens);
}

std::uint64_t compute_auto_host_hs_budget_bytes(std::uint64_t mem_avail_bytes,
                                                std::uint64_t paged_expert_bytes,
                                                std::uint64_t staging_bytes,
                                                bool desktop_active) noexcept {
    if (mem_avail_bytes == 0 || paged_expert_bytes == 0) {
        return 0;
    }
    const std::uint64_t min_reserve = std::min<std::uint64_t>(
        desktop_active ? (4ULL << 30) : (2ULL << 30), mem_avail_bytes / 4ULL);
    const std::uint64_t frac_reserve = mem_avail_bytes / 7ULL; // ~14.3% safety margin (~11.7 GiB at 82 GiB avail)
    const std::uint64_t fixed_overhead = staging_bytes + (512ULL << 20);
    const std::uint64_t total_reserve = std::max(min_reserve, frac_reserve) + fixed_overhead;
    if (mem_avail_bytes <= total_reserve) {
        return 0;
    }
    const std::uint64_t usable = mem_avail_bytes - total_reserve;
    // Never over-allocate beyond paged expert payload (+2% + 64 MiB alignment slack).
    const std::uint64_t max_needed =
        paged_expert_bytes + (paged_expert_bytes / 50ULL) + (64ULL << 20);
    const std::uint64_t raw = std::min(usable, max_needed);
    constexpr std::uint64_t kGranularity = 16ULL << 20;
    return (raw / kGranularity) * kGranularity;
}

HeteroExperts::HeteroExperts(std::shared_ptr<const ExpertSource> source,
                             ggml_backend_t gpu_backend,
                             ggml_backend_buffer_type_t gpu_buft,
                             const HeteroExpertConfig & config)
    : HeteroExperts(
          source,
          std::vector<HeteroDeviceSpec>{HeteroDeviceSpec{gpu_backend, gpu_buft, 0}},
          std::vector<std::size_t>(source ? source->layers() : 0, 0),
          config) {}

HeteroExperts::HeteroExperts(std::shared_ptr<const ExpertSource> source,
                             std::vector<HeteroDeviceSpec> device_specs,
                             std::vector<std::size_t> layer_owner,
                             const HeteroExpertConfig & config)
    : source_(std::move(source)),
      config_(config),
      layer_owner_(std::move(layer_owner)) {
    try {
        if (!source_ || device_specs.empty()) {
            throw Error(Failure::invalid_group,
                        "HeteroExperts requires a valid ExpertSource and at least 1 GPU backend");
        }
        const std::size_t n_layers = source_->layers();
        const std::size_t n_devices = device_specs.size();
        if (layer_owner_.size() != n_layers) {
            throw Error(Failure::invalid_group,
                        "HeteroExperts layer_owner size (" + std::to_string(layer_owner_.size()) +
                        ") does not match model layers (" + std::to_string(n_layers) + ")");
        }
        for (std::size_t il = 0; il < n_layers; ++il) {
            if (!source_->is_moe_layer(il)) {
                layer_owner_[il] = kMissing;
                continue;
            }
            if (layer_owner_[il] >= n_devices) {
                throw Error(Failure::invalid_group,
                            "HeteroExperts MoE layer " + std::to_string(il) +
                            " has invalid owner GPU index " + std::to_string(layer_owner_[il]) +
                            " (expected 0.." + std::to_string(n_devices - 1) +
                            "; all MoE layers must reside on GPU backends in multi-GPU layer-split mode)");
            }
        }

        // Resolve virtual_to_phys mapping (identity when omitted; validated for looped architectures).
        if (config_.virtual_to_phys.empty()) {
            virtual_to_phys_.resize(n_layers);
            for (std::size_t il = 0; il < n_layers; ++il) {
                virtual_to_phys_[il] = il;
            }
        } else {
            virtual_to_phys_ = config_.virtual_to_phys;
            for (std::size_t v = 0; v < virtual_to_phys_.size(); ++v) {
                if (virtual_to_phys_[v] >= n_layers) {
                    throw Error(Failure::invalid_group,
                                "HeteroExperts virtual_to_phys[" + std::to_string(v) +
                                "] = " + std::to_string(virtual_to_phys_[v]) +
                                " out of physical layer range (" + std::to_string(n_layers) + ")");
                }
            }
        }
        const std::size_t n_virt_layers = virtual_to_phys_.size();
        first_moe_virt_layer_ = kMissing;
        for (std::size_t v = 0; v < n_virt_layers; ++v) {
            if (source_->is_moe_layer(virtual_to_phys_[v])) {
                first_moe_virt_layer_ = v;
                break;
            }
        }

        // Probe every participating GPU backend and classify topology fail-closed.
        max_cold_batch_tokens_ = std::clamp<std::size_t>(
            config_.n_seq_max > 0 ? config_.n_seq_max : 1, 1, kMaxColdCpuBatchTokens);
        devices_.resize(n_devices);
        effective_max_chunks_.assign(n_devices, kDefaultMaxDeviceChunkBytes);
        total_owned_expert_bytes_ = 0;
        all_strong_uma_ = true;
        phys_is_resident_.assign(n_layers, false);

        for (std::size_t d = 0; d < n_devices; ++d) {
            const auto & spec = device_specs[d];
            if (!spec.backend || !spec.buft) {
                throw Error(Failure::invalid_group,
                            "HeteroExperts GPU backend/buft is null for device slot " + std::to_string(d));
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(spec.backend);
            if (!dev) {
                throw Error(Failure::unsupported,
                            "HeteroExperts GPU backend " + std::to_string(d) + " has no associated ggml device");
            }
            const enum ggml_backend_dev_type dev_type = ggml_backend_dev_type(dev);
            const bool is_metal_uma = is_metal_uma_device(dev);
            const bool is_discrete = !is_metal_uma && (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU);
            const bool is_igpu = is_metal_uma || (dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU);
            const LiveVramReading init_vram = query_effective_live_vram(dev);

            const std::string dev_desc = ggml_backend_dev_description(dev)
                ? ggml_backend_dev_description(dev)
                : (ggml_backend_dev_name(dev) ? ggml_backend_dev_name(dev) : "gpu");
            const std::string be_name = ggml_backend_name(spec.backend) ? ggml_backend_name(spec.backend) : "gpu";

            const bool is_strong_uma =
                is_igpu && init_vram.total_bytes >= (4ULL << 30) && !is_weak_igpu_description(dev_desc);

            if (!is_discrete && !is_strong_uma && !config_.allow_integrated_gpu) {
                throw Error(Failure::unsupported,
                            std::string("HeteroExperts refuses weak/non-GPU device '") +
                            dev_desc +
                            "'; select discrete GPU(s) or strong UMA GPU explicitly");
            }

            const bool is_vulkan = (be_name.rfind("Vulkan", 0) == 0 || be_name.rfind("vulkan", 0) == 0);
            constexpr std::uint64_t kVulkanMaxChunkBytes = 0xfffffffcULL; // 4 GiB - 4
            const std::size_t buft_max = ggml_backend_buft_get_max_size(spec.buft);
            std::uint64_t effective_max_chunk = kDefaultMaxDeviceChunkBytes;
            if (buft_max > 0) {
                effective_max_chunk = std::min<std::uint64_t>(effective_max_chunk, buft_max);
            }
            if (is_vulkan) {
                effective_max_chunk = std::min<std::uint64_t>(effective_max_chunk, kVulkanMaxChunkBytes);
                ggml_backend_dev_props dev_props{};
                ggml_backend_dev_get_props(dev, &dev_props);
                const std::string pci_id = dev_props.device_id ? dev_props.device_id : "";
                const std::uint64_t vk_sbr = vulkan_device_max_storage_buffer_range(
                    spec.device_index, dev_desc, pci_id);
                if (vk_sbr > 0) {
                    effective_max_chunk = std::min<std::uint64_t>(effective_max_chunk, vk_sbr);
                }
            }
            effective_max_chunks_[d] = effective_max_chunk;

            auto & ds = devices_[d];
            ds.gpu_backend = spec.backend;
            ds.gpu_buft = spec.buft;
            ds.device_index = spec.device_index;
            ds.is_metal_uma = is_metal_uma_device(dev);
            ds.device_info.backend_name = be_name;
            ds.device_info.device_name = dev_desc;
            ds.device_info.arch_name = ggml_backend_dev_name(dev) ? ggml_backend_dev_name(dev) : "";
            ds.device_info.device_index = spec.device_index;
            ds.device_info.total_vram_bytes = init_vram.total_bytes;
            ds.device_info.free_vram_bytes = init_vram.effective_free_bytes;
            ds.device_info.max_chunk_bytes = effective_max_chunk;
            ds.device_info.discrete_gpu = is_discrete;
            ds.device_info.topology = is_discrete
                ? DeviceTopologyClass::discrete_gpu
                : (is_strong_uma
                       ? DeviceTopologyClass::strong_uma_gpu
                       : (config_.allow_integrated_gpu ? DeviceTopologyClass::discrete_gpu
                                                       : DeviceTopologyClass::weak_igpu));
            if (ds.device_info.topology != DeviceTopologyClass::strong_uma_gpu) {
                all_strong_uma_ = false;
            }
            ds.dev_stats.device_index = spec.device_index;
            ds.dev_stats.backend_name = be_name;
            ds.dev_stats.device_name = dev_desc;
            ds.dev_stats.topology = ds.device_info.topology;
        }

        // Partition owned layers and expert byte weights per GPU.
        for (std::size_t il = 0; il < n_layers; ++il) {
            if (!source_->is_moe_layer(il)) {
                continue;
            }
            const std::size_t d = layer_owner_[il];
            devices_[d].owned_layers.push_back(il);
            std::uint64_t layer_stride = 0;
            for (const auto role : roles) {
                if (source_->has_role(il, role)) {
                    layer_stride = capacity_add(layer_stride, source_->block(il, 0, role).bytes);
                }
            }
            const std::uint64_t layer_total = capacity_mul(layer_stride, source_->layer_experts(il));
            devices_[d].owned_expert_bytes = capacity_add(devices_[d].owned_expert_bytes, layer_total);
            total_owned_expert_bytes_ = capacity_add(total_owned_expert_bytes_, layer_total);
        }
        for (auto & ds : devices_) {
            ds.dev_stats.owned_layers = ds.owned_layers.size();
        }

        // Resolve all Type C runtime knobs uniformly through RuntimeOptions / ResolvedRuntimeConfig
        // (CLI > --config > --config-dir > env > auto_preset > default).
        const RuntimeOptions * scoped_rt = active_local_runtime_options();
        ResolvedRuntimeConfig rt;
        if (scoped_rt) {
            rt = resolve_runtime_config(*scoped_rt, /*resolve_io_backend=*/true);
        } else {
            AutoPresetContext auto_ctx;
            auto_ctx.enabled = true;
            auto_ctx.topology = devices_[0].device_info.topology;
            auto_ctx.env_class = (auto_ctx.topology == DeviceTopologyClass::strong_uma_gpu)
                ? EnvClass::type_b
                : (auto_ctx.topology == DeviceTopologyClass::discrete_gpu
                    ? EnvClass::type_c
                    : EnvClass::cpu_fallback);
            auto_ctx.backend = BackendPreference::auto_select;
            rt = resolve_runtime_config(RuntimeConfigLayers{}, auto_ctx, /*resolve_io_backend=*/true);
        }

        // Enforce explicit GPU backend preference (e.g. PPR_BACKEND=metal / cuda / hip / vulkan)
        // consistently across llama-server, llama-cli, and ppr-replay before allocating any resources.
        if (rt.backend != BackendPreference::auto_select && rt.backend != BackendPreference::cpu) {
            auto backend_matches = [](BackendPreference want, const std::string & bname) -> bool {
                switch (want) {
                    case BackendPreference::vulkan:
                        return ascii_contains_icase(bname, "vulkan");
                    case BackendPreference::hip:
                        return ascii_contains_icase(bname, "rocm") || ascii_contains_icase(bname, "hip");
                    case BackendPreference::cuda:
                        return ascii_contains_icase(bname, "cuda") &&
                               !ascii_contains_icase(bname, "rocm") &&
                               !ascii_contains_icase(bname, "hip");
                    case BackendPreference::metal:
                        return ascii_contains_icase(bname, "mtl") || ascii_contains_icase(bname, "metal");
                    default:
                        return true;
                }
            };
            for (const auto & ds : devices_) {
                if (!backend_matches(rt.backend, ds.device_info.backend_name)) {
                    throw Error(Failure::unsupported,
                                std::string("requested backend '") + backend_preference_name(rt.backend) +
                                "' does not match active GPU backend '" + ds.device_info.backend_name + "'");
                }
            }
        }
        auto_opt_enabled_ = (rt.auto_opt == AutoOptMode::on);

        if (config_.desktop_guard == DesktopVramGuardMode::auto_detect) {
            config_.desktop_guard = rt.desktop_vram_guard;
        }
        // Single-source budget contract: never re-read env vars when caller already resolved
        // RuntimeOptions (scoped_rt) or explicitly supplied a budget (including explicit 0).
        if (!scoped_rt && !config_.vram_cs_budget_explicit && config_.vram_cs_budget_bytes == 0) {
            if (const auto env_cs = parse_optional_u64_env_with_alias(
                    "PPR_CS_BUDGET", "PPR_VRAM_CS_BUDGET", 0, std::numeric_limits<std::uint64_t>::max())) {
                config_.vram_cs_budget_bytes = *env_cs;
                config_.vram_cs_budget_explicit = true;
            }
        }
        if (!scoped_rt && !config_.host_hs_budget_explicit && config_.host_hs_budget_bytes == 0) {
            if (const auto env_hs = parse_optional_u64_env_with_alias(
                    "PPR_HS_BUDGET", "PPR_HOST_HS_BUDGET", 0, std::numeric_limits<std::uint64_t>::max())) {
                config_.host_hs_budget_bytes = *env_hs;
                config_.host_hs_budget_explicit = true;
            }
        }
        if (scoped_rt || rt.sources.hetero_vram_policy != ConfigSource::default_value) {
            config_.vram_policy = rt.hetero_vram_policy;
        }
        if (scoped_rt || rt.sources.hetero_cold_cpu != ConfigSource::default_value) {
            config_.cold_cpu_mode = rt.hetero_cold_cpu;
        }
        if (scoped_rt || rt.sources.hetero_prefetch != ConfigSource::default_value) {
            config_.lookahead_prefetch = rt.hetero_prefetch;
        }
        if (scoped_rt || rt.sources.hetero_max_promo_per_layer != ConfigSource::default_value) {
            config_.max_promotions_per_layer = rt.hetero_max_promo_per_layer;
        }
        if (scoped_rt || rt.sources.hetero_promo_hysteresis != ConfigSource::default_value) {
            config_.vram_promo_hysteresis = rt.hetero_promo_hysteresis;
        }
        if (scoped_rt || rt.sources.hetero_promo_grace != ConfigSource::default_value) {
            config_.vram_promo_grace_steps = rt.hetero_promo_grace;
        }
        if (scoped_rt || rt.sources.hetero_evict_cooldown != ConfigSource::default_value) {
            config_.vram_evict_cooldown_steps = rt.hetero_evict_cooldown;
        }
        if (scoped_rt || rt.sources.hetero_hs_tiering != ConfigSource::default_value) {
            config_.hs_cold_warm_tiering = (rt.hetero_hs_tiering != HeteroHsTieringMode::off);
        }
        if (scoped_rt || rt.sources.hetero_resident_mode != ConfigSource::default_value) {
            config_.enable_resident_layers = rt.hetero_resident_mode;
        }
        if (scoped_rt || rt.sources.hetero_resident_routes != ConfigSource::default_value) {
            config_.resident_route_observation = rt.hetero_resident_routes;
        }
        if (scoped_rt || rt.sources.hetero_adaptive_ubatch != ConfigSource::default_value) {
            config_.adaptive_ubatch = rt.hetero_adaptive_ubatch;
        }
        if (scoped_rt || rt.sources.hetero_driver_reserve != ConfigSource::default_value) {
            config_.driver_misc_reserve_bytes = rt.hetero_driver_reserve;
        }
        if (rt.hetero_io_threads > 0) {
            config_.io_threads = rt.hetero_io_threads;
        } else if (config_.io_threads == 0) {
            const unsigned hc = std::thread::hardware_concurrency();
            const std::size_t max_auto_io = (!devices_.empty() && devices_[0].is_metal_uma) ? 4u : 8u;
            config_.io_threads = std::clamp<std::size_t>(hc > 0 ? (hc / 2) : 4, 1, max_auto_io);
        }
        if (rt.hetero_cold_threads > 0) {
            config_.cold_cpu_threads = std::clamp(rt.hetero_cold_threads, 1, 64);
        } else if (config_.cold_cpu_threads > 0) {
            // Respect explicit C++ caller value identically to env/CLI explicit value.
            config_.cold_cpu_threads = std::clamp(config_.cold_cpu_threads, 1, 64);
        } else {
            // Empirical sweet spot for DRAM-bound small-batch Cold-CPU GEMV (auto only):
            // <= 6 threads for single-stream (-np 1), <= 8 threads for multi-concurrency (-np >= 2).
            const int thread_cap = (config_.n_seq_max > 1) ? 8 : 6;
            const unsigned hc = std::thread::hardware_concurrency();
            const int default_n = hc > 0 ? static_cast<int>(hc / 2) : 4;
            config_.cold_cpu_threads = std::clamp(default_n > 2 ? (default_n - 2) : default_n, 1, thread_cap);
        }
        uma_host_hs_override_ = rt.hetero_uma_host_hs;
        use_io_uring_ = (rt.io_engine_effective == IoEngine::io_uring);
        uring_qd_ = std::clamp<std::size_t>(rt.io_uring_qd > 0 ? rt.io_uring_qd : 32, 4, 128);
        if (config_.direct_io_mode.has_value()) {
            direct_io_mode_ = *config_.direct_io_mode;
        } else if (scoped_rt || rt.sources.io_uring_direct != ConfigSource::default_value) {
            direct_io_mode_ = rt.io_uring_direct;
        } else {
            direct_io_mode_ = source_->direct_io_mode();
        }
        if (!source_->has_direct_io()) {
            direct_io_mode_ = IoDirectMode::off;
        }
        if (!rt.linear_predictor.empty()) {
            ss_prefetch_cfg_.weights_path = rt.linear_predictor;
            ss_prefetch_cfg_.io_engine = rt.io_engine_requested;
            // Use hetero defaults (tau=0.80, max_per_layer=2, gate=auto, max_inflight=24 MiB, threads=0)
            // unless the user explicitly overrode the knob via CLI/.cfg/env.
            const bool has_tau = (scoped_rt && scoped_rt->linear_predictor_tau.has_value()) ||
                                 rt.sources.linear_predictor_tau != ConfigSource::default_value;
            const bool has_max_k = (scoped_rt && scoped_rt->linear_predictor_max_per_layer.has_value()) ||
                                   rt.sources.linear_predictor_max_per_layer != ConfigSource::default_value;
            const bool has_gate = (scoped_rt && scoped_rt->linear_predictor_gate.has_value()) ||
                                  rt.sources.linear_predictor_gate != ConfigSource::default_value;
            const bool has_eval = (scoped_rt && scoped_rt->linear_predictor_eval_steps.has_value()) ||
                                  rt.sources.linear_predictor_eval_steps != ConfigSource::default_value;
            const bool has_hit = (scoped_rt && scoped_rt->linear_predictor_min_hit_rate.has_value()) ||
                                 rt.sources.linear_predictor_min_hit_rate != ConfigSource::default_value;
            const bool has_io = (scoped_rt && scoped_rt->linear_predictor_min_io_share.has_value()) ||
                                rt.sources.linear_predictor_min_io_share != ConfigSource::default_value;
            const bool has_win = (scoped_rt && scoped_rt->linear_predictor_window_ratio.has_value()) ||
                                 rt.sources.linear_predictor_window_ratio != ConfigSource::default_value;
            const bool has_ctx = (scoped_rt && scoped_rt->linear_predictor_min_ctx.has_value()) ||
                                 rt.sources.linear_predictor_min_ctx != ConfigSource::default_value;
            ss_prefetch_cfg_.tau = has_tau ? rt.linear_predictor_tau : 0.80;
            ss_prefetch_cfg_.max_per_layer = has_max_k ? rt.linear_predictor_max_per_layer : 2;
            ss_prefetch_cfg_.gate_mode = has_gate ? rt.linear_predictor_gate : LinearPredictorGateMode::auto_gate;
            ss_prefetch_cfg_.max_inflight_mib = rt.ss_prefetch_max_inflight_mib;
            ss_prefetch_cfg_.worker_threads = rt.ss_prefetch_threads;
            if (has_eval) ss_prefetch_cfg_.eval_steps = rt.linear_predictor_eval_steps;
            if (has_hit) ss_prefetch_cfg_.min_hit_rate = rt.linear_predictor_min_hit_rate;
            if (has_io) ss_prefetch_cfg_.min_io_share = rt.linear_predictor_min_io_share;
            if (has_win) ss_prefetch_cfg_.window_ratio = rt.linear_predictor_window_ratio;
            if (has_ctx) ss_prefetch_cfg_.min_ctx = rt.linear_predictor_min_ctx;
        }

        layer_decode_stats_.assign(source_->layers(), {});
        if (config_.hs_warmer_mode.has_value()) {
            hs_warmer_mode_ = *config_.hs_warmer_mode;
            hs_warmer_explicit_ = true;
        } else {
            hs_warmer_mode_ = parse_hs_warmer_env(hs_warmer_explicit_);
            if (!hs_warmer_explicit_ && !auto_opt_enabled_) {
                hs_warmer_mode_ = HeteroHsWarmerMode::off;
            }
        }
        if (config_.pinned_hs_cap_bytes.has_value()) {
            pinned_hs_cap_bytes_ = config_.pinned_hs_cap_bytes;
            pinned_hs_explicit_ = true;
        } else {
            pinned_hs_cap_bytes_ = parse_pinned_hs_cap_env(pinned_hs_explicit_);
            if (!pinned_hs_explicit_ && !auto_opt_enabled_) {
                pinned_hs_cap_bytes_ = 0ULL;
            }
        }
        {
            std::string sig_out = config_.dump_router_signals_path;
            if (sig_out.empty()) {
                if (const char * env_sig = std::getenv("PPR_HETERO_DUMP_ROUTER_SIGNALS"); env_sig && *env_sig) {
                    sig_out = env_sig;
                }
            }
            if (!sig_out.empty()) {
                std::size_t max_experts = 0;
                for (std::size_t pl = 0; pl < source_->layers(); ++pl) {
                    if (source_->is_moe_layer(pl)) {
                        max_experts = std::max(max_experts, source_->layer_experts(pl));
                    }
                }
                router_signal_recorder_ = std::make_unique<RouterSignalFileRecorder>(
                    sig_out,
                    static_cast<std::uint32_t>(virtual_to_phys_.size()),
                    static_cast<std::uint32_t>(max_experts),
                    static_cast<std::uint32_t>(source_->top_k()));
                router_signal_tap_.add_observer(router_signal_recorder_.get());
            }
        }
        if (const char * trace_out = std::getenv("PPR_HETERO_TRACE_OUT"); trace_out && *trace_out) {
            trace_out_path_ = trace_out;
        }
        stage_trace_enabled_ = env_flag_enabled("PPR_HETERO_STAGE_TRACE") || !trace_out_path_.empty();
        stats_.stage_trace_enabled = stage_trace_enabled_;
        if (stage_trace_enabled_) {
            trace_origin_ns_ = steady_now_ns();
            if (!trace_out_path_.empty()) {
                trace_events_.reserve(4096);
            }
        }
        roctx_enabled_ = env_flag_enabled("PPR_HETERO_TRACE_ROCTX");
        if (roctx_enabled_) {
            auto load_sym = [](void * h, const char * sym) -> void * {
                return dlsym(h, sym);
            };
            void * p_push = load_sym(RTLD_DEFAULT, "roctxRangePushA");
            void * p_pop = load_sym(RTLD_DEFAULT, "roctxRangePop");
            void * p_mark = load_sym(RTLD_DEFAULT, "roctxMarkA");
            if (!p_push || !p_pop) {
                const char * candidates[] = { "libroctx64.so.4", "libroctx64.so", "librocprofiler-sdk-roctx.so.1", "librocprofiler-sdk-roctx.so" };
                for (const char * lib : candidates) {
                    roctx_dl_handle_ = dlopen(lib, RTLD_LAZY | RTLD_LOCAL);
                    if (roctx_dl_handle_) {
                        p_push = load_sym(roctx_dl_handle_, "roctxRangePushA");
                        p_pop = load_sym(roctx_dl_handle_, "roctxRangePop");
                        p_mark = load_sym(roctx_dl_handle_, "roctxMarkA");
                        if (p_push && p_pop) {
                            break;
                        }
                        dlclose(roctx_dl_handle_);
                        roctx_dl_handle_ = nullptr;
                    }
                }
            }
            if (p_push && p_pop) {
                roctx_range_push_fn_ = reinterpret_cast<int (*)(const char *)>(p_push);
                roctx_range_pop_fn_ = reinterpret_cast<int (*)()>(p_pop);
                roctx_mark_fn_ = reinterpret_cast<void (*)(const char *)>(p_mark);
            } else {
                roctx_enabled_ = false;
            }
        }

        resolved_probe_ = config_.desktop_probe_override
            ? *config_.desktop_probe_override
            : probe_desktop_environment();
        resolved_guard_ = resolve_desktop_vram_guard(
            config_.desktop_guard, resolved_probe_, config_.safety_headroom_bytes);

        if (resolved_guard_.unsafe_override_warning) {
            std::fprintf(stderr,
                         "[ppr-hetero] WARNING: desktop-vram-guard=off while desktop session is active (%s); "
                         "VRAM exhaustion may crash Wayland/X11 compositor\n",
                         resolved_probe_.reason.c_str());
        }

        // Create tiny host slot_map tensors upfront (~24 KiB for 48L) so probe dry-runs and
        // finalized paged graphs share identical slot_map addresses.
        host_ctx_ = ggml_init({ggml_tensor_overhead() * (n_virt_layers + 8), nullptr, true});
        if (!host_ctx_) {
            throw Error(Failure::allocation, "failed to create HeteroExperts host ggml_context");
        }
        slot_maps_.assign(n_virt_layers, nullptr);
        host_slot_map_ptrs_.assign(n_virt_layers, nullptr);
        for (std::size_t v = 0; v < n_virt_layers; ++v) {
            const std::size_t phys_il = virtual_to_phys_[v];
            if (!source_->is_moe_layer(phys_il)) {
                continue;
            }
            ggml_tensor * sm = ggml_new_tensor_2d(
                host_ctx_, GGML_TYPE_I32, 1, static_cast<std::int64_t>(source_->layer_experts(phys_il)));
            ggml_format_name(sm, "ppr.hetero.slot_map.%zu", v);
            slot_maps_[v] = sm;
            slot_map_to_layer_[sm] = v;
        }
        slot_map_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(host_ctx_, ggml_backend_cpu_buffer_type());
        if (!slot_map_buf_) {
            throw Error(Failure::allocation, "failed to allocate host slot_map tensors");
        }
        ggml_backend_buffer_set_usage(slot_map_buf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (std::size_t v = 0; v < n_virt_layers; ++v) {
            if (slot_maps_[v]) {
                host_slot_map_ptrs_[v] = static_cast<std::int32_t *>(slot_maps_[v]->data);
                std::memset(host_slot_map_ptrs_[v], 0, ggml_nbytes(slot_maps_[v]));
            }
        }

        if (config_.defer_allocation) {
            init_probe_tensors();
        } else {
            std::vector<HeteroDeviceLedgerInput> default_ledgers(n_devices);
            for (std::size_t d = 0; d < n_devices; ++d) {
                default_ledgers[d].model_resident_non_expert_bytes = source_->resident_tensor_bytes();
                default_ledgers[d].kv_and_ssm_bytes = 0;
                default_ledgers[d].compute_workspace_bytes = config_.compute_workspace_reserve_bytes;
                default_ledgers[d].driver_misc_reserve_bytes = config_.driver_misc_reserve_bytes;
            }
            finalize_allocation(default_ledgers);
        }
    } catch (...) {
        cleanup();
        throw;
    }
}

void HeteroExperts::init_probe_tensors() {
    const std::size_t n_layers = source_->layers();
    for (std::size_t d = 0; d < devices_.size(); ++d) {
        auto & ds = devices_[d];
        ds.probe_tensors.assign(n_layers, {nullptr, nullptr, nullptr});
        ds.probe_scales.assign(n_layers, {});
        if (ds.owned_layers.empty()) {
            continue;
        }
        ds.probe_ctx = ggml_init({ggml_tensor_overhead() * (ds.owned_layers.size() * 9 + 8), nullptr, true});
        if (!ds.probe_ctx) {
            throw Error(Failure::allocation, "failed to create HeteroExperts probe ggml_context");
        }
        ds.probe_buf = ggml_backend_buft_alloc_buffer(ds.gpu_buft, 0);
        if (!ds.probe_buf) {
            throw Error(Failure::allocation, "failed to create zero-byte probe buffer on GPU");
        }
        ggml_backend_buffer_set_usage(ds.probe_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (const std::size_t il : ds.owned_layers) {
            const std::size_t n_exp = source_->layer_experts(il);
            for (std::size_t r = 0; r < 3; ++r) {
                if (!source_->has_role(il, roles[r])) {
                    continue;
                }
                const auto blk = source_->block(il, 0, roles[r]);
                ggml_tensor * t = ggml_new_tensor_3d(
                    ds.probe_ctx, blk.type, blk.shape[0], blk.shape[1],
                    static_cast<std::int64_t>(n_exp));
                ggml_format_name(t, "ppr.hetero.probe.l%zu.%s", il, role_name(roles[r]));
                t->buffer = ds.probe_buf;
                ds.probe_tensors[il][r] = t;
                for (std::size_t k = 0; k < 2; ++k) {
                    const auto sinfo = source_->scale_info(il, roles[r], static_cast<ScaleKind>(k));
                    if (!sinfo.present) {
                        continue;
                    }
                    ggml_tensor * st = sinfo.is_scalar()
                        ? ggml_new_tensor_1d(ds.probe_ctx, GGML_TYPE_F32, 1)
                        : (sinfo.rows_per_expert == 1
                            ? ggml_new_tensor_1d(ds.probe_ctx, GGML_TYPE_F32, static_cast<std::int64_t>(n_exp))
                            : ggml_new_tensor_2d(ds.probe_ctx, GGML_TYPE_F32,
                                                 static_cast<std::int64_t>(sinfo.rows_per_expert),
                                                 static_cast<std::int64_t>(n_exp)));
                    ggml_format_name(st, "ppr.hetero.probe.l%zu.%s.%s", il, role_name(roles[r]),
                                     k == 0 ? "scale" : "input_scale");
                    st->buffer = ds.probe_buf;
                    ds.probe_scales[il][r][k] = st;
                }
            }
        }
    }
}

void HeteroExperts::free_probe_tensors() noexcept {
    for (auto & ds : devices_) {
        ds.probe_tensors.clear();
        ds.probe_scales.clear();
        if (ds.probe_buf) {
            ggml_backend_buffer_free(ds.probe_buf);
            ds.probe_buf = nullptr;
        }
        if (ds.probe_ctx) {
            ggml_free(ds.probe_ctx);
            ds.probe_ctx = nullptr;
        }
    }
}

void HeteroExperts::finalize_allocation(const std::vector<HeteroDeviceLedgerInput> & ledger_inputs) {
    if (finalized_) {
        return;
    }
    try {
        free_probe_tensors();
        const std::size_t n_devices = devices_.size();
        const std::size_t n_layers = source_->layers();
        const std::size_t n_virt_layers = virtual_to_phys_.size();
        const auto & guard = resolved_guard_;
        const auto & probe = resolved_probe_;

        std::vector<std::size_t> virt_ref_count(n_layers, 0);
        for (const std::size_t phys : virtual_to_phys_) {
            if (phys < n_layers) {
                ++virt_ref_count[phys];
            }
        }

        auto resolve_driver_reserve = [&](const DeviceState & ds, std::uint64_t ledger_override) -> std::uint64_t {
            if (ledger_override > 0) {
                return ledger_override;
            }
            if (config_.driver_misc_reserve_bytes > 0) {
                return config_.driver_misc_reserve_bytes;
            }
            if (ds.device_info.total_vram_bytes == 0) {
                return 0;
            }
            if (ds.device_info.topology == DeviceTopologyClass::strong_uma_gpu) {
                return 64ULL << 20;
            }
            const std::string & be = ds.device_info.backend_name;
            if (be.rfind("Vulkan", 0) == 0 || be.rfind("vulkan", 0) == 0) {
                return 192ULL << 20;
            }
            return 256ULL << 20;
        };

        std::vector<unsigned char> zero_guard(max_role_bytes_in(*source_), 0);
        std::vector<LiveVramReading> init_vrams(n_devices);
        std::uint64_t agg_vram_budget = 0;
        std::uint64_t agg_vram_alloc = 0;
        std::uint64_t agg_resident_vram = 0;
        std::uint64_t agg_paged_vram = 0;
        std::size_t agg_resident_layers = 0;
        std::size_t agg_paged_layers = 0;
        std::size_t agg_vram_chunks = 0;
        std::size_t agg_vram_slots = 0;
        std::size_t agg_paged_vram_slots = 0;
        std::size_t computed_safe_ubatch = kMissing;

        const auto t_res_load_start = Clock::now();
        std::vector<unsigned char> res_load_buf;
        bool verified_res_load = false;

        for (std::size_t d = 0; d < n_devices; ++d) {
            auto & ds = devices_[d];
            ggml_backend_dev_t dev = ggml_backend_get_device(ds.gpu_backend);
            const std::uint64_t effective_max_chunk = effective_max_chunks_[d];
            const LiveVramReading live_now = query_effective_live_vram(dev);
            init_vrams[d] = live_now;
            ds.device_info.free_vram_bytes = live_now.effective_free_bytes;

            const HeteroDeviceLedgerInput lin = d < ledger_inputs.size()
                ? ledger_inputs[d]
                : HeteroDeviceLedgerInput{source_->resident_tensor_bytes(), 0, config_.compute_workspace_reserve_bytes, 0};
            const std::uint64_t compute_res = lin.compute_workspace_bytes > 0
                ? lin.compute_workspace_bytes
                : config_.compute_workspace_reserve_bytes;
            const std::uint64_t driver_res = resolve_driver_reserve(ds, lin.driver_misc_reserve_bytes);

            ds.vram_budget.total_vram_bytes = ds.device_info.total_vram_bytes;
            ds.vram_budget.observed_free_vram_bytes = live_now.effective_free_bytes;
            ds.vram_budget.resident_non_expert_bytes = lin.model_resident_non_expert_bytes;
            ds.vram_budget.kv_and_ssm_bytes = lin.kv_and_ssm_bytes;
            ds.vram_budget.compute_workspace_bytes = compute_res;
            ds.vram_budget.safety_headroom_bytes = guard.safety_headroom_bytes;
            ds.vram_budget.max_chunk_bytes = effective_max_chunk;
            ds.vram_budget.desktop_guard = guard;

            ds.dev_stats.model_non_expert_bytes = lin.model_resident_non_expert_bytes;
            ds.dev_stats.kv_and_ssm_bytes = lin.kv_and_ssm_bytes;
            ds.dev_stats.compute_workspace_bytes = compute_res;
            ds.dev_stats.driver_misc_reserve_bytes = driver_res;

            const std::uint64_t reserved_from_free = capacity_add(
                capacity_add(compute_res, driver_res), guard.safety_headroom_bytes);
            std::uint64_t dev_cap_budget = 0;
            if (config_.vram_cs_budget_bytes > 0) {
                if (n_devices == 1) {
                    dev_cap_budget = config_.vram_cs_budget_bytes;
                } else if (total_owned_expert_bytes_ > 0) {
                    const double share = static_cast<double>(ds.owned_expert_bytes) /
                                         static_cast<double>(total_owned_expert_bytes_);
                    dev_cap_budget = static_cast<std::uint64_t>(
                        static_cast<double>(config_.vram_cs_budget_bytes) * share);
                }
            }

            ds.resident_layers.clear();
            ds.paged_layers.clear();
            ds.resident_storage.assign(n_layers, ResidentLayerStorage{});

            if (ds.owned_layers.empty()) {
                ds.vram_budget.available_for_cs_bytes = 0;
                ds.vram_budget.fits = true;
                ds.pool_plan.max_chunk_bytes = effective_max_chunk;
                ds.pool_plan.layers.assign(n_layers, DeviceSlotLayerPlan{0, SIZE_MAX, 0, 0, {0, 0, 0}});
                for (std::size_t l = 0; l < n_layers; ++l) {
                    ds.pool_plan.layers[l].layer = l;
                }
                ds.vram_residency_ratio = 1.0;
                ds.effective_vram_policy = HeteroVramPolicy::lru;
                ds.dev_stats.resident_layers = 0;
                ds.dev_stats.paged_layers = 0;
                ds.dev_stats.vram_budget_bytes = 0;
                ds.dev_stats.vram_allocated_bytes = 0;
                ds.dev_stats.resident_vram_bytes = 0;
                ds.dev_stats.paged_vram_bytes = 0;
                ds.dev_stats.vram_chunks = 0;
                ds.dev_stats.vram_slots = 0;
                ds.dev_stats.vram_residency_ratio = 1.0;
                ds.dev_stats.vram_policy = ds.effective_vram_policy;
                continue;
            }

            std::uint64_t avail_cs = 0;
            if (ds.device_info.total_vram_bytes == 0 && config_.allow_integrated_gpu && dev_cap_budget > 0) {
                avail_cs = dev_cap_budget;
            } else {
                if (live_now.effective_free_bytes <= reserved_from_free) {
                    ds.vram_budget.fits = false;
                    ds.vram_budget.error =
                        "GPU " + std::to_string(ds.device_index) +
                        " insufficient free VRAM after ledger reserves (free_after_kv=" +
                        std::to_string(live_now.effective_free_bytes) +
                        " B <= compute=" + std::to_string(compute_res) +
                        " + driver_misc=" + std::to_string(driver_res) +
                        " + safety_headroom=" + std::to_string(guard.safety_headroom_bytes) +
                        " B; model_non_expert=" + std::to_string(lin.model_resident_non_expert_bytes) +
                        " B, kv_ssm=" + std::to_string(lin.kv_and_ssm_bytes) + " B)";
                    throw Error(Failure::insufficient_budget, ds.vram_budget.error);
                }
                avail_cs = live_now.effective_free_bytes - reserved_from_free;
                if (dev_cap_budget > 0) {
                    avail_cs = std::min(avail_cs, dev_cap_budget);
                }
            }

            const std::size_t buft_align = std::max<std::size_t>(
                allocation_alignment, ggml_backend_buft_get_alignment(ds.gpu_buft));

            // Pre-measure exact backend-padded GPU allocation size for each owned layer if resident.
            std::vector<std::array<std::size_t, 3>> res_role_bytes(n_layers, {0, 0, 0});
            std::vector<std::array<std::array<std::size_t, 2>, 3>> res_scale_bytes(n_layers);
            std::vector<std::uint64_t> res_layer_bytes(n_layers, 0);
            std::vector<bool> layer_can_be_resident(n_layers, false);
            std::uint64_t all_owned_res_bytes = 0;
            bool all_can_be_resident = true;
            {
                ggml_context * meas_ctx = ggml_init({ggml_tensor_overhead() * (ds.owned_layers.size() * 9 + 8), nullptr, true});
                if (!meas_ctx) {
                    throw Error(Failure::allocation, "failed to create resident measurement ggml_context");
                }
                for (const std::size_t il : ds.owned_layers) {
                    const std::size_t n_exp = source_->layer_experts(il);
                    bool ok = true;
                    std::uint64_t lbytes = 0;
                    for (std::size_t r = 0; r < 3; ++r) {
                        if (!source_->has_role(il, roles[r])) {
                            continue;
                        }
                        const auto blk = source_->block(il, 0, roles[r]);
                        ggml_tensor * t = ggml_new_tensor_3d(
                            meas_ctx, blk.type, blk.shape[0], blk.shape[1],
                            static_cast<std::int64_t>(n_exp));
                        const std::size_t raw = ggml_backend_buft_get_alloc_size(ds.gpu_buft, t);
                        const std::size_t buf_b = align_up_sz(
                            std::max<std::size_t>(raw, ggml_nbytes(t)), buft_align);
                        res_role_bytes[il][r] = buf_b;
                        if (buf_b > effective_max_chunk) {
                            ok = false;
                        }
                        lbytes = capacity_add(lbytes, buf_b);
                        for (std::size_t k = 0; k < 2; ++k) {
                            const auto sinfo = source_->scale_info(il, roles[r], static_cast<ScaleKind>(k));
                            if (!sinfo.present) {
                                continue;
                            }
                            ggml_tensor * st = sinfo.is_scalar()
                                ? ggml_new_tensor_1d(meas_ctx, GGML_TYPE_F32, 1)
                                : (sinfo.rows_per_expert == 1
                                    ? ggml_new_tensor_1d(meas_ctx, GGML_TYPE_F32, static_cast<std::int64_t>(n_exp))
                                    : ggml_new_tensor_2d(meas_ctx, GGML_TYPE_F32,
                                                         static_cast<std::int64_t>(sinfo.rows_per_expert),
                                                         static_cast<std::int64_t>(n_exp)));
                            const std::size_t sraw = ggml_backend_buft_get_alloc_size(ds.gpu_buft, st);
                            const std::size_t sbuf_b = align_up_sz(
                                std::max<std::size_t>(sraw, ggml_nbytes(st)), buft_align);
                            res_scale_bytes[il][r][k] = sbuf_b;
                            lbytes = capacity_add(lbytes, sbuf_b);
                        }
                    }
                    res_layer_bytes[il] = lbytes;
                    layer_can_be_resident[il] = ok;
                    if (!ok) {
                        all_can_be_resident = false;
                    }
                    all_owned_res_bytes = capacity_add(all_owned_res_bytes, lbytes);
                }
                ggml_free(meas_ctx);
            }

            const std::uint64_t guard_slack = capacity_add(
                capacity_mul(ds.owned_layers.size(), max_expert_stride_in(*source_)),
                ds.owned_layers.size() * 3ULL * buft_align);
            const std::uint64_t max_useful_for_dev = std::max<std::uint64_t>(
                all_owned_res_bytes, capacity_add(ds.owned_expert_bytes, guard_slack));
            const std::uint64_t dev_hard_budget = std::min(avail_cs, max_useful_for_dev);
            ds.vram_budget.available_for_cs_bytes = dev_hard_budget;
            ds.vram_budget.fits = dev_hard_budget > 0;

            // Partition owned_layers into R_d (native direct resident) and P_d (paged).
            std::vector<bool> chosen_res(n_layers, false);
            if (config_.enable_resident_layers) {
                if (all_can_be_resident && all_owned_res_bytes <= dev_hard_budget) {
                    for (const std::size_t il : ds.owned_layers) {
                        chosen_res[il] = true;
                        ds.resident_layers.push_back(il);
                    }
                } else {
                    std::vector<std::size_t> cands;
                    cands.reserve(ds.owned_layers.size());
                    for (const std::size_t il : ds.owned_layers) {
                        if (layer_can_be_resident[il]) {
                            cands.push_back(il);
                        }
                    }
                    std::sort(cands.begin(), cands.end(), [&](std::size_t a, std::size_t b) {
                        if (virt_ref_count[a] != virt_ref_count[b]) {
                            return virt_ref_count[a] > virt_ref_count[b];
                        }
                        return a < b;
                    });
                    const std::uint64_t max_stride = max_expert_stride_in(*source_);
                    const std::uint64_t min_paged_floor = capacity_mul(
                        std::max<std::size_t>(source_->top_k() * 2 + 1, 17), max_stride);
                    std::uint64_t res_used = 0;
                    std::uint64_t rem_paged_expert_bytes = all_owned_res_bytes;
                    std::size_t rem_paged_count = ds.owned_layers.size();

                    for (const std::size_t il : cands) {
                        const std::uint64_t lb = res_layer_bytes[il];
                        if (res_used + lb > dev_hard_budget) {
                            continue;
                        }
                        const std::uint64_t after_res = res_used + lb;
                        const std::uint64_t after_rem_budget = dev_hard_budget - after_res;
                        const std::uint64_t after_paged_bytes =
                            rem_paged_expert_bytes > lb ? (rem_paged_expert_bytes - lb) : 0;
                        const std::size_t after_paged_cnt = rem_paged_count - 1;
                        if (after_paged_cnt == 0) {
                            chosen_res[il] = true;
                            ds.resident_layers.push_back(il);
                            res_used = after_res;
                            rem_paged_expert_bytes = 0;
                            rem_paged_count = 0;
                            break;
                        }
                        const std::uint64_t quarter_floor = (after_paged_bytes + 3ULL) / 4ULL;
                        const std::uint64_t required_paged_budget = std::max(min_paged_floor, quarter_floor);
                        if (after_rem_budget >= required_paged_budget) {
                            chosen_res[il] = true;
                            ds.resident_layers.push_back(il);
                            res_used = after_res;
                            rem_paged_expert_bytes = after_paged_bytes;
                            rem_paged_count = after_paged_cnt;
                        }
                    }
                    std::sort(ds.resident_layers.begin(), ds.resident_layers.end());
                }
            }
            for (const std::size_t il : ds.owned_layers) {
                if (chosen_res[il]) {
                    phys_is_resident_[il] = true;
                } else {
                    ds.paged_layers.push_back(il);
                }
            }

            std::uint64_t dev_resident_alloc = 0;
            std::uint64_t dev_paged_alloc = 0;
            std::size_t dev_chunks = 0;
            std::size_t dev_resident_slots = 0;
            std::size_t dev_paged_slots = 0;

            if (!ds.resident_layers.empty()) {
                if (!verified_res_load) {
                    source_->verify_identity();
                    verified_res_load = true;
                }
                ds.resident_ctx = ggml_init({ggml_tensor_overhead() * (ds.resident_layers.size() * 9 + 8), nullptr, true});
                if (!ds.resident_ctx) {
                    throw Error(Failure::allocation, "failed to create HeteroExperts resident ggml_context");
                }
                for (const std::size_t il : ds.resident_layers) {
                    const std::size_t n_exp = source_->layer_experts(il);
                    auto & rs = ds.resident_storage[il];
                    for (std::size_t r = 0; r < 3; ++r) {
                        if (!source_->has_role(il, roles[r])) {
                            continue;
                        }
                        const auto blk = source_->block(il, 0, roles[r]);
                        ggml_tensor * t = ggml_new_tensor_3d(
                            ds.resident_ctx, blk.type, blk.shape[0], blk.shape[1],
                            static_cast<std::int64_t>(n_exp));
                        ggml_format_name(t, "ppr.hetero.res.d%zu.l%zu.%s", d, il, role_name(roles[r]));

                        // Match upstream llama.cpp weight placement: if the GPU backend does not
                        // natively support MUL_MAT_ID for this resident weight/scale type (e.g.
                        // F8_E4M3 or scaled MUL_MAT_ID on Vulkan), place the resident tensor and
                        // its scales on CPU buffer rather than GPU VRAM so scheduler splits and
                        // elementwise placement match native execution bit-for-bit.
                        const bool gpu_native_res = gpu_supports_mmid_role(
                            dev, ds.gpu_buft, *source_, il, roles[r],
                            static_cast<std::int64_t>(n_exp), /*n_tokens=*/1);
                        ggml_backend_buffer_type_t res_buft = gpu_native_res
                            ? ds.gpu_buft
                            : ggml_backend_cpu_buffer_type();
                        const std::size_t res_align = std::max<std::size_t>(
                            64, ggml_backend_buft_get_alignment(res_buft));
                        const std::size_t buf_b = gpu_native_res
                            ? res_role_bytes[il][r]
                            : align_up_sz(
                                  std::max<std::size_t>(
                                      ggml_backend_buft_get_alloc_size(res_buft, t),
                                      ggml_nbytes(t)),
                                  res_align);

                        if (gpu_native_res) {
                            const LiveVramReading live = query_effective_live_vram(dev);
                            if (live.total_bytes > 0 &&
                                (buf_b > live.effective_free_bytes ||
                                 live.effective_free_bytes - buf_b < guard.min_free_vram_guard_bytes)) {
                                throw Error(Failure::insufficient_budget,
                                            "refusing GPU " + std::to_string(ds.device_index) +
                                            " resident layer " + std::to_string(il) +
                                            " buffer (" + std::to_string(buf_b) +
                                            " B) to protect free VRAM guard (free=" +
                                            std::to_string(live.effective_free_bytes) + " B)");
                            }
                        }
                        ggml_backend_buffer_t raw_buf = ggml_backend_buft_alloc_buffer(res_buft, buf_b);
                        if (!raw_buf) {
                            throw Error(Failure::allocation,
                                        "failed to allocate GPU " + std::to_string(ds.device_index) +
                                        " resident buffer for layer " + std::to_string(il) +
                                        " role " + role_name(roles[r]));
                        }
                        // RAII guard ensures zero leaked VRAM if res_load_buf.resize(), read_contiguous(),
                        // or ggml_backend_tensor_set() throws before ownership transfers to rs.buffers[r].
                        struct BackendBufferGuard {
                            ggml_backend_buffer_t buf = nullptr;
                            ~BackendBufferGuard() {
                                if (buf) {
                                    ggml_backend_buffer_free(buf);
                                }
                            }
                            ggml_backend_buffer_t release() noexcept {
                                ggml_backend_buffer_t out = buf;
                                buf = nullptr;
                                return out;
                            }
                        } buf_guard{raw_buf};

                        ggml_backend_buffer_set_usage(buf_guard.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                        ggml_backend_tensor_alloc(buf_guard.buf, t, ggml_backend_buffer_get_base(buf_guard.buf));

                        const std::size_t exp_bytes = blk.bytes;
                        const std::size_t chunk_exps = std::max<std::size_t>(
                            1, (32ULL << 20) / std::max<std::size_t>(1, exp_bytes));
                        const std::size_t need_buf = std::min(n_exp, chunk_exps) * exp_bytes;
                        if (res_load_buf.size() < need_buf) {
                            res_load_buf.resize(need_buf);
                        }
                        for (std::size_t e0 = 0; e0 < n_exp; e0 += chunk_exps) {
                            const std::size_t cnt = std::min(chunk_exps, n_exp - e0);
                            const std::size_t bytes = cnt * exp_bytes;
                            const std::size_t got = source_->read_contiguous(
                                il, e0, cnt, roles[r], res_load_buf.data(), bytes,
                                /*verify_block_identity=*/false, /*use_direct=*/false);
                            if (got != bytes) {
                                throw Error(Failure::short_read,
                                            "short read while loading resident layer " + std::to_string(il));
                            }
                            ggml_backend_tensor_set(t, res_load_buf.data(), e0 * exp_bytes, bytes);
                        }

                        rs.buffers[r] = buf_guard.release();
                        rs.tensors[r] = t;
                        rs.total_bytes = capacity_add(rs.total_bytes, buf_b);
                        if (gpu_native_res) {
                            dev_resident_alloc = capacity_add(dev_resident_alloc, buf_b);
                        }
                        ++dev_chunks;

                        for (std::size_t k = 0; k < 2; ++k) {
                            const auto kind = static_cast<ScaleKind>(k);
                            const auto sinfo = source_->scale_info(il, roles[r], kind);
                            if (!sinfo.present) {
                                continue;
                            }
                            ggml_tensor * st = sinfo.is_scalar()
                                ? ggml_new_tensor_1d(ds.resident_ctx, GGML_TYPE_F32, 1)
                                : (sinfo.rows_per_expert == 1
                                    ? ggml_new_tensor_1d(ds.resident_ctx, GGML_TYPE_F32, static_cast<std::int64_t>(n_exp))
                                    : ggml_new_tensor_2d(ds.resident_ctx, GGML_TYPE_F32,
                                                         static_cast<std::int64_t>(sinfo.rows_per_expert),
                                                         static_cast<std::int64_t>(n_exp)));
                            ggml_format_name(st, "ppr.hetero.res.d%zu.l%zu.%s.%s", d, il, role_name(roles[r]),
                                             k == 0 ? "scale" : "input_scale");
                            const std::size_t sbuf_b = gpu_native_res
                                ? res_scale_bytes[il][r][k]
                                : align_up_sz(
                                      std::max<std::size_t>(
                                          ggml_backend_buft_get_alloc_size(res_buft, st),
                                          ggml_nbytes(st)),
                                      res_align);
                            ggml_backend_buffer_t sbuf = ggml_backend_buft_alloc_buffer(res_buft, sbuf_b);
                            if (!sbuf) {
                                throw Error(Failure::allocation,
                                            "failed to allocate resident scale buffer for layer " + std::to_string(il));
                            }
                            BackendBufferGuard sbuf_guard{sbuf};
                            ggml_backend_buffer_set_usage(sbuf_guard.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                            ggml_backend_tensor_alloc(sbuf_guard.buf, st, ggml_backend_buffer_get_base(sbuf_guard.buf));
                            ggml_backend_tensor_set(st, source_->scale_data(il, roles[r], kind), 0, sinfo.bytes);
                            rs.scale_buffers[r][k] = sbuf_guard.release();
                            rs.scale_tensors[r][k] = st;
                            rs.total_bytes = capacity_add(rs.total_bytes, sbuf_b);
                            if (gpu_native_res) {
                                dev_resident_alloc = capacity_add(dev_resident_alloc, sbuf_b);
                            }
                            ++dev_chunks;
                        }
                    }
                    dev_resident_slots = capacity_add(dev_resident_slots, n_exp);
                }
            }

            if (ds.paged_layers.empty()) {
                ds.pool_plan.max_chunk_bytes = effective_max_chunk;
                ds.pool_plan.layers.assign(n_layers, DeviceSlotLayerPlan{0, SIZE_MAX, 0, 0, {0, 0, 0}});
                for (std::size_t l = 0; l < n_layers; ++l) {
                    ds.pool_plan.layers[l].layer = l;
                }
            } else {
                // Early fail-closed check before VRAM allocation: paged MoE banks are mutated
                // dynamically on GPU during GET_ROWS; reject unsupported weight/scale/prec combos.
                if (ggml_backend_dev_t dev = ggml_backend_get_device(ds.gpu_backend)) {
                    for (const std::size_t il : ds.paged_layers) {
                        const std::int64_t probe_slots = std::max<std::int64_t>(
                            2, static_cast<std::int64_t>(source_->layer_top_k(il) + 1));
                        for (std::size_t r = 0; r < 3; ++r) {
                            if (!source_->has_role(il, roles[r])) continue;
                            const auto blk = source_->block(il, 0, roles[r]);
                            const auto ws = source_->scale_info(il, roles[r], ScaleKind::weight);
                            const auto xs = source_->scale_info(il, roles[r], ScaleKind::input);
                            if (!gpu_supports_mmid_role(dev, ds.gpu_buft, *source_, il, roles[r], probe_slots, 1)) {
                                throw Error(
                                    Failure::unsupported,
                                    "GPU backend " + ds.device_info.backend_name + " (" +
                                    ds.device_info.device_name + ") does not support paged MUL_MAT_ID for "
                                    "layer " + std::to_string(il) + " " + role_name(roles[r]) +
                                    " (type=" + std::string(ggml_type_name(blk.type)) +
                                    ", weight_scale=" + (ws.present ? "1" : "0") +
                                    ", input_scale=" + (xs.present ? "1" : "0") +
                                    "); use resident mode (fit layers in VRAM/UMA), pure CPU mode (-ngl 0), "
                                    "or a backend with native MUL_MAT_ID support (HIP/CUDA)");
                            }
                        }
                    }
                }

                const std::uint64_t paged_hard_budget = dev_hard_budget > dev_resident_alloc
                    ? (dev_hard_budget - dev_resident_alloc)
                    : 0;
                DeviceSlotPoolConfig dcfg;
                dcfg.vram_cs_budget_bytes = paged_hard_budget;
                dcfg.max_chunk_bytes = effective_max_chunk;
                dcfg.extra_guard_slots = 1;
                ds.pool_plan = plan_device_slot_pool(*source_, ds.device_info, dcfg);

                const std::size_t n_classes = ds.pool_plan.classes.size();
                ds.classes.resize(n_classes);

                std::vector<std::size_t> owned_in_class(n_classes, 0);
                std::vector<std::size_t> owned_experts_in_class(n_classes, 0);
                std::vector<std::size_t> max_layer_experts_in_class(n_classes, 0);
                std::uint64_t total_class_weight = 0;
                for (const std::size_t il : ds.paged_layers) {
                    const std::size_t cid = ds.pool_plan.layers[il].class_id;
                    ++owned_in_class[cid];
                    const std::size_t le = source_->layer_experts(il);
                    owned_experts_in_class[cid] = capacity_add(owned_experts_in_class[cid], le);
                    max_layer_experts_in_class[cid] = std::max(max_layer_experts_in_class[cid], le);
                }
                for (std::size_t c = 0; c < n_classes; ++c) {
                    if (owned_in_class[c] > 0) {
                        total_class_weight = capacity_add(
                            total_class_weight,
                            capacity_mul(owned_in_class[c], ds.pool_plan.classes[c].stride));
                    }
                }

                ds.bank_ctx = ggml_init({ggml_tensor_overhead() * (n_classes * 9 + ds.paged_layers.size() * 6 + 16), nullptr, true});
                if (!ds.bank_ctx) {
                    throw Error(Failure::allocation, "failed to create HeteroExperts bank ggml_context");
                }
                ds.paged_scalar_scales.assign(n_layers, {});

                // Allocate any per-tensor scalar scales for paged layers upfront in one tiny GPU buffer.
                std::size_t paged_scalar_bytes = 0;
                struct ScalarScaleInit {
                    ggml_tensor * tensor = nullptr;
                    const float * host_ptr = nullptr;
                    std::size_t offset = 0;
                };
                std::vector<ScalarScaleInit> scalar_inits;
                for (const std::size_t il : ds.paged_layers) {
                    for (std::size_t r = 0; r < 3; ++r) {
                        if (!source_->has_role(il, roles[r])) continue;
                        for (std::size_t k = 0; k < 2; ++k) {
                            const auto kind = static_cast<ScaleKind>(k);
                            const auto sinfo = source_->scale_info(il, roles[r], kind);
                            if (!sinfo.is_scalar()) continue;
                            ggml_tensor * st = ggml_new_tensor_1d(ds.bank_ctx, GGML_TYPE_F32, 1);
                            ggml_format_name(st, "ppr.hetero.d%zu.l%zu.%s.%s.s", d, il, role_name(roles[r]),
                                             k == 0 ? "scale" : "input_scale");
                            const std::size_t raw = ggml_backend_buft_get_alloc_size(ds.gpu_buft, st);
                            const std::size_t sz = align_up_sz(std::max<std::size_t>(raw, sizeof(float)), buft_align);
                            scalar_inits.push_back({st, source_->scale_data(il, roles[r], kind), paged_scalar_bytes});
                            ds.paged_scalar_scales[il][r][k] = st;
                            paged_scalar_bytes = capacity_add(paged_scalar_bytes, sz);
                        }
                    }
                }
                if (paged_scalar_bytes > 0) {
                    ds.paged_scalar_buf = ggml_backend_buft_alloc_buffer(ds.gpu_buft, paged_scalar_bytes);
                    if (!ds.paged_scalar_buf) {
                        throw Error(Failure::allocation, "failed to allocate GPU paged scalar scale buffer");
                    }
                    ggml_backend_buffer_set_usage(ds.paged_scalar_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    auto * base_ptr = static_cast<unsigned char *>(ggml_backend_buffer_get_base(ds.paged_scalar_buf));
                    for (const auto & si : scalar_inits) {
                        ggml_backend_tensor_alloc(ds.paged_scalar_buf, si.tensor, base_ptr + si.offset);
                        ggml_backend_tensor_set(si.tensor, si.host_ptr, 0, sizeof(float));
                    }
                    dev_paged_alloc = capacity_add(dev_paged_alloc, paged_scalar_bytes);
                    ++dev_chunks;
                }

                std::vector<std::size_t> class_usable_slots(n_classes, 0);
                std::vector<std::array<ggml_tensor *, 3>> class_role_tensors(n_classes, {nullptr, nullptr, nullptr});
                std::vector<std::array<std::size_t, 3>> class_role_buf_bytes(n_classes, {0, 0, 0});
                std::vector<std::array<std::array<ggml_tensor *, 2>, 3>> class_scale_tensors(n_classes);
                std::vector<std::array<std::array<std::size_t, 2>, 3>> class_scale_buf_bytes(n_classes);

                auto measure_class = [&](std::size_t c, std::size_t slots_n, bool & fits_chunk) -> std::uint64_t {
                    const auto & cp = ds.pool_plan.classes[c];
                    fits_chunk = true;
                    std::uint64_t class_total = 0;
                    for (std::size_t r = 0; r < 3; ++r) {
                        if (cp.key.role_bytes[r] == 0) {
                            class_role_buf_bytes[c][r] = 0;
                            continue;
                        }
                        const auto shape = cp.key.role_shapes[r];
                        ggml_tensor * t = class_role_tensors[c][r];
                        if (!t) {
                            t = ggml_new_tensor_3d(
                                ds.bank_ctx, cp.key.role_types[r], shape[0], shape[1],
                                static_cast<std::int64_t>(slots_n + 1));
                            ggml_format_name(t, "ppr.hetero.d%zu.c%zu.%s", d, c, role_name(roles[r]));
                            class_role_tensors[c][r] = t;
                        } else {
                            t->ne[2] = static_cast<std::int64_t>(slots_n + 1);
                            t->nb[3] = t->nb[2] * static_cast<std::size_t>(t->ne[2]);
                        }
                        const std::size_t raw_alloc = ggml_backend_buft_get_alloc_size(ds.gpu_buft, t);
                        const std::size_t buf_b = align_up_sz(
                            std::max<std::size_t>(raw_alloc, ggml_nbytes(t)), buft_align);
                        class_role_buf_bytes[c][r] = buf_b;
                        if (buf_b > effective_max_chunk) {
                            fits_chunk = false;
                        }
                        class_total = capacity_add(class_total, buf_b);

                        const std::array<std::size_t, 2> srows = {
                            cp.key.weight_scale_rows[r], cp.key.input_scale_rows[r]};
                        for (std::size_t k = 0; k < 2; ++k) {
                            if (srows[k] == 0) {
                                class_scale_buf_bytes[c][r][k] = 0;
                                continue;
                            }
                            ggml_tensor * st = class_scale_tensors[c][r][k];
                            if (!st) {
                                st = (srows[k] == 1)
                                    ? ggml_new_tensor_1d(ds.bank_ctx, GGML_TYPE_F32, static_cast<std::int64_t>(slots_n + 1))
                                    : ggml_new_tensor_2d(ds.bank_ctx, GGML_TYPE_F32,
                                                         static_cast<std::int64_t>(srows[k]),
                                                         static_cast<std::int64_t>(slots_n + 1));
                                ggml_format_name(st, "ppr.hetero.d%zu.c%zu.%s.%s", d, c, role_name(roles[r]),
                                                 k == 0 ? "scale" : "input_scale");
                                class_scale_tensors[c][r][k] = st;
                            } else if (srows[k] == 1) {
                                st->ne[0] = static_cast<std::int64_t>(slots_n + 1);
                                st->nb[1] = st->nb[0] * static_cast<std::size_t>(st->ne[0]);
                                st->nb[2] = st->nb[1];
                                st->nb[3] = st->nb[2];
                            } else {
                                st->ne[1] = static_cast<std::int64_t>(slots_n + 1);
                                st->nb[2] = st->nb[1] * static_cast<std::size_t>(st->ne[1]);
                                st->nb[3] = st->nb[2];
                            }
                            const std::size_t sraw = ggml_backend_buft_get_alloc_size(ds.gpu_buft, st);
                            const std::size_t sbuf_b = align_up_sz(
                                std::max<std::size_t>(sraw, ggml_nbytes(st)), buft_align);
                            class_scale_buf_bytes[c][r][k] = sbuf_b;
                            if (sbuf_b > effective_max_chunk) {
                                fits_chunk = false;
                            }
                            class_total = capacity_add(class_total, sbuf_b);
                        }
                    }
                    return class_total;
                };

                std::vector<std::uint64_t> class_total_bytes(n_classes, 0);
                std::uint64_t planned_dev_total = paged_scalar_bytes;
                for (std::size_t c = 0; c < n_classes; ++c) {
                    if (owned_in_class[c] == 0) {
                        continue;
                    }
                    const auto & cp = ds.pool_plan.classes[c];
                    std::size_t target_slots = cp.slots;
                    if (total_class_weight > 0) {
                        const std::uint64_t cw = capacity_mul(owned_in_class[c], cp.stride);
                        const double frac = static_cast<double>(cw) / static_cast<double>(total_class_weight);
                        const std::uint64_t class_bytes = static_cast<std::uint64_t>(
                            static_cast<double>(paged_hard_budget) * frac);
                        const std::size_t raw_total = cp.stride > 0 ? static_cast<std::size_t>(class_bytes / cp.stride) : 0;
                        target_slots = raw_total > 1 ? (raw_total - 1) : 0;
                        target_slots = std::min(target_slots, owned_experts_in_class[c]);
                    }
                    if (target_slots < cp.max_top_k) {
                        throw Error(Failure::insufficient_budget,
                                    "GPU " + std::to_string(ds.device_index) +
                                    " VRAM CS budget cannot hold top_k experts for bank class " + std::to_string(c));
                    }
                    std::size_t usable_slots = target_slots;
                    for (std::size_t r = 0; r < 3; ++r) {
                        const std::uint64_t role_b = cp.key.role_bytes[r];
                        if (role_b == 0) continue;
                        const std::size_t max_with_guard = static_cast<std::size_t>(effective_max_chunk / role_b);
                        if (max_with_guard <= 1) {
                            throw Error(Failure::insufficient_budget,
                                        "role tensor exceeds max_chunk_bytes for class " + std::to_string(c));
                        }
                        usable_slots = std::min(usable_slots, max_with_guard - 1);
                    }
                    if (usable_slots < cp.max_top_k) {
                        throw Error(Failure::insufficient_budget,
                                    "VRAM chunk cap cannot hold top_k + 1 guard slot for class " + std::to_string(c));
                    }
                    for (;;) {
                        bool fits_chunk = true;
                        const std::uint64_t total_c = measure_class(c, usable_slots, fits_chunk);
                        if (fits_chunk) {
                            class_total_bytes[c] = total_c;
                            break;
                        }
                        if (usable_slots <= cp.max_top_k) {
                            throw Error(Failure::insufficient_budget,
                                        "HeteroExperts role buffer exceeds max_chunk_bytes after backend padding");
                        }
                        --usable_slots;
                    }
                    class_usable_slots[c] = usable_slots;
                    planned_dev_total = capacity_add(planned_dev_total, class_total_bytes[c]);
                }

                while (planned_dev_total > paged_hard_budget) {
                    std::size_t best_c = kMissing;
                    std::size_t best_slack = 0;
                    for (std::size_t c = 0; c < n_classes; ++c) {
                        if (owned_in_class[c] == 0) continue;
                        const std::size_t min_k = ds.pool_plan.classes[c].max_top_k;
                        if (class_usable_slots[c] > min_k) {
                            const std::size_t slack = class_usable_slots[c] - min_k;
                            if (slack > best_slack) {
                                best_slack = slack;
                                best_c = c;
                            }
                        }
                    }
                    if (best_c == kMissing) {
                        throw Error(Failure::insufficient_budget,
                                    "GPU " + std::to_string(ds.device_index) +
                                    " VRAM CS budget (" + std::to_string(paged_hard_budget) +
                                    " B) cannot hold top_k + guard_slot + backend padding across owned bank classes (need " +
                                    std::to_string(planned_dev_total) + " B)");
                    }
                    --class_usable_slots[best_c];
                    bool fits_chunk = true;
                    const std::uint64_t prev_c = class_total_bytes[best_c];
                    const std::uint64_t next_c = measure_class(best_c, class_usable_slots[best_c], fits_chunk);
                    class_total_bytes[best_c] = next_c;
                    planned_dev_total = (planned_dev_total - prev_c) + next_c;
                }

                // Real-shape fail-closed check after bank class sizing (catches backend max-tensor-size
                // / storage-buffer-range limits at actual `usable_slots + 1`, `top_k`, and `n_seq_max`).
                if (ggml_backend_dev_t dev_chk = ggml_backend_get_device(ds.gpu_backend)) {
                    const std::int64_t probe_batch = std::max<std::int64_t>(
                        1, static_cast<std::int64_t>(config_.n_seq_max));
                    for (const std::size_t il : ds.paged_layers) {
                        const std::size_t cid = ds.pool_plan.layers[il].class_id;
                        if (cid >= n_classes) continue;
                        const std::int64_t real_slots = static_cast<std::int64_t>(class_usable_slots[cid] + 1);
                        for (std::size_t r = 0; r < 3; ++r) {
                            if (!source_->has_role(il, roles[r])) continue;
                            const bool ok1 = gpu_supports_mmid_role(
                                dev_chk, ds.gpu_buft, *source_, il, roles[r], real_slots, 1);
                            const bool okb = (probe_batch <= 1) || gpu_supports_mmid_role(
                                dev_chk, ds.gpu_buft, *source_, il, roles[r], real_slots, probe_batch);
                            if (!ok1 || !okb) {
                                const auto blk = source_->block(il, 0, roles[r]);
                                throw Error(
                                    Failure::unsupported,
                                    "GPU backend " + ds.device_info.backend_name + " (" +
                                    ds.device_info.device_name + ") does not support paged MUL_MAT_ID at "
                                    "real bank shape (layer=" + std::to_string(il) + " " + role_name(roles[r]) +
                                    ", type=" + std::string(ggml_type_name(blk.type)) +
                                    ", slots=" + std::to_string(real_slots) +
                                    ", batch=" + std::to_string(probe_batch) + ")");
                            }
                        }
                    }
                }

                for (std::size_t c = 0; c < n_classes; ++c) {
                    if (owned_in_class[c] == 0) {
                        continue;
                    }
                    const auto & cp = ds.pool_plan.classes[c];
                    const std::size_t usable_slots = class_usable_slots[c];

                    auto & cs = ds.classes[c];
                    cs.slots = usable_slots;
                    cs.occupied_count = 0;
                    cs.guard_slot = usable_slots;
                    const std::size_t probation_reserve = std::min<std::size_t>(
                        usable_slots, std::max<std::size_t>(cp.max_top_k * 2, usable_slots / 8));
                    cs.protected_cap = usable_slots > probation_reserve ? (usable_slots - probation_reserve) : 0;
                    cs.protected_count = 0;
                    cs.role_bytes = cp.key.role_bytes;
                    cs.stride = cp.stride;
                    cs.entries.resize(usable_slots);

                    for (std::size_t r = 0; r < 3; ++r) {
                        if (cp.key.role_bytes[r] == 0) {
                            cs.buffers[r] = nullptr;
                            cs.banks[r] = nullptr;
                            continue;
                        }
                        ggml_tensor * t = class_role_tensors[c][r];
                        const std::size_t buf_bytes = class_role_buf_bytes[c][r];

                        const LiveVramReading live = query_effective_live_vram(dev);
                        if (live.total_bytes > 0 &&
                            (buf_bytes > live.effective_free_bytes ||
                             live.effective_free_bytes - buf_bytes < guard.min_free_vram_guard_bytes)) {
                            throw Error(Failure::insufficient_budget,
                                        "refusing GPU " + std::to_string(ds.device_index) +
                                        " bank chunk (" + std::to_string(buf_bytes) +
                                        " B) to protect free VRAM guard (free=" +
                                        std::to_string(live.effective_free_bytes) +
                                        " B, api_free=" + std::to_string(live.api_free_bytes) +
                                        " B, guard=" + std::to_string(guard.min_free_vram_guard_bytes) + " B)");
                        }

                        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(ds.gpu_buft, buf_bytes);
                        if (!buf) {
                            throw Error(Failure::allocation,
                                        "failed to allocate GPU " + std::to_string(ds.device_index) +
                                        " bank buffer for class " + std::to_string(c) +
                                        " role " + role_name(roles[r]));
                        }
                        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                        ggml_backend_tensor_alloc(buf, t, ggml_backend_buffer_get_base(buf));
                        ggml_backend_tensor_set(t, zero_guard.data(),
                                                cs.guard_slot * cs.role_bytes[r], cs.role_bytes[r]);
                        cs.buffers[r] = buf;
                        cs.banks[r] = t;
                        dev_paged_alloc = capacity_add(dev_paged_alloc, buf_bytes);
                        ++dev_chunks;

                        const std::array<std::size_t, 2> srows = {
                            cp.key.weight_scale_rows[r], cp.key.input_scale_rows[r]};
                        for (std::size_t k = 0; k < 2; ++k) {
                            cs.scale_rows[r][k] = srows[k];
                            if (srows[k] == 0) {
                                cs.scale_buffers[r][k] = nullptr;
                                cs.scale_banks[r][k] = nullptr;
                                continue;
                            }
                            ggml_tensor * st = class_scale_tensors[c][r][k];
                            const std::size_t sbuf_bytes = class_scale_buf_bytes[c][r][k];
                            ggml_backend_buffer_t sbuf = ggml_backend_buft_alloc_buffer(ds.gpu_buft, sbuf_bytes);
                            if (!sbuf) {
                                throw Error(Failure::allocation,
                                            "failed to allocate GPU scale bank buffer for class " + std::to_string(c));
                            }
                            ggml_backend_buffer_set_usage(sbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                            ggml_backend_tensor_alloc(sbuf, st, ggml_backend_buffer_get_base(sbuf));
                            const std::size_t slot_sbytes = srows[k] * sizeof(float);
                            std::vector<unsigned char> zero_s(slot_sbytes, 0);
                            ggml_backend_tensor_set(st, zero_s.data(), cs.guard_slot * slot_sbytes, slot_sbytes);
                            cs.scale_buffers[r][k] = sbuf;
                            cs.scale_banks[r][k] = st;
                            dev_paged_alloc = capacity_add(dev_paged_alloc, sbuf_bytes);
                            ++dev_chunks;
                        }
                    }
#if defined(__APPLE__) && (defined(__arm64__) || defined(__aarch64__))
                    // Apple Silicon Metal zero-copy shared buffer probe:
                    // Verify via non-faulting mach_vm_region + ggml_backend_tensor_set magic roundtrip
                    // that every active role bank is genuinely backed by CPU-mapped MTLResourceStorageModeShared.
                    if (ds.is_metal_uma &&
                        std::getenv("GGML_METAL_SHARED_BUFFERS_DISABLE") == nullptr &&
                        !env_flag_disabled("PPR_METAL_DIRECT_SHARED")) {
                        bool all_roles_shared = true;
                        std::array<unsigned char *, 3> probed_ptrs{nullptr, nullptr, nullptr};
                        for (std::size_t r = 0; r < 3; ++r) {
                            if (cs.role_bytes[r] == 0) continue;
                            ggml_tensor * t = cs.banks[r];
                            const std::size_t bsz = class_role_buf_bytes[c][r];
                            if (!t || !t->data || bsz < cs.role_bytes[r]) {
                                all_roles_shared = false;
                                break;
                            }
                            const auto addr = reinterpret_cast<std::uintptr_t>(t->data);
                            if (addr < (1ULL << 20)) {
                                all_roles_shared = false;
                                break;
                            }
                            // Verify the entire bank span is mapped RW in user VM before any dereference.
                            mach_vm_address_t check_addr = static_cast<mach_vm_address_t>(addr);
                            const mach_vm_address_t end_addr = check_addr + static_cast<mach_vm_address_t>(bsz);
                            bool mapped_rw = true;
                            while (check_addr < end_addr) {
                                mach_vm_address_t reg_addr = check_addr;
                                mach_vm_size_t reg_size = 0;
                                vm_region_basic_info_data_64_t info{};
                                mach_msg_type_number_t info_cnt = VM_REGION_BASIC_INFO_COUNT_64;
                                mach_port_t obj_name = MACH_PORT_NULL;
                                const kern_return_t kr = ::mach_vm_region(
                                    ::mach_task_self(), &reg_addr, &reg_size, VM_REGION_BASIC_INFO_64,
                                    reinterpret_cast<vm_region_info_t>(&info), &info_cnt, &obj_name);
                                if (obj_name != MACH_PORT_NULL) {
                                    (void) ::mach_port_deallocate(::mach_task_self(), obj_name);
                                }
                                if (kr != KERN_SUCCESS || reg_addr > check_addr || reg_size == 0 ||
                                    (info.protection & (VM_PROT_READ | VM_PROT_WRITE)) != (VM_PROT_READ | VM_PROT_WRITE)) {
                                    mapped_rw = false;
                                    break;
                                }
                                check_addr = reg_addr + reg_size;
                            }
                            if (!mapped_rw) {
                                all_roles_shared = false;
                                break;
                            }
                            // Prove t->data is the exact live backing of Metal buffer via guard-slot magic roundtrip.
                            const std::size_t g_off = cs.guard_slot * cs.role_bytes[r];
                            if (cs.role_bytes[r] >= sizeof(std::uint64_t)) {
                                constexpr std::uint64_t kMagic = 0x5050524D544C554DULL;
                                const std::uint64_t kZero = 0ULL;
                                ggml_backend_tensor_set(t, &kMagic, g_off, sizeof(kMagic));
                                std::uint64_t observed = 0;
                                std::memcpy(&observed, static_cast<const unsigned char *>(t->data) + g_off, sizeof(observed));
                                ggml_backend_tensor_set(t, &kZero, g_off, sizeof(kZero));
                                if (observed != kMagic) {
                                    all_roles_shared = false;
                                    break;
                                }
                            }
                            probed_ptrs[r] = static_cast<unsigned char *>(t->data);
                        }
                        if (all_roles_shared) {
                            cs.metal_direct_shared = true;
                            cs.metal_role_ptrs = probed_ptrs;
                        }
                    }
#endif
                    dev_paged_slots = capacity_add(dev_paged_slots, usable_slots);
                    if (usable_slots < max_layer_experts_in_class[c] && cp.max_top_k > 0) {
                        const std::size_t cls_safe_ub = std::max<std::size_t>(1, usable_slots / cp.max_top_k);
                        computed_safe_ubatch = std::min(computed_safe_ubatch, cls_safe_ub);
                    }
                }
            }

            const std::uint64_t dev_vram_alloc = capacity_add(dev_resident_alloc, dev_paged_alloc);
            const std::size_t dev_slots = capacity_add(dev_resident_slots, dev_paged_slots);
            std::size_t dev_owned_experts = 0;
            for (const std::size_t il : ds.owned_layers) {
                dev_owned_experts = capacity_add(dev_owned_experts, source_->layer_experts(il));
            }
            ds.vram_residency_ratio = dev_owned_experts > 0
                ? static_cast<double>(dev_slots) / static_cast<double>(dev_owned_experts)
                : 1.0;

            if (config_.vram_policy == HeteroVramPolicy::auto_select) {
                ds.effective_vram_policy = (ds.vram_residency_ratio >= 0.20)
                    ? HeteroVramPolicy::freq_2q
                    : HeteroVramPolicy::lru;
            } else {
                ds.effective_vram_policy = config_.vram_policy;
            }

            ds.dev_stats.resident_layers = ds.resident_layers.size();
            ds.dev_stats.paged_layers = ds.paged_layers.size();
            ds.dev_stats.vram_policy = ds.effective_vram_policy;
            ds.dev_stats.vram_budget_bytes = ds.vram_budget.available_for_cs_bytes;
            ds.dev_stats.vram_allocated_bytes = dev_vram_alloc;
            ds.dev_stats.resident_vram_bytes = dev_resident_alloc;
            ds.dev_stats.paged_vram_bytes = dev_paged_alloc;
            ds.dev_stats.vram_chunks = dev_chunks;
            ds.dev_stats.vram_slots = dev_slots;
            ds.dev_stats.vram_residency_ratio = ds.vram_residency_ratio;

            agg_vram_budget = capacity_add(agg_vram_budget, ds.vram_budget.available_for_cs_bytes);
            agg_vram_alloc = capacity_add(agg_vram_alloc, dev_vram_alloc);
            agg_resident_vram = capacity_add(agg_resident_vram, dev_resident_alloc);
            agg_paged_vram = capacity_add(agg_paged_vram, dev_paged_alloc);
            agg_resident_layers += ds.resident_layers.size();
            agg_paged_layers += ds.paged_layers.size();
            agg_vram_chunks += dev_chunks;
            agg_vram_slots += dev_slots;
            agg_paged_vram_slots += dev_paged_slots;
        }

        if (verified_res_load) {
            source_->verify_identity();
            stats_.resident_load_ms = std::chrono::duration<double, std::milli>(
                Clock::now() - t_res_load_start).count();
        }
        res_load_buf.clear();
        res_load_buf.shrink_to_fit();

        safe_ubatch_limit_ = computed_safe_ubatch;

        first_moe_virt_layer_ = kMissing;
        for (std::size_t v = 0; v < n_virt_layers; ++v) {
            const std::size_t phys = virtual_to_phys_[v];
            if (source_->is_moe_layer(phys) && !phys_is_resident_[phys]) {
                first_moe_virt_layer_ = v;
                break;
            }
        }

        phys_slot_maps_.resize(n_layers);
        layer_slots_.resize(n_layers);
        const bool need_vram_resident_flags =
            !ss_prefetch_cfg_.weights_path.empty() &&
            ss_prefetch_cfg_.gate_mode != LinearPredictorGateMode::always_off;
        vram_resident_layers_ = need_vram_resident_flags ? n_layers : 0;
        vram_resident_stride_ = need_vram_resident_flags ? source_->experts() : 0;
        if (vram_resident_layers_ > 0 && vram_resident_stride_ > 0) {
            const std::size_t total_flags = capacity_mul(vram_resident_layers_, vram_resident_stride_);
            vram_resident_flags_ = std::make_unique<std::atomic<std::uint8_t>[]>(total_flags);
            for (std::size_t i = 0; i < total_flags; ++i) {
                vram_resident_flags_[i].store(0U, std::memory_order_relaxed);
            }
        }
        expert_freq_.resize(n_layers);
        cs_cooldown_until_step_.resize(n_layers);
        last_routed_.resize(n_layers);

        for (std::size_t il = 0; il < n_layers; ++il) {
            if (!source_->is_moe_layer(il) || phys_is_resident_[il]) {
                continue;
            }
            const std::size_t n_exp = source_->layer_experts(il);
            layer_slots_[il].assign(n_exp, kMissing);
            expert_freq_[il].assign(n_exp, 0);
            cs_cooldown_until_step_[il].assign(n_exp, 0);
            const auto & ds = devices_[layer_owner_[il]];
            const std::size_t cid = ds.pool_plan.layers[il].class_id;
            const std::int32_t guard_idx = static_cast<std::int32_t>(ds.classes[cid].guard_slot);
            phys_slot_maps_[il].assign(n_exp, guard_idx);
        }
        for (std::size_t v = 0; v < n_virt_layers; ++v) {
            if (!slot_maps_[v]) {
                continue;
            }
            const std::size_t phys_il = virtual_to_phys_[v];
            if (!phys_is_resident_[phys_il] && !phys_slot_maps_[phys_il].empty()) {
                std::memcpy(host_slot_map_ptrs_[v], phys_slot_maps_[phys_il].data(),
                            phys_slot_maps_[phys_il].size() * sizeof(std::int32_t));
            }
        }

        std::size_t staging_bytes = 0;
        cold_cpu_active_ = false;
        if (agg_paged_layers > 0) {
            const std::size_t page = static_cast<std::size_t>(source_->page_size());
            staging_slot_stride_ = align_up_sz(max_expert_stride_in(*source_), page);
            if (config_.staging_slots > 0) {
                staging_slots_ = config_.staging_slots;
            } else {
                const std::size_t cap_256m = std::max<std::size_t>(1, (256ULL * 1024 * 1024) / staging_slot_stride_);
                staging_slots_ = std::min<std::size_t>(cap_256m, std::max<std::size_t>(source_->top_k() * 4, 64));
            }
            staging_bytes = capacity_mul(staging_slots_, staging_slot_stride_);
            ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
            ggml_backend_dev_t primary_dev = ggml_backend_get_device(devices_[0].gpu_backend);
            ggml_backend_buffer_type_t host_buft = primary_dev ? ggml_backend_dev_host_buffer_type(primary_dev) : nullptr;
            if (!host_buft) {
                host_buft = cpu_buft;
            }
            staging_buf_ = ggml_backend_buft_alloc_buffer(host_buft, staging_bytes);
            if (!staging_buf_) {
                staging_buf_ = ggml_backend_buft_alloc_buffer(cpu_buft, staging_bytes);
            }
            if (!staging_buf_) {
                throw Error(Failure::allocation, "failed to allocate HeteroExperts staging buffer");
            }
            staging_base_ = static_cast<unsigned char *>(ggml_backend_buffer_get_base(staging_buf_));

            // Optional tiny pinned control DMA buffer for router ids (D2H) & slot_map (H2D)
            // without changing slot_map_buf_'s CPU weight buft (preserves ggml_backend_sched splits).
            pinned_slotmap_ptrs_.assign(n_virt_layers, nullptr);
            if (host_buft && host_buft != cpu_buft) {
                constexpr std::size_t kPinnedIdsCap = 4096;
                std::size_t ctrl_bytes = align_up_sz(kPinnedIdsCap * sizeof(std::int32_t), 64);
                std::vector<std::size_t> sm_offsets(n_virt_layers, kMissing);
                for (std::size_t v = 0; v < n_virt_layers; ++v) {
                    if (!slot_maps_[v]) continue;
                    sm_offsets[v] = ctrl_bytes;
                    ctrl_bytes = capacity_add(ctrl_bytes, align_up_sz(ggml_nbytes(slot_maps_[v]), 64));
                }
                pinned_ctrl_buf_ = ggml_backend_buft_alloc_buffer(host_buft, ctrl_bytes);
                if (pinned_ctrl_buf_) {
                    auto * cbase = static_cast<unsigned char *>(ggml_backend_buffer_get_base(pinned_ctrl_buf_));
                    std::memset(cbase, 0, ctrl_bytes);
                    pinned_ids_ptr_ = reinterpret_cast<std::int32_t *>(cbase);
                    pinned_ids_cap_ = kPinnedIdsCap;
                    for (std::size_t v = 0; v < n_virt_layers; ++v) {
                        if (sm_offsets[v] != kMissing) {
                            pinned_slotmap_ptrs_[v] = reinterpret_cast<std::int32_t *>(cbase + sm_offsets[v]);
                        }
                    }
                }
            }

            worker_count_ = config_.io_threads > 1 ? config_.io_threads : 0;

            if (config_.lookahead_prefetch && worker_count_ > 0 && staging_slots_ >= source_->top_k() + 4) {
                const std::size_t max_for_pf = staging_slots_ - std::max<std::size_t>(source_->top_k(), 4);
                pf_bank_slots_ = std::min<std::size_t>(4, max_for_pf / 2);
                demand_slots_ = staging_slots_ - 2 * pf_bank_slots_;
            } else {
                pf_bank_slots_ = 0;
                demand_slots_ = staging_slots_;
            }

            wave_ready_ = std::make_unique<std::atomic<std::uint8_t>[]>(staging_slots_);
            wave_roles_left_ = std::make_unique<std::atomic<std::uint8_t>[]>(staging_slots_);
            wave_from_hs_ = std::make_unique<std::atomic<std::uint8_t>[]>(staging_slots_);
            wave_issued_.assign(staging_slots_, 0);
            wave_retain_leases_.resize(staging_slots_);
            wave_metal_dst_ptrs_.assign(staging_slots_, {nullptr, nullptr, nullptr});
            wave_tasks_.reserve(staging_slots_ * 3);
            pf_cand_experts_.reserve(pf_bank_slots_);
            pf_ready_entries_.reserve(pf_bank_slots_);
            for (std::size_t i = 0; i < staging_slots_; ++i) {
                wave_ready_[i].store(0, std::memory_order_relaxed);
                wave_roles_left_[i].store(0, std::memory_order_relaxed);
                wave_from_hs_[i].store(0, std::memory_order_relaxed);
            }

            // +1 extra bounce slot so main thread can participate safely in pure-HS demand waves.
            const std::size_t bounce_slots = worker_count_ + 1;
            {
                const std::size_t max_rb = max_role_bytes_in(*source_);
                const std::size_t coalesce_cap = std::max<std::size_t>(max_rb, 4ULL << 20);
                const std::size_t usable = align_up_sz(
                    capacity_add(coalesce_cap, capacity_mul(2, page)), page);
                const std::size_t per_worker_alloc = capacity_add(usable, page);
                const std::size_t total_bounce = capacity_mul(bounce_slots, per_worker_alloc);
                io_ledger_ = AllocationLedger::create(capacity_add(total_bounce, page * bounce_slots));
                worker_bounces_.resize(bounce_slots);
                for (std::size_t w = 0; w < bounce_slots; ++w) {
                    worker_bounces_[w].alloc = io_ledger_->allocate(per_worker_alloc);
                    const auto raw = reinterpret_cast<std::uintptr_t>(worker_bounces_[w].alloc.data());
                    const auto aligned = (raw + static_cast<std::uintptr_t>(page - 1)) &
                                         ~static_cast<std::uintptr_t>(page - 1);
                    worker_bounces_[w].aligned = reinterpret_cast<unsigned char *>(aligned);
                    worker_bounces_[w].usable = per_worker_alloc - static_cast<std::size_t>(aligned - raw);
                }
            }

#ifdef __linux__
            if (use_io_uring_) {
                try {
                    std::vector<int> fds = source_->all_fds();
                    for (const int dfd : source_->all_direct_fds()) {
                        if (dfd >= 0) {
                            fds.push_back(dfd);
                        }
                    }
                    hetero_uring_ = std::make_unique<IoUringRing>(
                        static_cast<std::uint32_t>(uring_qd_), fds, /*single_issuer=*/false);
                } catch (...) {
                    hetero_uring_.reset();
                    use_io_uring_ = false;
                }
            }
#endif

            // Authoritative EnvClass resolution from final measured per-device VRAM budget,
            // cgroup-aware host memory availability, and explicit HS budget (shared across
            // ppr-replay and native llama-cli/llama-server).
            const std::optional<std::uint64_t> mem_avail_opt = query_host_mem_available_opt();
            const std::uint64_t mem_avail = mem_avail_opt.value_or(0);
            {
                EnvClassificationInput env_in;
                env_in.topology = all_strong_uma_
                    ? DeviceTopologyClass::strong_uma_gpu
                    : DeviceTopologyClass::discrete_gpu;
                // agg_vram_budget is already net VRAM available for CS after deducting
                // non-expert weights, KV/SSM, compute workspace, driver reserve, and safety headroom.
                env_in.total_free_vram_bytes = agg_vram_budget;
                env_in.model_expert_bytes = total_owned_expert_bytes_;
                env_in.host_mem_available_bytes = mem_avail;
                if (config_.host_hs_budget_explicit) {
                    env_in.explicit_hs_budget_bytes = config_.host_hs_budget_bytes;
                }
                const EnvClassificationResult env_res = classify_runtime_env(env_in);
                env_class_ = env_res.env_class;
                env_host_hs_usable_ = env_res.host_hs_usable;
                if (env_class_ == EnvClass::type_b) {
                    env_policy_reason_ = "type_b_strong_uma_unified_pool";
                } else if (env_class_ == EnvClass::type_a) {
                    env_policy_reason_ = (env_res.vram_coverage_ratio >= 0.80)
                        ? "type_a_vram_dominant_ge_80pct"
                        : "type_a_host_hs_below_25pct_overflow";
                } else if (env_class_ == EnvClass::type_c) {
                    env_policy_reason_ = "type_c_tiered_vram_cs_host_hs";
                } else {
                    env_policy_reason_ = "cpu_fallback";
                }
            }

            const bool allow_hs = !all_strong_uma_ || uma_host_hs_override_;
            std::uint64_t paged_expert_bytes = 0;
            for (std::size_t il = 0; il < n_layers; ++il) {
                if (!source_->is_moe_layer(il) || phys_is_resident_[il]) {
                    continue;
                }
                const std::size_t n_exp = source_->layer_experts(il);
                for (const auto role : roles) {
                    if (source_->has_role(il, role)) {
                        paged_expert_bytes += static_cast<std::uint64_t>(source_->block(il, 0, role).bytes) *
                                              static_cast<std::uint64_t>(n_exp);
                    }
                }
            }
            std::uint64_t effective_hs_budget = config_.host_hs_budget_bytes;
            if (allow_hs && !config_.host_hs_budget_explicit && effective_hs_budget == 0 &&
                config_.auto_host_hs_budget) {
                effective_hs_budget = compute_auto_host_hs_budget_bytes(
                    mem_avail, paged_expert_bytes,
                    capacity_add(static_cast<std::uint64_t>(staging_bytes), source_->expert_scale_bytes()),
                    resolved_guard_.guard_active);
                // Enforce Type A contract: never expand auto Host HS to full-model overflow;
                // retain only a verifiable small bounded host buffer (<= 256 MiB when HS is
                // unusable, <= 512 MiB when VRAM-dominant >= 80%).
                if (env_class_ == EnvClass::type_a && effective_hs_budget > 0) {
                    const std::uint64_t type_a_cap = env_host_hs_usable_
                        ? (512ULL << 20)
                        : (256ULL << 20);
                    effective_hs_budget = std::min(effective_hs_budget, type_a_cap);
                    constexpr std::uint64_t kGranularity = 16ULL << 20;
                    effective_hs_budget = (effective_hs_budget / kGranularity) * kGranularity;
                    const std::uint64_t min_top_k_bytes =
                        static_cast<std::uint64_t>(source_->top_k()) *
                        static_cast<std::uint64_t>(max_expert_stride_in(*source_));
                    if (effective_hs_budget < min_top_k_bytes) {
                        effective_hs_budget = 0;
                    }
                }
            }
            if (allow_hs && effective_hs_budget > 0) {
                SlotPoolConfig hs_cfg;
                hs_cfg.residency.policy = CsPolicy::shared;
                hs_cfg.residency.budget = static_cast<std::size_t>(effective_hs_budget);
                hs_cfg.domain = SlotMemoryDomain::host_hs;
                const auto hs_plan = plan_slot_pool(*source_, hs_cfg);
                host_hs_ledger_ = AllocationLedger::create(
                    capacity_add(hs_plan.total_bytes, 16ULL * 1024 * 1024));
                host_hs_pool_ = std::make_unique<SlotPool>(hs_plan, host_hs_ledger_, false);
                stats_.host_hs_bytes = hs_plan.total_bytes;
                stats_.host_hs_slots = hs_plan.total_slots;
                // Direction 3: Register bounded pinned Host HS bands BEFORE spawning workers/warmer.
                register_pinned_hs(mem_avail_opt);
            }

            const bool has_usable_hs = host_hs_pool_ &&
                host_hs_pool_->max_active_class_slots() >= source_->top_k();
            for (auto & ds : devices_) {
                const bool is_uma = (ds.device_info.topology == DeviceTopologyClass::strong_uma_gpu);
                bool paged_types_cpu_supported = true;
                ggml_type unsupported_cold_type = GGML_TYPE_COUNT;
                for (const std::size_t il : ds.paged_layers) {
                    for (const auto role : roles) {
                        if (!source_->has_role(il, role)) continue;
                        const auto btype = source_->block(il, 0, role).type;
                        if (!cpu_supports_expert_type(btype)) {
                            paged_types_cpu_supported = false;
                            unsupported_cold_type = btype;
                            break;
                        }
                    }
                    if (!paged_types_cpu_supported) break;
                }
                if (!config_.allow_cold_cpu || !has_usable_hs || is_uma || ds.paged_layers.empty() ||
                    config_.cold_cpu_mode == HeteroColdCpuMode::off) {
                    ds.cold_cpu_active = false;
                } else if (!paged_types_cpu_supported) {
                    if (config_.cold_cpu_mode == HeteroColdCpuMode::always_on) {
                        throw Error(Failure::unsupported,
                                    std::string("Cold-CPU executor does not support expert block type ") +
                                    ggml_type_name(unsupported_cold_type));
                    }
                    ds.cold_cpu_active = false;
                } else if (config_.cold_cpu_mode == HeteroColdCpuMode::always_on) {
                    ds.cold_cpu_active = true;
                } else {
                    // Enforce Type A / UMA contract: auto Cold-CPU is strictly forbidden in Type A & UMA.
                    // On Type C discrete GPUs with usable Host HS:
                    //   - Single-stream (-np 1): threshold < 0.25 preserves 100% SHA-256 exact mode
                    //     on ~30%+ coverage models (where warm bs=1 matches Cold-CPU within 0.0%).
                    //   - Multi-concurrency (-np >= 2): relax to < 0.55 because concurrent batches
                    //     multiply unique active experts/layer (+22%..+110% on 80B/100-120B).
                    const double cold_auto_threshold = (config_.n_seq_max > 1) ? 0.55 : 0.25;
                    ds.cold_cpu_active = (env_class_ == EnvClass::type_c) &&
                                         (ds.vram_residency_ratio < cold_auto_threshold);
                }
                ds.dev_stats.cold_cpu_active = ds.cold_cpu_active;
                if (ds.cold_cpu_active) {
                    cold_cpu_active_ = true;
                }
            }

            if (cold_cpu_active_) {
                if (host_hs_pool_ && config_.hs_cold_warm_tiering) {
                    host_hs_pool_->set_demand_cold_warm_tiering(true);
                }
                max_cold_batch_tokens_ = std::clamp<std::size_t>(
                    config_.n_seq_max > 0 ? config_.n_seq_max : 1, 1, kMaxColdCpuBatchTokens);
                cold_executor_ = std::make_unique<CpuColdExecutor>(
                    source_, host_hs_pool_->max_active_class_slots(),
                    config_.cold_cpu_threads, max_cold_batch_tokens_);
                cold_ids_scratch_.reserve(source_->experts());
                cold_phys_slot_for_rank_.assign(source_->top_k(), -1);
                cold_p1_slots_.reserve(source_->top_k());
                cold_p1_ranks_.reserve(source_->top_k());
                cold_p2_slots_.reserve(source_->top_k());
                cold_p2_ranks_.reserve(source_->top_k());
                cold_p1_matrix_.reserve(max_cold_batch_tokens_ * source_->top_k());
                cold_p2_matrix_.reserve(max_cold_batch_tokens_ * source_->top_k());
                cold_slot_by_expert_.assign(source_->experts(), -1);
                cold_p1_by_expert_.assign(source_->experts(), 0);
                is_cold_expert_.assign(source_->experts(), 0);
            }

            if (worker_count_ > 0) {
                workers_.reserve(worker_count_);
                for (std::size_t w = 0; w < worker_count_; ++w) {
                    workers_.emplace_back([this, w]() { worker_loop(w); });
                }
            }

            seen_gen_.assign(source_->experts(), 0);
            batch_hits_scratch_.assign(source_->experts(), 0);
            batch_last_tok_scratch_.assign(source_->experts(), 0);
            unique_experts_.reserve(source_->experts());
            miss_plans_.reserve(source_->experts());
            demand_miss_indices_.reserve(source_->experts());

            // Direction 2: Launch P2 background low-priority sequential Host HS warmer
            // AFTER Host HS + pinned registration + worker pool are ready.
            start_hs_warmer(paged_expert_bytes);
        } else {
            worker_count_ = 0;
            staging_slots_ = 0;
            demand_slots_ = 0;
            pf_bank_slots_ = 0;
            env_class_ = all_strong_uma_ ? EnvClass::type_b : EnvClass::type_a;
            env_host_hs_usable_ = false;
            env_policy_reason_ = all_strong_uma_
                ? "type_b_strong_uma_all_resident"
                : "type_a_all_resident";
            for (auto & ds : devices_) {
                ds.cold_cpu_active = false;
                ds.dev_stats.cold_cpu_active = false;
            }
        }

        stats_.gpu_count = n_devices;
        stats_.vram_budget_bytes = agg_vram_budget;
        stats_.vram_allocated_bytes = agg_vram_alloc;
        stats_.resident_vram_bytes = agg_resident_vram;
        stats_.paged_vram_bytes = agg_paged_vram;
        stats_.resident_layers = agg_resident_layers;
        stats_.paged_layers = agg_paged_layers;
        stats_.safe_ubatch_limit = (safe_ubatch_limit_ == kMissing) ? 0 : safe_ubatch_limit_;
        stats_.vram_chunks = agg_vram_chunks;
        stats_.vram_slots = agg_vram_slots;
        stats_.paged_vram_slots = agg_paged_vram_slots;
        stats_.env_class = env_class_;
        stats_.env_host_hs_usable = env_host_hs_usable_;
        stats_.env_policy_reason = env_policy_reason_;
        stats_.staging_bytes = staging_bytes;
        stats_.staging_slots = staging_slots_;
        stats_.io_threads = std::max<std::size_t>(1, worker_count_);
        stats_.cold_cpu_active = cold_cpu_active_;
        stats_.cold_cpu_threads = cold_executor_ ? cold_executor_->threads() : 0;
        stats_.desktop_guard_active = guard.guard_active;

        total_model_experts_ = 0;
        resident_model_experts_ = 0;
        for (std::size_t pl = 0; pl < n_layers; ++pl) {
            if (!source_->is_moe_layer(pl)) {
                continue;
            }
            const std::uint64_t ne = static_cast<std::uint64_t>(source_->layer_experts(pl));
            total_model_experts_ += ne;
            if (pl < phys_is_resident_.size() && phys_is_resident_[pl]) {
                resident_model_experts_ += ne;
            }
        }
        stats_.capacity_residency_ratio = compute_capacity_residency_ratio();
        stats_.occupied_residency_ratio = compute_occupied_residency_ratio();

        if (!ss_prefetch_cfg_.weights_path.empty()) {
            if (ss_prefetch_cfg_.gate_mode == LinearPredictorGateMode::always_off) {
                // Zero-overhead bypass: do NOT load weights, spawn worker, allocate bypass ring,
                // or register router signal observer when gate is explicitly OFF.
                ss_prefetch_disabled_by_gate_ = true;
                std::fprintf(stderr,
                             "[ppr-hetero] ss_prefetch policy=disabled enabled=0 gate=off (zero-overhead bypass)\n");
            } else {
                const EnvPrefetchPolicy pf_policy = select_env_prefetch_policy(
                    all_strong_uma_, host_hs_pool_ != nullptr, agg_paged_layers == 0);
                auto compute_max_exp_stride = [&]() -> std::size_t {
                    std::size_t max_exp_stride = 0;
                    const std::size_t pg = static_cast<std::size_t>(source_->page_size() > 0 ? source_->page_size() : 4096);
                    for (std::size_t pl = 0; pl < n_layers; ++pl) {
                        if (!source_->is_moe_layer(pl)) continue;
                        std::size_t s = 0;
                        for (const auto r : roles) {
                            if (source_->has_role(pl, r)) {
                                s += align_up_sz(source_->block(pl, 0, r).bytes, pg);
                            }
                        }
                        max_exp_stride = std::max(max_exp_stride, s);
                    }
                    return max_exp_stride;
                };
                auto is_in_vram_atomic = [this](std::size_t phys_layer, std::size_t expert) -> bool {
                    return is_vram_resident_atomic(phys_layer, expert);
                };
                std::unique_ptr<PrefetchTarget> pf_target;
                bool ring_budget_blocked = false;
                const std::uint64_t pf_mem_avail = query_linux_mem_available_bytes();
                if (pf_policy == EnvPrefetchPolicy::ss_to_host_hs && host_hs_pool_) {
                    // Use a dedicated bypass prefetch ring (up to 8 slots single-stream, up to 16
                    // slots under -np > 1) strictly bounded to <= max(192 MiB, HS/16) and available RAM.
                    std::size_t ring_slots = config_.n_seq_max > 1
                        ? std::min<std::size_t>(16, std::max<std::size_t>(8, 4 + 2 * config_.n_seq_max))
                        : 8;
                    const std::size_t max_exp_stride = compute_max_exp_stride();
                    if (max_exp_stride > 0) {
                        std::uint64_t ring_cap = std::max<std::uint64_t>(192ULL << 20, stats_.host_hs_bytes / 16ULL);
                        if (pf_mem_avail > 0) {
                            ring_cap = std::min<std::uint64_t>(ring_cap, pf_mem_avail / 16ULL);
                        }
                        const std::size_t max_by_mem = static_cast<std::size_t>(ring_cap / max_exp_stride);
                        ring_slots = std::min(ring_slots, max_by_mem);
                    }
                    if (ring_slots == 0) {
                        ring_budget_blocked = true;
                    } else {
                        bypass_prefetch_ring_ = std::make_unique<BypassPrefetchRing>(*source_, ring_slots);
                        stats_.bypass_ring_slots = bypass_prefetch_ring_->capacity_slots();
                        stats_.bypass_ring_bytes = bypass_prefetch_ring_->total_bytes();
                        pf_target = std::make_unique<BypassPrefetchRingTarget>(
                            *host_hs_pool_, *bypass_prefetch_ring_);
                    }
                } else if (pf_policy == EnvPrefetchPolicy::ss_to_unified_cs) {
                    // UnifiedCsTarget for tight Type B UMA (host_hs == 0):
                    // zero-eviction unified-memory ring strictly capped to <= 64 MiB (and <= avail/16)
                    // deduplicated against live Unified CS residency via atomic bitmap.
                    std::size_t ring_slots = config_.n_seq_max > 1
                        ? std::min<std::size_t>(12, std::max<std::size_t>(8, 4 + 2 * config_.n_seq_max))
                        : 8;
                    const std::size_t max_exp_stride = compute_max_exp_stride();
                    if (max_exp_stride > 0) {
                        std::uint64_t ring_cap = std::clamp<std::uint64_t>(
                            agg_paged_vram / 32ULL, 16ULL << 20, 64ULL << 20);
                        if (pf_mem_avail > 0) {
                            ring_cap = std::min<std::uint64_t>(ring_cap, pf_mem_avail / 16ULL);
                        }
                        const std::size_t max_by_mem = static_cast<std::size_t>(ring_cap / max_exp_stride);
                        ring_slots = std::min(ring_slots, max_by_mem);
                    }
                    if (ring_slots == 0) {
                        ring_budget_blocked = true;
                    } else {
                        bypass_prefetch_ring_ = std::make_unique<BypassPrefetchRing>(*source_, ring_slots);
                        stats_.bypass_ring_slots = bypass_prefetch_ring_->capacity_slots();
                        stats_.bypass_ring_bytes = bypass_prefetch_ring_->total_bytes();
                        pf_target = std::make_unique<UnifiedCsTarget>(is_in_vram_atomic, *bypass_prefetch_ring_);
                    }
                }
                if (ring_budget_blocked) {
                    ss_prefetch_disabled_by_gate_ = true;
                    std::fprintf(stderr,
                                 "[ppr-hetero] ss_prefetch policy=disabled enabled=0 reason=bypass_ring_cap_below_expert_stride\n");
                } else {
                    ss_prefetch_cfg_.use_direct_io = use_direct_io_for_phase(HeteroBatchPhase::decode);
                    ss_prefetch_controller_ = std::make_unique<SsPrefetchController>(
                        ss_prefetch_cfg_, source_, virtual_to_phys_.size(), pf_policy, std::move(pf_target),
                        &p0_active_io_,
                        [this](std::size_t phys_layer) -> bool {
                            return phys_layer < phys_is_resident_.size() && phys_is_resident_[phys_layer];
                        },
                        is_in_vram_atomic,
                        [this](std::size_t virt_layer) -> std::size_t {
                            return resolve_phys_layer(virt_layer);
                        },
                        [this](std::size_t phys_layer) -> std::size_t {
                            if (phys_layer >= layer_owner_.size()) return 0;
                            const std::size_t d = layer_owner_[phys_layer];
                            if (d >= devices_.size() || phys_layer >= devices_[d].pool_plan.layers.size()) return 0;
                            const std::size_t cid = devices_[d].pool_plan.layers[phys_layer].class_id;
                            return cid < devices_[d].classes.size() ? devices_[d].classes[cid].stride : 0;
                        });
                    if (pf_policy == EnvPrefetchPolicy::ss_to_host_hs ||
                        pf_policy == EnvPrefetchPolicy::ss_to_unified_cs) {
                        router_signal_tap_.add_observer(ss_prefetch_controller_.get());
                    }
                    const auto pfs = ss_prefetch_controller_->stats();
                    std::fprintf(stderr,
                                 "[ppr-hetero] ss_prefetch policy=%s target=%s enabled=%d backend=%s d=%u tau=%.2f "
                                 "max_k=%zu gate=%s inflight_mib=%zu bypass_slots=%zu direct=%d\n",
                                 env_prefetch_policy_name(pfs.policy), pfs.target_name.c_str(),
                                 pfs.enabled ? 1 : 0, pfs.io_backend.c_str(), pfs.distance, pfs.tau,
                                 pfs.max_per_layer, linear_predictor_gate_name(ss_prefetch_cfg_.gate_mode),
                                 ss_prefetch_cfg_.max_inflight_mib, stats_.bypass_ring_slots,
                                 ss_prefetch_cfg_.use_direct_io ? 1 : 0);
                }
            }
        }

        finalized_ = true;

        std::fprintf(stderr,
                     "[ppr-hetero] env_class=%s host_hs_usable=%d reason=%s "
                     "cap_residency=%.1f%% hs_mib=%.1f bypass_ring_mib=%.1f\n",
                     env_class_name(env_class_), env_host_hs_usable_ ? 1 : 0,
                     env_policy_reason_.c_str(), stats_.capacity_residency_ratio * 100.0,
                     static_cast<double>(stats_.host_hs_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(stats_.bypass_ring_bytes) / (1024.0 * 1024.0));

        for (std::size_t d = 0; d < n_devices; ++d) {
            const auto & ds = devices_[d];
            std::fprintf(stderr,
                         "[ppr-hetero] init gpu[%zu] %s (%s, topo=%s, layers=%zu/%zu [res=%zu paged=%zu]): "
                         "api_free=%.1f MiB sysfs_free=%.1f MiB kv=%.1f MiB comp=%.1f MiB drv=%.1f MiB "
                         "vram=%.1f MiB (res=%.1f + paged=%.1f, %zu slots, %.1f%% residency, %zu chunks, policy=%s, cold_cpu=%d)\n",
                         d, ds.device_info.backend_name.c_str(), ds.device_info.device_name.c_str(),
                         device_topology_name(ds.device_info.topology),
                         ds.owned_layers.size(), n_layers, ds.resident_layers.size(), ds.paged_layers.size(),
                         static_cast<double>(init_vrams[d].api_free_bytes) / (1024.0 * 1024.0),
                         init_vrams[d].sysfs_available
                             ? static_cast<double>(init_vrams[d].sysfs_free_bytes) / (1024.0 * 1024.0)
                             : -1.0,
                         static_cast<double>(ds.dev_stats.kv_and_ssm_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(ds.dev_stats.compute_workspace_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(ds.dev_stats.driver_misc_reserve_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(ds.dev_stats.vram_allocated_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(ds.dev_stats.resident_vram_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(ds.dev_stats.paged_vram_bytes) / (1024.0 * 1024.0),
                         ds.dev_stats.vram_slots, ds.vram_residency_ratio * 100.0,
                         ds.dev_stats.vram_chunks, vram_policy_name(ds.effective_vram_policy),
                         ds.cold_cpu_active ? 1 : 0);
        }
        std::fprintf(stderr,
                     "[ppr-hetero] init summary gpus=%zu model=%s shards=%zu layers=%zu (res=%zu paged=%zu, res_load=%.1f ms) E=%zu K=%zu "
                     "desktop_guard=%s(%s, headroom=%.0f MiB) "
                     "total_vram=%.1f MiB (%zu slots, %zu chunks, safe_ubatch=%zu) "
                     "host_hs=%.1f MiB (%zu slots, tiering=%d) "
                     "cold_cpu=%d(threads=%d, max_promo=%zu, hyst=%u, grace=%llu, cool=%llu) "
                     "staging=%.1f MiB (%zu demand + 2x%zu pf, io_threads=%zu, io_uring=%d, direct_io=%s)\n",
                     n_devices, source_->architecture().c_str(), source_->shard_count(),
                     source_->layers(), agg_resident_layers, agg_paged_layers, stats_.resident_load_ms,
                     source_->experts(), source_->top_k(),
                     desktop_vram_guard_mode_name(guard.requested_mode),
                     probe.reason.c_str(),
                     static_cast<double>(guard.safety_headroom_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(agg_vram_alloc) / (1024.0 * 1024.0),
                     agg_vram_slots, agg_vram_chunks, stats_.safe_ubatch_limit,
                     static_cast<double>(stats_.host_hs_bytes) / (1024.0 * 1024.0),
                     stats_.host_hs_slots,
                     (cold_cpu_active_ && config_.hs_cold_warm_tiering) ? 1 : 0,
                     cold_cpu_active_ ? 1 : 0, stats_.cold_cpu_threads, config_.max_promotions_per_layer,
                     static_cast<unsigned>(config_.vram_promo_hysteresis),
                     static_cast<unsigned long long>(config_.vram_promo_grace_steps),
                     static_cast<unsigned long long>(config_.vram_evict_cooldown_steps),
                     static_cast<double>(staging_bytes) / (1024.0 * 1024.0),
                     demand_slots_, pf_bank_slots_, stats_.io_threads,
#ifdef __linux__
                     hetero_uring_ ? 1 : 0,
#else
                     0,
#endif
                     io_direct_mode_name(direct_io_mode_));
    } catch (...) {
        cleanup();
        throw;
    }
}

HeteroExperts::~HeteroExperts() {
    if (ss_prefetch_controller_) {
        router_signal_tap_.remove_observer(ss_prefetch_controller_.get());
        ss_prefetch_controller_->stop();
        const auto pfs = ss_prefetch_controller_->stats();
        if (stats_.requests > 0) {
            std::fprintf(stderr,
                         "[ppr-hetero] ss_prefetch summary policy=%s backend=%s sub=%llu comp=%llu "
                         "timely=%llu late=%llu prec=%.1f%% stale=%llu yields=%llu p0_ema=%.2fms "
                         "active_steps=%llu/%llu tripped=%d(%s)\n",
                         env_prefetch_policy_name(pfs.policy), pfs.io_backend.c_str(),
                         static_cast<unsigned long long>(pfs.submitted),
                         static_cast<unsigned long long>(pfs.completed),
                         static_cast<unsigned long long>(pfs.timely_hits),
                         static_cast<unsigned long long>(pfs.late_adopted),
                         pfs.effective_precision * 100.0,
                         static_cast<unsigned long long>(pfs.dropped_stale),
                         static_cast<unsigned long long>(pfs.p0_yields),
                         pfs.p0_io_ms_ema,
                         static_cast<unsigned long long>(pfs.gate_active_steps),
                         static_cast<unsigned long long>(pfs.gate_total_steps),
                         pfs.circuit_tripped ? 1 : 0, pfs.circuit_reason.c_str());
        }
        ss_prefetch_controller_.reset();
    }
    finish_prefetch_wave(false);
    wait_cold_nvme_wave(false);
    cold_lease_.reset();
    if (router_signal_recorder_) {
        router_signal_tap_.remove_observer(router_signal_recorder_.get());
        router_signal_recorder_->flush();
        router_signal_recorder_.reset();
    }
    write_chrome_trace_if_configured();
    if (stats_.requests > 0) {
        if (devices_.size() > 1) {
            for (std::size_t d = 0; d < devices_.size(); ++d) {
                const auto & st = devices_[d].dev_stats;
                const double hit_pct = st.requests > 0
                    ? (100.0 * static_cast<double>(st.vram_hits) / static_cast<double>(st.requests))
                    : 0.0;
                std::fprintf(stderr,
                             "[ppr-hetero] summary gpu[%zu] (%s, layers=%zu) requests=%llu vram_hits=%llu(%.1f%%) "
                             "evictions=%llu promo=%llu cold_cpu=%llu h2d_mib=%.1f copy_ms=%.2f sync_ms=%.2f\n",
                             d, st.device_name.c_str(), st.owned_layers,
                             static_cast<unsigned long long>(st.requests),
                             static_cast<unsigned long long>(st.vram_hits), hit_pct,
                             static_cast<unsigned long long>(st.vram_evictions),
                             static_cast<unsigned long long>(st.vram_promotions),
                             static_cast<unsigned long long>(st.cold_cpu_experts),
                             static_cast<double>(st.h2d_bytes) / (1024.0 * 1024.0),
                             static_cast<double>(st.copy_ns) / 1e6,
                             static_cast<double>(st.sync_wait_ns) / 1e6);
            }
        }
        std::fprintf(stderr,
                     "[ppr-hetero] summary requests=%llu vram_hits=%llu host_hs_hits=%llu "
                     "nvme_reads=%llu vram_evictions=%llu vram_promotions=%llu "
                     "promo_cool_blk=%llu promo_hyst_blk=%llu grace_ovr=%llu "
                     "hs_demote=%llu hs_promote=%llu "
                     "cold_cpu_experts=%llu cold_cpu_ms=%.2f "
                     "h2d_mib=%.1f nvme_mib=%.1f copy_ms=%.2f sync_wait_ms=%.2f "
                     "pf_launched=%llu pf_completed=%llu pf_hits=%llu\n",
                     static_cast<unsigned long long>(stats_.requests),
                     static_cast<unsigned long long>(stats_.vram_hits),
                     static_cast<unsigned long long>(stats_.host_hs_hits),
                     static_cast<unsigned long long>(stats_.nvme_reads),
                     static_cast<unsigned long long>(stats_.vram_evictions),
                     static_cast<unsigned long long>(stats_.vram_promotions),
                     static_cast<unsigned long long>(stats_.vram_promo_blocked_cooldown),
                     static_cast<unsigned long long>(stats_.vram_promo_blocked_hysteresis),
                     static_cast<unsigned long long>(stats_.vram_grace_overrides),
                     static_cast<unsigned long long>(stats_.hs_demoted_to_cold),
                     static_cast<unsigned long long>(stats_.hs_promoted_to_warm),
                     static_cast<unsigned long long>(stats_.cold_cpu_experts),
                     static_cast<double>(stats_.cold_cpu_ns) / 1e6,
                     static_cast<double>(stats_.h2d_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(stats_.nvme_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(stats_.copy_ns) / 1e6,
                     static_cast<double>(stats_.sync_wait_ns) / 1e6,
                     static_cast<unsigned long long>(stats_.pf_launched),
                     static_cast<unsigned long long>(stats_.pf_completed),
                     static_cast<unsigned long long>(stats_.pf_hits));
    }
    cleanup();
    if (roctx_dl_handle_) {
        dlclose(roctx_dl_handle_);
        roctx_dl_handle_ = nullptr;
    }
}

void HeteroExperts::set_batch_tokens(const HeteroBatchTokenInfo * tokens, std::size_t n_tokens) {
    batch_seq_ids_.clear();
    batch_positions_.clear();
    batch_token_ids_.clear();
    if (!tokens || n_tokens == 0) {
        return;
    }
    batch_seq_ids_.reserve(n_tokens);
    batch_positions_.reserve(n_tokens);
    batch_token_ids_.reserve(n_tokens);
    for (std::size_t i = 0; i < n_tokens; ++i) {
        batch_seq_ids_.push_back(tokens[i].seq_id);
        batch_positions_.push_back(tokens[i].pos);
        batch_token_ids_.push_back(tokens[i].token_id);
    }
    batch_first_pos_ = tokens[0].pos;
    batch_first_token_ = tokens[0].token_id;
}

void HeteroExperts::reset_stream(std::int32_t seq_id) noexcept {
    if (ss_prefetch_controller_) {
        ss_prefetch_controller_->reset_stream(seq_id);
    }
}

void HeteroExperts::set_batch_phase(HeteroBatchPhase phase) noexcept {
    if (ss_prefetch_controller_ &&
        (phase == HeteroBatchPhase::prefill || phase == HeteroBatchPhase::prefill_final)) {
        if (config_.n_seq_max > 1 && !batch_seq_ids_.empty()) {
            // Multi-concurrency (-np > 1): reset ONLY the sequence(s) entering prefill so sibling
            // concurrent decode streams keep their isolated predictor states intact!
            ss_prefetch_controller_->reset_streams(batch_seq_ids_.data(), batch_seq_ids_.size());
        } else if (batch_phase_ != HeteroBatchPhase::prefill &&
                   batch_phase_ != HeteroBatchPhase::prefill_final) {
            // Single-stream prompt/turn boundary: reset predictor turn state and flush stale queue.
            ss_prefetch_controller_->reset_turn();
        }
    }
    batch_phase_ = phase;
    if (stage_trace_enabled_) {
        phase_start_ns_ = steady_now_ns();
        cb_seen_in_step_ = false;
    }
    if (roctx_enabled_ && roctx_mark_fn_) {
        if (phase == HeteroBatchPhase::decode) {
            roctx_mark_fn_("ppr:step_decode");
        } else if (phase == HeteroBatchPhase::prefill || phase == HeteroBatchPhase::prefill_final) {
            roctx_mark_fn_("ppr:step_prefill");
        }
    }
}

bool HeteroExperts::wants_router_signals() const noexcept {
    if (!finalized_) {
        if (probe_mode_ == HeteroProbeMode::paged_all) {
            return router_signal_tap_.has_observers() ||
                   (!ss_prefetch_cfg_.weights_path.empty() &&
                    ss_prefetch_cfg_.gate_mode != LinearPredictorGateMode::always_off);
        }
        return false;
    }
    if (!router_signal_tap_.has_observers()) {
        return false;
    }
    if (ss_prefetch_controller_ &&
        router_signal_tap_.observer_count() == 1 &&
        !router_signal_recorder_ &&
        !ss_prefetch_controller_->active()) {
        return false;
    }
    return true;
}

bool HeteroExperts::wants_decode_token_hooks() const noexcept {
    return router_signal_tap_.has_observers() || ss_prefetch_controller_ != nullptr;
}

void HeteroExperts::bind_active_router_signals(const std::vector<RouterSignalDesc> & descs) {
    router_signal_tap_.bind_signals(descs, virtual_to_phys_.size());
}

double HeteroExperts::compute_capacity_residency_ratio() const noexcept {
    if (total_model_experts_ == 0) {
        return 1.0;
    }
    // stats_.vram_slots ALREADY equals resident_model_experts_ + stats_.paged_vram_slots
    // (never double-count resident_model_experts_!).
    const std::uint64_t total_slots =
        static_cast<std::uint64_t>(stats_.vram_slots) +
        static_cast<std::uint64_t>(stats_.host_hs_slots);
    return std::min(1.0, static_cast<double>(total_slots) / static_cast<double>(total_model_experts_));
}

double HeteroExperts::compute_occupied_residency_ratio() const noexcept {
    if (total_model_experts_ == 0 || !source_) {
        return 1.0;
    }
    std::uint64_t unique_occupied = resident_model_experts_;
    const std::size_t n_layers = source_->layers();
    for (std::size_t pl = 0; pl < n_layers; ++pl) {
        if (!source_->is_moe_layer(pl) || (pl < phys_is_resident_.size() && phys_is_resident_[pl])) {
            continue;
        }
        const std::size_t n_exp = source_->layer_experts(pl);
        const bool has_vram_map = (pl < layer_slots_.size() && layer_slots_[pl].size() == n_exp);
        const bool has_hs = (host_hs_pool_ && host_hs_pool_->supports_layer(pl));
        for (std::size_t e = 0; e < n_exp; ++e) {
            const bool in_vram = has_vram_map && layer_slots_[pl][e] != kMissing;
            if (in_vram || (has_hs && host_hs_pool_->contains(pl, e))) {
                ++unique_occupied;
            }
        }
    }
    return std::min(1.0, static_cast<double>(unique_occupied) / static_cast<double>(total_model_experts_));
}

void HeteroExperts::record_p0_io_sample(std::uint64_t service_ns, std::size_t nvme_exps) noexcept {
    if (nvme_exps == 0 || service_ns == 0) {
        return;
    }
    const double ms_per_exp = (static_cast<double>(service_ns) / 1e6) / static_cast<double>(nvme_exps);
    if (p0_io_ms_samples_.size() < 4096) {
        p0_io_ms_samples_.push_back(ms_per_exp);
    }
}

void HeteroExperts::compute_p0_io_percentiles(double & out_p50, double & out_p95) const noexcept {
    out_p50 = 0.0;
    out_p95 = 0.0;
    if (p0_io_ms_samples_.empty()) {
        return;
    }
    std::vector<double> sorted = p0_io_ms_samples_;
    std::sort(sorted.begin(), sorted.end());
    const std::size_t n = sorted.size();
    out_p50 = sorted[n / 2];
    const std::size_t idx95 = std::min(n - 1, (n * 95) / 100);
    out_p95 = sorted[idx95];
}

void HeteroExperts::notify_decode_token_begin() {
    if (ss_prefetch_controller_) {
        token_begin_ns_ = steady_now_ns();
        token_p0_wait_ns_ = 0;
        token_p0_io_service_ns_ = 0;
        token_p0_nvme_experts_ = 0;
        token_reqs_start_ = stats_.requests;
        token_nvme_reads_start_ = stats_.nvme_reads;
    }
    if (router_signal_tap_.has_observers()) {
        if (!batch_seq_ids_.empty()) {
            router_signal_tap_.notify_batch_begin(
                batch_seq_ids_.data(), batch_positions_.data(),
                batch_token_ids_.data(), batch_seq_ids_.size());
        } else {
            router_signal_tap_.notify_token_begin(batch_first_pos_, batch_first_token_);
        }
    }
}

void HeteroExperts::notify_decode_token_end() {
    if (router_signal_tap_.has_observers()) {
        router_signal_tap_.notify_token_end(batch_first_pos_);
    }
    if (ss_prefetch_controller_) {
        const std::uint64_t end_ns = steady_now_ns();
        const double token_ms = (token_begin_ns_ > 0 && end_ns >= token_begin_ns_)
            ? static_cast<double>(end_ns - token_begin_ns_) / 1e6 : 0.0;
        // Critical-path blocking wait time (excludes overlapped CPU compute) for exec_ms / io_share.
        const double p0_wait_ms = static_cast<double>(token_p0_wait_ns_) / 1e6;
        // True device I/O service time (excludes main-thread reap delay) for per-expert P0 latency.
        const double p0_service_ms = static_cast<double>(token_p0_io_service_ns_) / 1e6;
        const double exec_ms = std::max(0.0, token_ms - p0_wait_ms);
        const std::size_t paged = std::max<std::size_t>(1, stats_.paged_layers);
        const double layer_exec_ms = exec_ms / static_cast<double>(paged);
        const double p0_ms_per_exp = token_p0_nvme_experts_ > 0
            ? (p0_service_ms / static_cast<double>(token_p0_nvme_experts_)) : 0.0;
        const double io_share = token_ms > 0.0
            ? std::clamp(p0_wait_ms / token_ms, 0.0, 1.0) : 0.0;
        const std::uint64_t d_reqs = stats_.requests >= token_reqs_start_
            ? (stats_.requests - token_reqs_start_) : 0;
        const std::uint64_t d_nvme = stats_.nvme_reads >= token_nvme_reads_start_
            ? (stats_.nvme_reads - token_nvme_reads_start_) : 0;
        const double step_miss_rate = d_reqs > 0
            ? (static_cast<double>(d_nvme) / static_cast<double>(d_reqs)) : 0.0;
        const double cap_residency_ratio = compute_capacity_residency_ratio();
        ss_prefetch_controller_->observe_token_metrics(
            static_cast<std::size_t>(batch_first_pos_),
            cap_residency_ratio, step_miss_rate, layer_exec_ms, p0_ms_per_exp, io_share);
    }
}

void HeteroExperts::record_trace_event(const char * name, std::uint64_t start_ns, std::uint64_t end_ns,
                                       std::size_t layer, std::size_t misses, bool is_decode) noexcept {
    if (trace_out_path_.empty() || trace_events_.size() >= kMaxTraceEvents || end_ns < start_ns) {
        return;
    }
    const std::uint64_t rel = start_ns >= trace_origin_ns_ ? (start_ns - trace_origin_ns_) : 0;
    trace_events_.push_back(TraceEvent{
        name,
        rel,
        end_ns - start_ns,
        static_cast<std::uint32_t>(layer),
        static_cast<std::uint16_t>(std::min<std::size_t>(misses, 65535)),
        static_cast<std::uint8_t>(is_decode ? 1 : 0),
    });
}

void HeteroExperts::write_chrome_trace_if_configured() const noexcept {
    if (trace_out_path_.empty()) {
        return;
    }
    try {
        std::ofstream out(trace_out_path_, std::ios::binary | std::ios::trunc);
        if (!out) {
            return;
        }
        out << "{\"traceEvents\":[";
        for (std::size_t i = 0; i < trace_events_.size(); ++i) {
            const auto & ev = trace_events_[i];
            if (i) out << ',';
            out << "{\"name\":\"" << ev.name
                << "\",\"cat\":\"" << (ev.is_decode ? "decode" : "prefill")
                << "\",\"ph\":\"X\",\"pid\":1,\"tid\":1"
                << ",\"ts\":" << (static_cast<double>(ev.ts_ns) / 1000.0)
                << ",\"dur\":" << (static_cast<double>(ev.dur_ns) / 1000.0)
                << ",\"args\":{\"layer\":" << ev.layer << ",\"misses\":" << ev.misses << "}}";
        }
        out << "]}\n";
    } catch (...) {
        // Diagnostic trace export must never throw from destructor.
    }
}

void HeteroExperts::abort_pending_waves() noexcept {
    if (ss_prefetch_controller_) {
        if (config_.n_seq_max > 1 && !batch_seq_ids_.empty()) {
            ss_prefetch_controller_->reset_streams(batch_seq_ids_.data(), batch_seq_ids_.size());
        } else {
            ss_prefetch_controller_->reset_turn();
        }
    }
    finish_prefetch_wave(false);
    wait_cold_nvme_wave(false);
    // Per-device synchronization before releasing pinned Host HS leases during live abort/cancel.
    // Every live GPU backend that holds pinned_hs_leases is synchronized directly on its own stream.
    for (auto & ds : devices_) {
        if (!ds.pinned_hs_leases.empty()) {
            if (ds.gpu_backend) {
                ggml_backend_synchronize(ds.gpu_backend);
            } else {
                (void) sync_all_pinned_devices();
            }
            ds.pinned_hs_leases.clear();
        }
    }
    cold_lease_.reset();
    cold_pending_layer_ = kMissing;
    cold_pending_count_ = 0;
    cold_pending_n_tokens_ = 0;
    cold_pending_top_k_ = 0;
    cold_p1_slots_.clear();
    cold_p1_ranks_.clear();
    cold_p2_slots_.clear();
    cold_p2_ranks_.clear();
    cold_p1_matrix_.clear();
    cold_p2_matrix_.clear();
    cold_p1_active_count_ = 0;
    cold_p2_active_count_ = 0;
}

void HeteroExperts::notify_p0_idle_all() noexcept {
    if (ss_prefetch_controller_) {
        ss_prefetch_controller_->notify_p0_idle();
    }
    if (hs_warmer_active_) {
        last_p0_activity_ns_.store(steady_now_ns(), std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(hs_warmer_mutex_);
        }
        hs_warmer_cv_.notify_all();
    }
}

bool HeteroExperts::sync_all_pinned_devices() noexcept {
    if (!pinned_hs_sync_fn_ || !pinned_hs_get_dev_fn_ ||
        !pinned_hs_set_dev_fn_ || !pinned_hs_get_dev_count_fn_) {
        return false;
    }
    int orig_dev = -1;
    const bool have_orig = (pinned_hs_get_dev_fn_(&orig_dev) == 0 && orig_dev >= 0);
    int dev_count = 0;
    if (pinned_hs_get_dev_count_fn_(&dev_count) != 0 || dev_count <= 0) {
        return pinned_hs_sync_fn_() == 0;
    }
    bool all_ok = true;
    for (int d = 0; d < dev_count; ++d) {
        if (pinned_hs_set_dev_fn_(d) != 0) {
            all_ok = false;
            continue;
        }
        if (pinned_hs_sync_fn_() != 0) {
            all_ok = false;
        }
    }
    if (have_orig) {
        (void) pinned_hs_set_dev_fn_(orig_dev);
    }
    if (!all_ok && pinned_hs_get_last_err_fn_) {
        (void) pinned_hs_get_last_err_fn_();
    }
    return all_ok;
}

void HeteroExperts::register_pinned_hs(std::optional<std::uint64_t> mem_avail_opt) noexcept {
    try {
        pinned_hs_spans_.clear();
        pinned_hs_class_ranges_.clear();
        stats_.pinned_hs_bytes = 0;
        stats_.pinned_hs_register_ms = 0.0;
        if (!host_hs_pool_ || devices_.empty() || stats_.host_hs_bytes == 0) {
            return;
        }
        if (pinned_hs_cap_bytes_.has_value() && *pinned_hs_cap_bytes_ == 0) {
            return;
        }
        // Auto pinned Host HS registration is strictly restricted to Type C discrete GPUs;
        // Type A, Type B, and strong UMA never auto-pin.
        if (!pinned_hs_explicit_ && (all_strong_uma_ || env_class_ != EnvClass::type_c)) {
            return;
        }
        if (!pinned_hs_cap_bytes_.has_value() && (all_strong_uma_ || env_class_ != EnvClass::type_c)) {
            return;
        }

        const std::string & bname = devices_[0].device_info.backend_name;
        const bool is_hip = ascii_contains_icase(bname, "rocm") || ascii_contains_icase(bname, "hip");
        const bool is_cuda = !is_hip && ascii_contains_icase(bname, "cuda");
        if (!is_hip && !is_cuda) {
            return;
        }

        auto try_resolve = [&](const char * const * libs, std::size_t n_libs,
                               const char * reg_sym, const char * unreg_sym,
                               const char * sync_sym, const char * get_dev_sym,
                               const char * set_dev_sym, const char * get_cnt_sym,
                               const char * get_err_sym) -> bool {
            auto load_from = [&](void * handle) -> bool {
                void * rfn = dlsym(handle, reg_sym);
                void * ufn = dlsym(handle, unreg_sym);
                void * sfn = dlsym(handle, sync_sym);
                void * gdfn = dlsym(handle, get_dev_sym);
                void * sdfn = dlsym(handle, set_dev_sym);
                void * gcfn = dlsym(handle, get_cnt_sym);
                void * efn = dlsym(handle, get_err_sym);
                // Require complete multi-GPU synchronization & error-clearing symbols (fail-closed).
                if (rfn && ufn && sfn && gdfn && sdfn && gcfn && efn) {
                    pinned_hs_reg_fn_ = reinterpret_cast<int (*)(void *, std::size_t, unsigned int)>(rfn);
                    pinned_hs_unreg_fn_ = reinterpret_cast<int (*)(void *)>(ufn);
                    pinned_hs_sync_fn_ = reinterpret_cast<int (*)()>(sfn);
                    pinned_hs_get_dev_fn_ = reinterpret_cast<int (*)(int *)>(gdfn);
                    pinned_hs_set_dev_fn_ = reinterpret_cast<int (*)(int)>(sdfn);
                    pinned_hs_get_dev_count_fn_ = reinterpret_cast<int (*)(int *)>(gcfn);
                    pinned_hs_get_last_err_fn_ = reinterpret_cast<int (*)()>(efn);
                    return true;
                }
                return false;
            };
            if (load_from(RTLD_DEFAULT)) {
                return true;
            }
            for (std::size_t i = 0; i < n_libs; ++i) {
                void * h = dlopen(libs[i], RTLD_NOLOAD | RTLD_LAZY);
                if (!h) {
                    continue;
                }
                if (load_from(h)) {
                    pinned_hs_dl_handle_ = h;
                    return true;
                }
                dlclose(h);
            }
            return false;
        };

        static constexpr const char * kHipLibs[] = {
            "libamdhip64.so", "libamdhip64.so.6", "libamdhip64.so.7", "libamdhip64.so.5",
        };
        static constexpr const char * kCudaLibs[] = {
            "libcudart.so", "libcudart.so.12", "libcudart.so.13", "libcudart.so.11.0",
        };
        const bool resolved = is_hip
            ? try_resolve(kHipLibs, sizeof(kHipLibs) / sizeof(kHipLibs[0]),
                          "hipHostRegister", "hipHostUnregister", "hipDeviceSynchronize",
                          "hipGetDevice", "hipSetDevice", "hipGetDeviceCount", "hipGetLastError")
            : try_resolve(kCudaLibs, sizeof(kCudaLibs) / sizeof(kCudaLibs[0]),
                          "cudaHostRegister", "cudaHostUnregister", "cudaDeviceSynchronize",
                          "cudaGetDevice", "cudaSetDevice", "cudaGetDeviceCount", "cudaGetLastError");
        if (!resolved || !pinned_hs_reg_fn_ || !pinned_hs_unreg_fn_ || !pinned_hs_sync_fn_) {
            return;
        }

        // Preserve optional semantics: unknown host memory disables auto pinning conservatively;
        // known 0-byte available memory clamps pinned cap strictly to 0.
        if (!mem_avail_opt.has_value() && !pinned_hs_cap_bytes_.has_value()) {
            return;
        }
        const std::uint64_t floor_bytes = resolved_guard_.guard_active
            ? (12ULL << 30)
            : (4ULL << 30);
        const std::uint64_t avail_above_floor =
            (mem_avail_opt.has_value() && *mem_avail_opt > floor_bytes)
                ? (*mem_avail_opt - floor_bytes)
                : 0ULL;
        std::uint64_t target_cap = 0;
        if (pinned_hs_cap_bytes_.has_value()) {
            target_cap = std::min<std::uint64_t>(*pinned_hs_cap_bytes_, stats_.host_hs_bytes);
            if (mem_avail_opt.has_value()) {
                target_cap = std::min<std::uint64_t>(target_cap, avail_above_floor);
            }
        } else {
            target_cap = std::min<std::uint64_t>(
                stats_.host_hs_bytes,
                std::min<std::uint64_t>((avail_above_floor * 2ULL) / 3ULL, 44ULL << 30));
        }
        if (target_cap == 0) {
            return;
        }

        const std::size_t host_page = runtime_host_page_size();
        const std::uint64_t t0_ns = steady_now_ns();
        const auto spans = host_hs_pool_->storage_spans();
        const auto & hs_plan = host_hs_pool_->plan();
        pinned_hs_class_ranges_.assign(hs_plan.classes.size(), {});
        const unsigned int reg_flags = (devices_.size() > 1) ? 1U : 0U;

        std::uint64_t remaining = target_cap;
        std::uint64_t registered_bytes = 0;
        std::size_t bands_ok = 0;
        bool stopped_on_err = false;

        for (const auto & sp : spans) {
            if (stopped_on_err || sp.class_id >= hs_plan.classes.size()) {
                break;
            }
            const auto & cp = hs_plan.classes[sp.class_id];
            if (cp.slots == 0 || cp.stride == 0 || remaining < cp.stride) {
                continue;
            }
            auto * base = static_cast<unsigned char *>(sp.data);
            if (!base) {
                continue;
            }
            const std::size_t max_slots = std::min<std::size_t>(
                cp.slots, static_cast<std::size_t>(remaining / cp.stride));
            if (max_slots == 0) {
                continue;
            }
            const std::size_t band_slots = std::max<std::size_t>(1, (256ULL << 20) / cp.stride);
            std::array<std::size_t, 3> role_cursor{};
            std::array<std::size_t, 3> role_end_limit{};
            for (std::size_t r = 0; r < 3; ++r) {
                if (cp.key.role_bytes[r] == 0) continue;
                role_cursor[r] = cp.role_offsets[r];
                role_end_limit[r] = std::min<std::size_t>(
                    sp.bytes,
                    cp.role_offsets[r] + align_up_sz(cp.slots * cp.key.role_bytes[r], host_page));
                pinned_hs_class_ranges_[sp.class_id][r] = {base + cp.role_offsets[r], base + cp.role_offsets[r]};
            }

            // Pre-reserve pinned_hs_spans_ so push_back after successful driver registration cannot throw.
            const std::size_t est_bands = (max_slots + band_slots - 1) / band_slots;
            pinned_hs_spans_.reserve(pinned_hs_spans_.size() + est_bands * 3);

            for (std::size_t s0 = 0; s0 < max_slots && !stopped_on_err; s0 += band_slots) {
                std::size_t s1 = std::min<std::size_t>(max_slots, s0 + band_slots);
                // Account for page-rounded 3-role total BEFORE registering so registered_bytes <= target_cap strictly.
                auto compute_rounded_band = [&](std::size_t end_slot,
                                                std::array<std::size_t, 3> & out_next) -> std::uint64_t {
                    out_next = role_cursor;
                    std::uint64_t total = 0;
                    for (std::size_t r = 0; r < 3; ++r) {
                        if (cp.key.role_bytes[r] == 0) continue;
                        const std::size_t want_end = cp.role_offsets[r] + end_slot * cp.key.role_bytes[r];
                        const std::size_t reg_end = std::min<std::size_t>(
                            role_end_limit[r], align_up_sz(want_end, host_page));
                        if (reg_end > role_cursor[r]) {
                            total += static_cast<std::uint64_t>(reg_end - role_cursor[r]);
                            out_next[r] = reg_end;
                        }
                    }
                    return total;
                };
                std::array<std::size_t, 3> planned_next{};
                std::uint64_t planned_bytes = compute_rounded_band(s1, planned_next);
                while (planned_bytes > remaining && s1 > s0) {
                    --s1;
                    planned_bytes = compute_rounded_band(s1, planned_next);
                }
                if (s1 <= s0 || planned_bytes == 0 || planned_bytes > remaining) {
                    break;
                }

                std::array<PinnedHsSpan, 3> band_spans{};
                std::size_t band_span_cnt = 0;
                bool band_ok = true;

                // Clear any stale runtime error only if needed; check after reg failure so CUDA
                // thread-local last error is never left dirty for subsequent ggml-cuda ops.
                for (std::size_t r = 0; r < 3; ++r) {
                    if (cp.key.role_bytes[r] == 0) continue;
                    const std::size_t reg_end = planned_next[r];
                    if (reg_end <= role_cursor[r]) {
                        continue;
                    }
                    const std::size_t chunk_len = reg_end - role_cursor[r];
                    void * chunk_ptr = base + role_cursor[r];
                    const int rc = pinned_hs_reg_fn_(chunk_ptr, chunk_len, reg_flags);
                    if (rc != 0) {
                        if (pinned_hs_get_last_err_fn_) {
                            (void) pinned_hs_get_last_err_fn_();
                        }
                        band_ok = false;
                        break;
                    }
                    band_spans[band_span_cnt++] = PinnedHsSpan{chunk_ptr, chunk_len};
                }

                if (!band_ok) {
                    for (std::size_t bi = band_span_cnt; bi > 0; --bi) {
                        const int urc = pinned_hs_unreg_fn_(band_spans[bi - 1].ptr);
                        if (urc != 0 && pinned_hs_get_last_err_fn_) {
                            (void) pinned_hs_get_last_err_fn_();
                        }
                    }
                    stopped_on_err = true;
                    break;
                }
                for (std::size_t bi = 0; bi < band_span_cnt; ++bi) {
                    pinned_hs_spans_.push_back(band_spans[bi]);
                }
                role_cursor = planned_next;
                for (std::size_t r = 0; r < 3; ++r) {
                    if (cp.key.role_bytes[r] == 0) continue;
                    pinned_hs_class_ranges_[sp.class_id][r].end = base + role_cursor[r];
                }
                registered_bytes += planned_bytes;
                remaining = remaining > planned_bytes ? (remaining - planned_bytes) : 0ULL;
                ++bands_ok;
            }
        }

        const std::uint64_t t1_ns = steady_now_ns();
        stats_.pinned_hs_bytes = registered_bytes;
        stats_.pinned_hs_register_ms =
            (t1_ns >= t0_ns) ? (static_cast<double>(t1_ns - t0_ns) / 1.0e6) : 0.0;
        if (registered_bytes > 0) {
            std::fprintf(stderr,
                         "[ppr-hetero] pinned_hs registered=%.1f MiB / %.1f MiB (%.1f ms, bands=%zu%s)\n",
                         static_cast<double>(registered_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(stats_.host_hs_bytes) / (1024.0 * 1024.0),
                         stats_.pinned_hs_register_ms,
                         bands_ok,
                         stopped_on_err ? ", capped_by_driver" : "");
        }
    } catch (...) {
        unregister_pinned_hs();
        stats_.pinned_hs_bytes = 0;
        stats_.pinned_hs_register_ms = 0.0;
    }
}

void HeteroExperts::unregister_pinned_hs() noexcept {
    if (!pinned_hs_spans_.empty()) {
        (void) sync_all_pinned_devices();
    }
    if (pinned_hs_unreg_fn_) {
        for (auto it = pinned_hs_spans_.rbegin(); it != pinned_hs_spans_.rend(); ++it) {
            if (it->ptr) {
                const int urc = pinned_hs_unreg_fn_(it->ptr);
                if (urc != 0) {
                    std::fprintf(stderr, "[ppr-hetero] warning: HostUnregister(%p) returned %d\n",
                                 it->ptr, urc);
                    if (pinned_hs_get_last_err_fn_) {
                        (void) pinned_hs_get_last_err_fn_();
                    }
                }
            }
        }
    }
    pinned_hs_spans_.clear();
    pinned_hs_class_ranges_.clear();
    pinned_hs_reg_fn_ = nullptr;
    pinned_hs_unreg_fn_ = nullptr;
    pinned_hs_sync_fn_ = nullptr;
    pinned_hs_get_dev_fn_ = nullptr;
    pinned_hs_set_dev_fn_ = nullptr;
    pinned_hs_get_dev_count_fn_ = nullptr;
    pinned_hs_get_last_err_fn_ = nullptr;
    if (pinned_hs_dl_handle_) {
        dlclose(pinned_hs_dl_handle_);
        pinned_hs_dl_handle_ = nullptr;
    }
}

void HeteroExperts::start_hs_warmer(std::uint64_t paged_expert_bytes) {
    if (hs_warmer_mode_ == HeteroHsWarmerMode::off || !host_hs_pool_ || all_strong_uma_) {
        return;
    }
    std::size_t paged_layers_cnt = 0;
    for (std::size_t il = 0; il < source_->layers(); ++il) {
        if (source_->is_moe_layer(il) && !phys_is_resident_[il] && host_hs_pool_->supports_layer(il)) {
            ++paged_layers_cnt;
        }
    }
    if (paged_layers_cnt == 0) {
        return;
    }
    if (hs_warmer_mode_ == HeteroHsWarmerMode::auto_select) {
        if (env_class_ != EnvClass::type_c) {
            return;
        }
        // Auto-enable only when Host HS can hold at least ~50% of paged experts
        // (avoids unnecessary background I/O under severely constrained host RAM).
        if (paged_expert_bytes > 0 && stats_.host_hs_bytes < (paged_expert_bytes / 2ULL)) {
            return;
        }
    }

    hs_warmer_stop_.store(false, std::memory_order_release);
    hs_warmer_completed_.store(false, std::memory_order_release);
    hs_warmer_experts_.store(0, std::memory_order_relaxed);
    hs_warmer_bytes_.store(0, std::memory_order_relaxed);
    hs_warmer_yields_.store(0, std::memory_order_relaxed);
    hs_warmer_ns_.store(0, std::memory_order_relaxed);
    hs_warmer_active_ = true;
    stats_.hs_warmer_active = true;

    const char * mode_str =
        hs_warmer_mode_ == HeteroHsWarmerMode::sync ? "sync"
        : (hs_warmer_mode_ == HeteroHsWarmerMode::on ? "on" : "auto");
    std::fprintf(stderr,
                 "[ppr-hetero] hs_warmer mode=%s active=1 paged_layers=%zu hs=%.1f MiB paged=%.1f MiB\n",
                 mode_str,
                 paged_layers_cnt,
                 static_cast<double>(stats_.host_hs_bytes) / (1024.0 * 1024.0),
                 static_cast<double>(paged_expert_bytes) / (1024.0 * 1024.0));

    // Always run warmer on a dedicated thread so IOPRIO_CLASS_IDLE never mutates the caller thread;
    // in sync mode join immediately before returning.
    hs_warmer_thread_ = std::thread([this]() { hs_warmer_loop(); });
    if (hs_warmer_mode_ == HeteroHsWarmerMode::sync) {
        hs_warmer_thread_.join();
    }
}

void HeteroExperts::hs_warmer_loop() noexcept {
    const std::uint64_t t0_ns = steady_now_ns();
    try {
#ifdef __linux__
#if defined(SYS_ioprio_set)
        // Best-effort OS IOPRIO_CLASS_IDLE (class 3, level 0) on this dedicated warmer thread.
        (void) ::syscall(SYS_ioprio_set, 1 /* IOPRIO_WHO_PROCESS */, 0 /* current thread */,
                         (3 << 13) | 0);
#endif
#endif
        const bool use_direct = source_->has_direct_io() && direct_io_mode_ != IoDirectMode::off;
        const bool shared_policy = (host_hs_pool_->plan().policy == CsPolicy::shared);
        const bool idle_gated = (hs_warmer_mode_ != HeteroHsWarmerMode::sync);
        constexpr std::uint64_t kIdleQuietNs = 250ULL * 1000ULL * 1000ULL; // 250 ms true-idle window
        std::vector<bool> class_exhausted(host_hs_pool_->plan().classes.size(), false);
        std::vector<unsigned char> scratch;
        std::vector<SlotPool::PrefetchLease> leases;

        auto wait_until_idle = [&]() -> bool {
            if (!idle_gated) {
                return !hs_warmer_stop_.load(std::memory_order_acquire);
            }
            bool counted_yield = false;
            while (!hs_warmer_stop_.load(std::memory_order_acquire)) {
                const bool p0_busy = p0_active_io_.load(std::memory_order_acquire) > 0;
                const std::uint64_t last_act = last_p0_activity_ns_.load(std::memory_order_acquire);
                const std::uint64_t now = steady_now_ns();
                const bool recently_active = (last_act > 0 && now >= last_act && (now - last_act) < kIdleQuietNs);
                if (!p0_busy && !recently_active) {
                    return true;
                }
                if (!counted_yield) {
                    hs_warmer_yields_.fetch_add(1, std::memory_order_relaxed);
                    counted_yield = true;
                }
                std::unique_lock<std::mutex> lk(hs_warmer_mutex_);
                hs_warmer_cv_.wait_for(lk, std::chrono::milliseconds(50), [this]() {
                    return hs_warmer_stop_.load(std::memory_order_acquire);
                });
            }
            return false;
        };
        const std::size_t n_layers = source_->layers();
        const auto & hs_layers = host_hs_pool_->plan().layers;
        for (std::size_t il = 0; il < n_layers; ++il) {
            if (hs_warmer_stop_.load(std::memory_order_acquire)) {
                break;
            }
            if (!source_->is_moe_layer(il) || phys_is_resident_[il] || !host_hs_pool_->supports_layer(il)) {
                continue;
            }
            const std::size_t cid = (il < hs_layers.size()) ? hs_layers[il].class_id : SIZE_MAX;
            if (shared_policy && cid < class_exhausted.size() && class_exhausted[cid]) {
                continue;
            }
            if (!host_hs_pool_->has_free_slot_for_layer(il)) {
                if (shared_policy && cid < class_exhausted.size()) {
                    class_exhausted[cid] = true;
                }
                continue;
            }

            std::size_t max_role_bytes = 0;
            std::size_t layer_stride = 0;
            for (const auto role : roles) {
                if (!source_->has_role(il, role)) continue;
                const std::size_t rb = source_->block(il, 0, role).bytes;
                max_role_bytes = std::max(max_role_bytes, rb);
                layer_stride += rb;
            }
            if (max_role_bytes == 0 || layer_stride == 0) {
                continue;
            }
            const std::size_t n_experts = source_->layer_experts(il);
            const std::size_t chunk_exps = std::clamp<std::size_t>(
                (2ULL << 20) / max_role_bytes, 1u, 16u);

            for (std::size_t e0 = 0; e0 < n_experts; e0 += chunk_exps) {
                if (!wait_until_idle()) {
                    break;
                }

                const std::size_t e_end = std::min<std::size_t>(n_experts, e0 + chunk_exps);
                leases.clear();
                leases.reserve(e_end - e0);
                bool layer_class_full = false;
                for (std::size_t e = e0; e < e_end; ++e) {
                    auto lease = host_hs_pool_->acquire_free_warm_slot(il, e);
                    if (lease.valid()) {
                        leases.push_back(std::move(lease));
                    } else if (!host_hs_pool_->has_free_slot_for_layer(il)) {
                        if (shared_policy && cid < class_exhausted.size()) {
                            class_exhausted[cid] = true;
                        }
                        layer_class_full = true;
                        break;
                    }
                }
                if (leases.empty()) {
                    if (layer_class_full) {
                        break;
                    }
                    continue;
                }

                const std::size_t min_e = leases.front().expert();
                const std::size_t max_e = leases.back().expert();
                const std::size_t span = max_e - min_e + 1;
                bool aborted = false;

                for (std::size_t r = 0; r < 3; ++r) {
                    if (!source_->has_role(il, roles[r])) continue;
                    if (hs_warmer_stop_.load(std::memory_order_acquire)) {
                        aborted = true;
                        break;
                    }
                    const std::size_t rbytes = source_->block(il, min_e, roles[r]).bytes;
                    if (span == 1 && leases.size() == 1) {
                        (void) source_->read_contiguous(
                            il, min_e, 1, roles[r], leases[0].dest_ptrs()[r], rbytes,
                            /*verify_block_identity=*/true, /*use_direct=*/use_direct);
                    } else {
                        const std::size_t need = span * rbytes;
                        if (scratch.size() < need) {
                            scratch.resize(need);
                        }
                        (void) source_->read_contiguous(
                            il, min_e, span, roles[r], scratch.data(), need,
                            /*verify_block_identity=*/true, /*use_direct=*/use_direct);
                        for (auto & ls : leases) {
                            const std::size_t rel = ls.expert() - min_e;
                            std::memcpy(ls.dest_ptrs()[r], scratch.data() + rel * rbytes, rbytes);
                        }
                    }
                }

                if (aborted) {
                    for (auto & ls : leases) {
                        ls.rollback();
                    }
                    leases.clear();
                    break;
                }
                const std::size_t done_cnt = leases.size();
                for (auto & ls : leases) {
                    ls.commit(0);
                }
                leases.clear();
                hs_warmer_experts_.fetch_add(done_cnt, std::memory_order_relaxed);
                hs_warmer_bytes_.fetch_add(done_cnt * layer_stride, std::memory_order_relaxed);
            }
        }
        if (!hs_warmer_stop_.load(std::memory_order_acquire)) {
            hs_warmer_completed_.store(true, std::memory_order_release);
        }
    } catch (...) {
        // Best-effort P2 background warmer: any active leases are rolled back by RAII on unwind
        // without poisoning P0 inference state.
    }
    const std::uint64_t t1_ns = steady_now_ns();
    hs_warmer_ns_.store((t1_ns >= t0_ns) ? (t1_ns - t0_ns) : 0ULL, std::memory_order_release);
}

void HeteroExperts::stop_hs_warmer() noexcept {
    hs_warmer_stop_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(hs_warmer_mutex_);
    }
    hs_warmer_cv_.notify_all();
    if (hs_warmer_thread_.joinable()) {
        hs_warmer_thread_.join();
    }
}

void HeteroExperts::stop_workers() noexcept {
    finish_prefetch_wave(false);
    wait_cold_nvme_wave(false);
    if (!workers_.empty()) {
        {
            std::lock_guard<std::mutex> lock(wave_mutex_);
            workers_stop_ = true;
            ++wave_gen_;
        }
        wave_cv_.notify_all();
        for (auto & t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
        workers_.clear();
    }
}

void HeteroExperts::cleanup() noexcept {
    if (ss_prefetch_controller_) {
        router_signal_tap_.remove_observer(ss_prefetch_controller_.get());
        ss_prefetch_controller_->stop();
        ss_prefetch_controller_.reset();
    }
    bypass_prefetch_ring_.reset();
    stop_hs_warmer();
    stop_workers();
    free_probe_tensors();
#ifdef __linux__
    hetero_uring_.reset();
#endif
    for (auto & pb : pf_banks_) {
        if (pb.upload_event) {
            ggml_backend_event_free(pb.upload_event);
            pb.upload_event = nullptr;
        }
        pb.upload_backend = nullptr;
        pb.upload_pending = false;
    }
    // Synchronize all GPU devices before releasing pinned Host HS leases and unregistering pages.
    // Never dereference ds.gpu_backend here because ~llama_context() frees backends before
    // destroying HeteroExperts.
    {
        bool any_pinned_leases = false;
        for (const auto & ds : devices_) {
            if (!ds.pinned_hs_leases.empty()) {
                any_pinned_leases = true;
                break;
            }
        }
        if (any_pinned_leases) {
            (void) sync_all_pinned_devices();
        }
    }
    for (auto & ds : devices_) {
        ds.pinned_hs_leases.clear();
    }
    cold_lease_.reset();
    cold_executor_.reset();
    wave_retain_leases_.clear();
    unregister_pinned_hs();
    host_hs_pool_.reset();
    host_hs_ledger_.reset();
    for (auto & ds : devices_) {
        for (auto & rs : ds.resident_storage) {
            for (auto & buf : rs.buffers) {
                if (buf) {
                    ggml_backend_buffer_free(buf);
                    buf = nullptr;
                }
            }
            for (auto & role_sbufs : rs.scale_buffers) {
                for (auto & sbuf : role_sbufs) {
                    if (sbuf) {
                        ggml_backend_buffer_free(sbuf);
                        sbuf = nullptr;
                    }
                }
            }
        }
        ds.resident_storage.clear();
        if (ds.resident_ctx) {
            ggml_free(ds.resident_ctx);
            ds.resident_ctx = nullptr;
        }
        for (auto & cs : ds.classes) {
            for (auto & buf : cs.buffers) {
                if (buf) {
                    ggml_backend_buffer_free(buf);
                    buf = nullptr;
                }
            }
            for (auto & role_sbufs : cs.scale_buffers) {
                for (auto & sbuf : role_sbufs) {
                    if (sbuf) {
                        ggml_backend_buffer_free(sbuf);
                        sbuf = nullptr;
                    }
                }
            }
        }
        if (ds.paged_scalar_buf) {
            ggml_backend_buffer_free(ds.paged_scalar_buf);
            ds.paged_scalar_buf = nullptr;
        }
        ds.paged_scalar_scales.clear();
        if (ds.bank_ctx) {
            ggml_free(ds.bank_ctx);
            ds.bank_ctx = nullptr;
        }
    }
    if (pinned_ctrl_buf_) {
        ggml_backend_buffer_free(pinned_ctrl_buf_);
        pinned_ctrl_buf_ = nullptr;
        pinned_ids_ptr_ = nullptr;
        pinned_ids_cap_ = 0;
        pinned_slotmap_ptrs_.clear();
    }
    if (staging_buf_) {
        ggml_backend_buffer_free(staging_buf_);
        staging_buf_ = nullptr;
        staging_base_ = nullptr;
    }
    if (slot_map_buf_) {
        ggml_backend_buffer_free(slot_map_buf_);
        slot_map_buf_ = nullptr;
    }
    if (host_ctx_) {
        ggml_free(host_ctx_);
        host_ctx_ = nullptr;
    }
}

bool HeteroExperts::supports_layer(std::size_t layer) const noexcept {
    const std::size_t phys = resolve_phys_layer(layer);
    return phys < layer_owner_.size() && source_->is_moe_layer(phys) && layer_owner_[phys] < devices_.size();
}

bool HeteroExperts::is_layer_resident(std::size_t layer) const noexcept {
    const std::size_t phys = resolve_phys_layer(layer);
    if (phys >= phys_is_resident_.size() || !source_->is_moe_layer(phys)) {
        return false;
    }
    if (!finalized_) {
        return probe_mode_ == HeteroProbeMode::resident_all;
    }
    return phys_is_resident_[phys];
}

ggml_tensor * HeteroExperts::resident_tensor(std::size_t layer, Role role) const {
    const std::size_t phys = resolve_phys_layer(layer);
    if (phys >= layer_owner_.size() || !source_->is_moe_layer(phys) || layer_owner_[phys] >= devices_.size()) {
        throw Error(Failure::out_of_range, "HeteroExperts::resident_tensor layer out of range");
    }
    const auto & ds = devices_[layer_owner_[phys]];
    if (!finalized_) {
        if (phys >= ds.probe_tensors.size()) {
            return nullptr;
        }
        return ds.probe_tensors[phys][static_cast<std::size_t>(role)];
    }
    if (!phys_is_resident_[phys] || phys >= ds.resident_storage.size()) {
        return nullptr;
    }
    return ds.resident_storage[phys].tensors[static_cast<std::size_t>(role)];
}

ggml_tensor * HeteroExperts::resident_gate_up(std::size_t layer) const {
    if (layer_layout(layer) != ExpertLayout::fused_gate_up_2role) {
        return nullptr;
    }
    return resident_tensor(layer, Role::gate);
}

ggml_tensor * HeteroExperts::resident_scale(std::size_t layer, Role role, ScaleKind kind) const {
    const std::size_t phys = resolve_phys_layer(layer);
    if (phys >= layer_owner_.size() || !source_->is_moe_layer(phys) || layer_owner_[phys] >= devices_.size()) {
        throw Error(Failure::out_of_range, "HeteroExperts::resident_scale layer out of range");
    }
    const auto & ds = devices_[layer_owner_[phys]];
    const auto r = static_cast<std::size_t>(role);
    const auto k = static_cast<std::size_t>(kind);
    if (!finalized_) {
        if (phys >= ds.probe_scales.size()) {
            return nullptr;
        }
        return ds.probe_scales[phys][r][k];
    }
    if (!phys_is_resident_[phys] || phys >= ds.resident_storage.size()) {
        return nullptr;
    }
    return ds.resident_storage[phys].scale_tensors[r][k];
}

ggml_tensor * HeteroExperts::resident_gate_up_scale(std::size_t layer, ScaleKind kind) const {
    if (layer_layout(layer) != ExpertLayout::fused_gate_up_2role) {
        return nullptr;
    }
    return resident_scale(layer, Role::gate, kind);
}

bool HeteroExperts::wants_resident_route_observation() const noexcept {
    return finalized_ && config_.route_observer != nullptr && config_.resident_route_observation;
}

void HeteroExperts::observe_resident_route(std::size_t virt_layer, const ggml_tensor * ids_tensor) {
    if (!wants_resident_route_observation() || !ids_tensor) {
        return;
    }
    const std::size_t phys = resolve_phys_layer(virt_layer);
    if (phys >= source_->layers() || !source_->is_moe_layer(phys)) {
        return;
    }
    const std::size_t n_elems = static_cast<std::size_t>(ggml_nelements(ids_tensor));
    if (n_elems == 0) {
        return;
    }
    const std::size_t top_k = static_cast<std::size_t>(ids_tensor->ne[0]);
    const std::size_t n_tokens = top_k > 0 ? (n_elems / top_k) : 1;
    resident_obs_buf_.resize(n_elems);
    ggml_backend_tensor_get(ids_tensor, resident_obs_buf_.data(), 0, n_elems * sizeof(std::int32_t));
    config_.route_observer(batch_first_pos_, n_tokens, virt_layer, top_k,
                           resident_obs_buf_.data(), nullptr, config_.route_observer_data);
}

ggml_backend_t HeteroExperts::gpu_backend_for_layer(std::size_t layer) const {
    const std::size_t phys = resolve_phys_layer(layer);
    if (phys >= layer_owner_.size() || layer_owner_[phys] >= devices_.size()) {
        throw Error(Failure::out_of_range, "HeteroExperts::gpu_backend_for_layer layer out of range");
    }
    return devices_[layer_owner_[phys]].gpu_backend;
}

std::size_t HeteroExperts::owner_device_for_layer(std::size_t layer) const {
    const std::size_t phys = resolve_phys_layer(layer);
    if (phys >= layer_owner_.size() || layer_owner_[phys] >= devices_.size()) {
        throw Error(Failure::out_of_range, "HeteroExperts::owner_device_for_layer layer out of range");
    }
    return layer_owner_[phys];
}

bool HeteroExperts::cold_cpu_enabled_for_layer(std::size_t layer) const noexcept {
    if (is_layer_resident(layer)) {
        return false;
    }
    if (!finalized_) {
        return cold_cpu_enabled();
    }
    const std::size_t phys = resolve_phys_layer(layer);
    if (phys >= layer_owner_.size() || layer_owner_[phys] >= devices_.size()) {
        return false;
    }
    return devices_[layer_owner_[phys]].cold_cpu_active;
}

HeteroExpertStats HeteroExperts::stats() const noexcept {
    HeteroExpertStats out = stats_;
    out.capacity_residency_ratio = compute_capacity_residency_ratio();
    out.occupied_residency_ratio = compute_occupied_residency_ratio();
    compute_p0_io_percentiles(out.p0_nvme_p50_ms, out.p0_nvme_p95_ms);
    out.prefill_direct_reads = prefill_direct_reads_.load(std::memory_order_relaxed);
    out.prefill_direct_bytes = prefill_direct_bytes_.load(std::memory_order_relaxed);
    out.prefill_buffered_reads = prefill_buffered_reads_.load(std::memory_order_relaxed);
    out.prefill_buffered_bytes = prefill_buffered_bytes_.load(std::memory_order_relaxed);
    out.decode_direct_reads = decode_direct_reads_.load(std::memory_order_relaxed);
    out.decode_direct_bytes = decode_direct_bytes_.load(std::memory_order_relaxed);
    out.decode_buffered_reads = decode_buffered_reads_.load(std::memory_order_relaxed);
    out.decode_buffered_bytes = decode_buffered_bytes_.load(std::memory_order_relaxed);
    out.other_direct_reads = other_direct_reads_.load(std::memory_order_relaxed);
    out.other_direct_bytes = other_direct_bytes_.load(std::memory_order_relaxed);
    out.other_buffered_reads = other_buffered_reads_.load(std::memory_order_relaxed);
    out.other_buffered_bytes = other_buffered_bytes_.load(std::memory_order_relaxed);
    out.hs_warmer_active = hs_warmer_active_;
    out.hs_warmer_completed = hs_warmer_completed_.load(std::memory_order_acquire);
    out.hs_warmer_experts = hs_warmer_experts_.load(std::memory_order_relaxed);
    out.hs_warmer_bytes = hs_warmer_bytes_.load(std::memory_order_relaxed);
    out.hs_warmer_yields = hs_warmer_yields_.load(std::memory_order_relaxed);
    out.hs_warmer_ms = static_cast<double>(hs_warmer_ns_.load(std::memory_order_acquire)) / 1.0e6;
    return out;
}

std::vector<HeteroDeviceStats> HeteroExperts::device_stats() const {
    std::vector<HeteroDeviceStats> out;
    out.reserve(devices_.size());
    for (const auto & ds : devices_) {
        out.push_back(ds.dev_stats);
    }
    return out;
}

ggml_tensor * HeteroExperts::slot_map(std::size_t layer) const {
    if (layer >= slot_maps_.size() || !slot_maps_[layer]) {
        throw Error(Failure::out_of_range, "HeteroExperts::slot_map layer out of range");
    }
    return slot_maps_[layer];
}

ggml_tensor * HeteroExperts::bank_tensor(std::size_t layer, Role role) const {
    const std::size_t phys = resolve_phys_layer(layer);
    if (phys >= layer_owner_.size() || !source_->is_moe_layer(phys) || layer_owner_[phys] >= devices_.size()) {
        throw Error(Failure::out_of_range, "HeteroExperts::bank_tensor layer out of range");
    }
    const auto & ds = devices_[layer_owner_[phys]];
    if (!finalized_) {
        if (phys >= ds.probe_tensors.size()) {
            return nullptr;
        }
        return ds.probe_tensors[phys][static_cast<std::size_t>(role)];
    }
    if (phys_is_resident_[phys]) {
        return ds.resident_storage[phys].tensors[static_cast<std::size_t>(role)];
    }
    const std::size_t cid = ds.pool_plan.layers[phys].class_id;
    return ds.classes[cid].banks[static_cast<std::size_t>(role)];
}

ExpertLayout HeteroExperts::layer_layout(std::size_t layer) const {
    const std::size_t phys = resolve_phys_layer(layer);
    if (phys >= source_->layers()) {
        return ExpertLayout::none;
    }
    return source_->layer_layout(phys);
}

ggml_tensor * HeteroExperts::bank_gate_up(std::size_t layer) const {
    if (layer_layout(layer) != ExpertLayout::fused_gate_up_2role) {
        return nullptr;
    }
    return bank_tensor(layer, Role::gate);
}

ggml_tensor * HeteroExperts::bank_scale(std::size_t layer, Role role, ScaleKind kind) const {
    const std::size_t phys = resolve_phys_layer(layer);
    if (phys >= layer_owner_.size() || !source_->is_moe_layer(phys) || layer_owner_[phys] >= devices_.size()) {
        throw Error(Failure::out_of_range, "HeteroExperts::bank_scale layer out of range");
    }
    const auto & ds = devices_[layer_owner_[phys]];
    const auto r = static_cast<std::size_t>(role);
    const auto k = static_cast<std::size_t>(kind);
    if (!finalized_) {
        if (phys >= ds.probe_scales.size()) {
            return nullptr;
        }
        return ds.probe_scales[phys][r][k];
    }
    if (phys_is_resident_[phys]) {
        return ds.resident_storage[phys].scale_tensors[r][k];
    }
    if (phys < ds.paged_scalar_scales.size() && ds.paged_scalar_scales[phys][r][k] != nullptr) {
        return ds.paged_scalar_scales[phys][r][k];
    }
    const std::size_t cid = ds.pool_plan.layers[phys].class_id;
    return ds.classes[cid].scale_banks[r][k];
}

ggml_tensor * HeteroExperts::bank_gate_up_scale(std::size_t layer, ScaleKind kind) const {
    if (layer_layout(layer) != ExpertLayout::fused_gate_up_2role) {
        return nullptr;
    }
    return bank_scale(layer, Role::gate, kind);
}

ggml_tensor * HeteroExperts::build_cold_branch(ggml_context * ctx,
                                               ggml_tensor * cur_2d,
                                               ggml_tensor * slots_2d,
                                               std::size_t layer) {
    const std::size_t phys = resolve_phys_layer(layer);
    if (!ggml_is_contiguous(cur_2d)) {
        cur_2d = ggml_cont(ctx, cur_2d);
    }
    // Depend ONLY on cur_2d (computed in the previous split before GET_ROWS + hot MUL_MAT_ID),
    // NOT on slots_2d (written by the current GPU split). llama-graph.cpp expands `experts`
    // before calling build_cold_branch(), so ggml_backend_sched strictly orders the GPU hot
    // split (and on_copy_slot_map) before this CPU split while prefetching cur_2d via
    // ggml_backend_sched_prefetch_inputs() — enabling true 3-way concurrency:
    //   GPU hot MUL_MAT_ID / H2D  ||  CPU Phase-1 Cold-CPU  ||  io_uring Phase-2 NVMe
    // and eliminating redundant slots_2d D2H + GPU stream syncs (0 ggml/ diff).
    ggml_tensor * args[] = { cur_2d };
    auto * output = ggml_custom_4d(
        ctx, GGML_TYPE_F32, cur_2d->ne[0], slots_2d->ne[0], slots_2d->ne[1], 1,
        args, 1, &HeteroExperts::cold_cpu_callback, 1, this);
    static_assert(sizeof(output->op_params) - sizeof(std::int32_t) >=
                  sizeof(ggml_custom_op_t) + 2 * sizeof(void *));
    output->op_params[GGML_MAX_OP_PARAMS / sizeof(std::int32_t) - 1] =
        static_cast<std::int32_t>(phys);
    return output;
}

void HeteroExperts::cold_cpu_callback(ggml_tensor * output, int thread, int /*threads*/,
                                      void * userdata) noexcept {
    if (thread != 0 || !userdata || !output) {
        return;
    }
    auto & self = *static_cast<HeteroExperts *>(userdata);
    const auto layer = static_cast<std::size_t>(
        output->op_params[GGML_MAX_OP_PARAMS / sizeof(std::int32_t) - 1]);
    self.evaluate_cold_cpu(output, layer);
}

void HeteroExperts::evaluate_cold_cpu(ggml_tensor * output, std::size_t layer) noexcept {
    auto clear_cold_state = [&]() noexcept {
        cold_lease_.reset();
        cold_pending_layer_ = kMissing;
        cold_pending_count_ = 0;
        cold_pending_n_tokens_ = 0;
        cold_pending_top_k_ = 0;
        cold_p1_slots_.clear();
        cold_p1_ranks_.clear();
        cold_p2_slots_.clear();
        cold_p2_ranks_.clear();
        cold_p1_matrix_.clear();
        cold_p2_matrix_.clear();
        cold_p1_active_count_ = 0;
        cold_p2_active_count_ = 0;
    };
    try {
        if (!cold_executor_ || !cold_lease_.has_value() || cold_pending_layer_ != layer ||
            cold_pending_count_ == 0 || !output->src[0] || !output->src[0]->data) {
            wait_cold_nvme_wave(/*rethrow=*/true);
            std::memset(output->data, 0, ggml_nbytes(output));
            clear_cold_state();
            return;
        }

        // Two-phase Cold-CPU / NVMe overlap (0 ggml/ diff, strictly disjoint SlotPool physical slots):
        //   Phase 1: compute already-ready Host HS cold experts IMMEDIATELY while background NVMe
        //            reads for Phase 2 experts are still in flight!
        //   Phase 2: wait for NVMe wave completion, then compute only the newly loaded experts.
        // Single-token decode keeps the compact 1-token fast path untouched; small-batch decode
        // (2 <= n_tokens <= max_cold_batch_tokens_) uses ggml_mul_mat_id native batch grouping.
        std::memset(output->data, 0, ggml_nbytes(output));

        const bool is_multi_tok = (cold_pending_n_tokens_ > 1);
        std::uint64_t total_exec_ns = 0;
        std::uint64_t total_stage_ns = 0;
        const bool has_p1 = is_multi_tok ? (cold_p1_active_count_ > 0) : !cold_p1_slots_.empty();
        if (has_p1) {
            const auto t0 = Clock::now();
            const std::uint64_t t0_ns = stage_trace_enabled_ ? steady_now_ns() : 0;
            RoctxScope roctx_cold1(roctx_range_push_fn_, roctx_range_pop_fn_,
                                   roctx_enabled_ ? "ppr:cold_cpu_exec_p1_hs" : nullptr);
            if (!is_multi_tok) {
                cold_executor_->execute_subset(
                    layer, output->src[0]->data, *cold_lease_,
                    cold_p1_slots_.data(), cold_p1_ranks_.data(), cold_p1_slots_.size(),
                    output->data, output->nb[1]);
            } else {
                cold_executor_->execute_batch_subset(
                    layer, output->src[0]->data, cold_pending_n_tokens_, output->src[0]->nb[1],
                    *cold_lease_, cold_p1_matrix_.data(), cold_pending_top_k_,
                    output->data, output->nb[1], output->nb[2]);
            }
            const std::uint64_t dt_ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count());
            total_exec_ns += dt_ns;
            if (stage_trace_enabled_) {
                const std::uint64_t t1_ns = steady_now_ns();
                total_stage_ns += (t1_ns >= t0_ns ? (t1_ns - t0_ns) : dt_ns);
                record_trace_event("cold_cpu_exec_p1", t0_ns, t1_ns, layer,
                                   is_multi_tok ? cold_p1_active_count_ : cold_p1_slots_.size(), true);
            }
        }

        wait_cold_nvme_wave(/*rethrow=*/true);

        const bool has_p2 = is_multi_tok ? (cold_p2_active_count_ > 0) : !cold_p2_slots_.empty();
        if (has_p2) {
            const auto t0 = Clock::now();
            const std::uint64_t t0_ns = stage_trace_enabled_ ? steady_now_ns() : 0;
            RoctxScope roctx_cold2(roctx_range_push_fn_, roctx_range_pop_fn_,
                                   roctx_enabled_ ? "ppr:cold_cpu_exec_p2_nvme" : nullptr);
            if (!is_multi_tok) {
                cold_executor_->execute_subset(
                    layer, output->src[0]->data, *cold_lease_,
                    cold_p2_slots_.data(), cold_p2_ranks_.data(), cold_p2_slots_.size(),
                    output->data, output->nb[1]);
            } else {
                cold_executor_->execute_batch_subset(
                    layer, output->src[0]->data, cold_pending_n_tokens_, output->src[0]->nb[1],
                    *cold_lease_, cold_p2_matrix_.data(), cold_pending_top_k_,
                    output->data, output->nb[1], output->nb[2]);
            }
            const std::uint64_t dt_ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count());
            total_exec_ns += dt_ns;
            if (stage_trace_enabled_) {
                const std::uint64_t t1_ns = steady_now_ns();
                total_stage_ns += (t1_ns >= t0_ns ? (t1_ns - t0_ns) : dt_ns);
                record_trace_event("cold_cpu_exec_p2", t0_ns, t1_ns, layer,
                                   is_multi_tok ? cold_p2_active_count_ : cold_p2_slots_.size(), true);
            }
        }

        cold_lease_->commit();
        stats_.cold_cpu_experts += cold_pending_count_;
        stats_.cold_cpu_ns += total_exec_ns;
        if (layer < layer_decode_stats_.size()) {
            layer_decode_stats_[layer].cold_cpu_experts += cold_pending_count_;
        }
        if (stage_trace_enabled_) {
            stats_.stage_decode.cold_cpu_exec_ns += total_stage_ns;
        }
        if (layer < layer_owner_.size()) {
            auto & dst_dev = devices_[layer_owner_[layer]].dev_stats;
            dst_dev.cold_cpu_experts += cold_pending_count_;
            dst_dev.cold_cpu_ns += total_exec_ns;
        }
        clear_cold_state();
    } catch (const Error & err) {
        wait_cold_nvme_wave(/*rethrow=*/false);
        clear_cold_state();
        has_failure_ = true;
        last_failure_ = err.failure;
        last_error_ = err.what();
        ++stats_.groups_failed;
        std::fprintf(stderr, "[ppr-hetero] ERROR in cold CPU compute at layer %zu: %s\n",
                     layer, last_error_.c_str());
        std::memset(output->data, 0, ggml_nbytes(output));
    } catch (const std::exception & err) {
        wait_cold_nvme_wave(/*rethrow=*/false);
        clear_cold_state();
        has_failure_ = true;
        last_failure_ = Failure::compute;
        last_error_ = err.what();
        ++stats_.groups_failed;
        std::fprintf(stderr, "[ppr-hetero] ERROR in cold CPU compute at layer %zu: %s\n",
                     layer, last_error_.c_str());
        std::memset(output->data, 0, ggml_nbytes(output));
    } catch (...) {
        wait_cold_nvme_wave(/*rethrow=*/false);
        clear_cold_state();
        has_failure_ = true;
        last_failure_ = Failure::compute;
        last_error_ = "unknown exception in cold CPU compute";
        ++stats_.groups_failed;
        std::memset(output->data, 0, ggml_nbytes(output));
    }
}

void HeteroExperts::decay_frequencies() noexcept {
    for (auto & layer_f : expert_freq_) {
        for (auto & f : layer_f) {
            f >>= 1;
        }
    }
}

void HeteroExperts::maybe_promote_to_protected(const DeviceState & dev, ClassStorage & cls,
                                               std::size_t slot, std::size_t il, std::size_t expert) {
    if (dev.effective_vram_policy != HeteroVramPolicy::freq_2q || cls.protected_cap == 0) {
        return;
    }
    auto & ent = cls.entries[slot];
    if (ent.protected_hot) {
        return;
    }
    const std::uint16_t my_freq = expert_freq_[il][expert];
    if (my_freq < 8) {
        return;
    }
    if (cls.protected_count < cls.protected_cap) {
        ent.protected_hot = true;
        ++cls.protected_count;
        return;
    }
    std::size_t weakest = kMissing;
    std::uint16_t weakest_freq = UINT16_MAX;
    std::uint64_t weakest_use = UINT64_MAX;
    for (std::size_t s = 0; s < cls.slots; ++s) {
        const auto & cand = cls.entries[s];
        if (!cand.occupied || !cand.protected_hot || s == slot) {
            continue;
        }
        const std::uint16_t cf = expert_freq_[cand.layer][cand.expert];
        if (cf < weakest_freq || (cf == weakest_freq && cand.last_use < weakest_use)) {
            weakest = s;
            weakest_freq = cf;
            weakest_use = cand.last_use;
        }
    }
    if (weakest != kMissing && my_freq > weakest_freq) {
        cls.entries[weakest].protected_hot = false;
        ent.protected_hot = true;
    }
}

std::uint16_t HeteroExperts::coldest_vram_freq(const ClassStorage & cls, std::size_t il,
                                               bool respect_grace) const noexcept {
    std::uint16_t min_f = UINT16_MAX;
    for (std::size_t s = 0; s < cls.slots; ++s) {
        const auto & ent = cls.entries[s];
        if (!ent.occupied) {
            return 0;
        }
        if (ent.layer == il && seen_gen_[ent.expert] == current_gen_) {
            continue;
        }
        if (respect_grace && ent.grace_until_step > decode_steps_) {
            continue;
        }
        const std::uint16_t f = expert_freq_[ent.layer][ent.expert];
        if (f < min_f) {
            min_f = f;
        }
    }
    return min_f;
}

std::size_t HeteroExperts::select_vram_victim(const DeviceState & dev, ClassStorage & cls,
                                              std::size_t il,
                                              bool allow_grace_override,
                                              bool * out_overrode_grace) const {
    if (out_overrode_grace) {
        *out_overrode_grace = false;
    }

    // Track a guaranteed-progress fallback victim among unused slots currently inside their
    // promotion grace window so mandatory GPU demand NEVER deadlocks when CS is full.
    std::size_t grace_victim = kMissing;
    std::uint16_t grace_min_freq = UINT16_MAX;
    std::uint64_t grace_oldest = UINT64_MAX;
    auto consider_grace = [&](std::size_t s, const SlotEntry & ent) {
        const std::uint16_t cf = expert_freq_[ent.layer][ent.expert];
        if (cf < grace_min_freq || (cf == grace_min_freq && ent.last_use < grace_oldest)) {
            grace_min_freq = cf;
            grace_oldest = ent.last_use;
            grace_victim = s;
        }
    };

    if (dev.cold_cpu_active) {
        // Under Cold-CPU mode, VRAM holds the hottest resident experts:
        // Priority 0: free slot;
        // Priority 1: lowest decayed freq non-grace slot (tie-break oldest);
        // Priority 2 (mandatory fallback): lowest decayed freq grace-protected unused slot.
        std::size_t victim = kMissing;
        std::uint16_t min_freq = UINT16_MAX;
        std::uint64_t oldest = UINT64_MAX;
        for (std::size_t s = 0; s < cls.slots; ++s) {
            const auto & ent = cls.entries[s];
            if (!ent.occupied) {
                return s;
            }
            if (ent.layer == il && seen_gen_[ent.expert] == current_gen_) {
                continue;
            }
            if (ent.grace_until_step > decode_steps_) {
                consider_grace(s, ent);
                continue;
            }
            const std::uint16_t cf = expert_freq_[ent.layer][ent.expert];
            if (cf < min_freq || (cf == min_freq && ent.last_use < oldest)) {
                min_freq = cf;
                oldest = ent.last_use;
                victim = s;
            }
        }
        if (victim != kMissing) {
            return victim;
        }
        if (allow_grace_override && grace_victim != kMissing) {
            if (out_overrode_grace) {
                *out_overrode_grace = true;
            }
            return grace_victim;
        }
        return kMissing;
    }

    if (dev.effective_vram_policy == HeteroVramPolicy::lru || cls.protected_cap == 0) {
        std::size_t victim = kMissing;
        std::uint64_t oldest = UINT64_MAX;
        for (std::size_t s = 0; s < cls.slots; ++s) {
            const auto & ent = cls.entries[s];
            if (!ent.occupied) {
                return s;
            }
            if (ent.layer == il && seen_gen_[ent.expert] == current_gen_) {
                continue;
            }
            if (ent.grace_until_step > decode_steps_) {
                consider_grace(s, ent);
                continue;
            }
            if (ent.last_use < oldest) {
                oldest = ent.last_use;
                victim = s;
            }
        }
        if (victim != kMissing) {
            return victim;
        }
        if (allow_grace_override && grace_victim != kMissing) {
            if (out_overrode_grace) {
                *out_overrode_grace = true;
            }
            return grace_victim;
        }
        return kMissing;
    }

    // Frequency-protected 2Q:
    // Priority 0: free -> Priority 1: oldest non-grace Probation -> Priority 2: weakest non-grace Protected
    // -> Priority 3 (mandatory fallback): weakest grace-protected unused slot.
    std::size_t prob_victim = kMissing;
    std::uint64_t prob_oldest = UINT64_MAX;
    std::size_t prot_victim = kMissing;
    std::uint16_t prot_min_freq = UINT16_MAX;
    std::uint64_t prot_oldest = UINT64_MAX;

    for (std::size_t s = 0; s < cls.slots; ++s) {
        const auto & ent = cls.entries[s];
        if (!ent.occupied) {
            return s;
        }
        if (ent.layer == il && seen_gen_[ent.expert] == current_gen_) {
            continue;
        }
        if (ent.grace_until_step > decode_steps_) {
            consider_grace(s, ent);
            continue;
        }
        if (!ent.protected_hot) {
            if (ent.last_use < prob_oldest) {
                prob_oldest = ent.last_use;
                prob_victim = s;
            }
        } else {
            const std::uint16_t cf = expert_freq_[ent.layer][ent.expert];
            if (cf < prot_min_freq || (cf == prot_min_freq && ent.last_use < prot_oldest)) {
                prot_min_freq = cf;
                prot_oldest = ent.last_use;
                prot_victim = s;
            }
        }
    }
    const std::size_t regular = prob_victim != kMissing ? prob_victim : prot_victim;
    if (regular != kMissing) {
        return regular;
    }
    if (allow_grace_override && grace_victim != kMissing) {
        if (out_overrode_grace) {
            *out_overrode_grace = true;
        }
        return grace_victim;
    }
    return kMissing;
}

bool HeteroExperts::use_direct_io_for_phase(HeteroBatchPhase phase) const noexcept {
    if (!source_->has_direct_io()) {
        return false;
    }
    switch (direct_io_mode_) {
        case IoDirectMode::off:
            return false;
        case IoDirectMode::all:
        case IoDirectMode::auto_select:
            return true;
        case IoDirectMode::prefill_only:
            return phase == HeteroBatchPhase::prefill ||
                   phase == HeteroBatchPhase::prefill_final;
    }
    return false;
}

void HeteroExperts::record_phase_io(HeteroBatchPhase phase, bool is_direct,
                                    std::uint64_t reqs, std::uint64_t bytes) const noexcept {
    if (phase == HeteroBatchPhase::prefill || phase == HeteroBatchPhase::prefill_final) {
        if (is_direct) {
            prefill_direct_reads_.fetch_add(reqs, std::memory_order_relaxed);
            prefill_direct_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        } else {
            prefill_buffered_reads_.fetch_add(reqs, std::memory_order_relaxed);
            prefill_buffered_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        }
    } else if (phase == HeteroBatchPhase::decode) {
        if (is_direct) {
            decode_direct_reads_.fetch_add(reqs, std::memory_order_relaxed);
            decode_direct_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        } else {
            decode_buffered_reads_.fetch_add(reqs, std::memory_order_relaxed);
            decode_buffered_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        }
    } else {
        if (is_direct) {
            other_direct_reads_.fetch_add(reqs, std::memory_order_relaxed);
            other_direct_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        } else {
            other_buffered_reads_.fetch_add(reqs, std::memory_order_relaxed);
            other_buffered_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        }
    }
}

void HeteroExperts::read_role_from_source(std::size_t layer, std::size_t expert, std::size_t role_idx,
                                          unsigned char * dst_staging, unsigned char * dst_hs,
                                          std::size_t bytes, std::size_t worker_idx,
                                          bool use_direct, HeteroBatchPhase phase) const {
    const auto role = roles[role_idx];
    if (use_direct && !worker_bounces_.empty() && source_->has_direct_io()) {
        const auto & wb = worker_bounces_[worker_idx < worker_bounces_.size() ? worker_idx : 0];
        const auto page = static_cast<std::size_t>(source_->page_size());
        const auto page_mask = static_cast<std::uint64_t>(page - 1);
        const auto blk = source_->block(layer, expert, role);
        const std::uint64_t aligned_off = blk.offset & ~page_mask;
        const std::size_t head = static_cast<std::size_t>(blk.offset - aligned_off);
        const std::size_t need_end = capacity_add(head, blk.bytes);
        const std::size_t aligned_len = align_up_sz(need_end, page);
        if (aligned_len > wb.usable) {
            throw Error(Failure::insufficient_budget, "HeteroExperts O_DIRECT bounce too small");
        }
        source_->record_read_request(1);
        const int dfd = source_->shard_direct_fd(blk.shard);
        std::size_t done = 0;
        int sys_err = 0;
        while (done < aligned_len) {
            const ssize_t n = ::pread(dfd, wb.aligned + done, aligned_len - done,
                                      static_cast<off_t>(aligned_off + done));
            if (n > 0) {
                done += static_cast<std::size_t>(n);
                if (done >= need_end && done < aligned_len) {
                    break;
                }
            } else if (n == 0) {
                break;
            } else if (errno != EINTR) {
                sys_err = errno;
                break;
            }
        }
        if (sys_err != 0 || done < need_end) {
            throw Error(sys_err ? Failure::io : Failure::short_read,
                        "HeteroExperts O_DIRECT read failed", done > head ? done - head : 0,
                        sys_err, blk.offset);
        }
        record_phase_io(phase, /*is_direct=*/true, 1, aligned_len);
        const unsigned char * src_hot = wb.aligned + head;
        if (dst_staging) {
            std::memcpy(dst_staging, src_hot, blk.bytes);
        }
        if (dst_hs) {
            std::memcpy(dst_hs, src_hot, blk.bytes);
        }
        source_->validate_and_advise_extent(layer, expert, 1, role, src_hot, blk.bytes,
                                            /*verify_block_identity=*/false,
                                            /*apply_fadv_dontneed=*/false);
        return;
    }

    const bool fallback_direct = use_direct && source_->has_direct_io();
    if (dst_hs) {
        const std::size_t got = source_->read_contiguous(
            layer, expert, 1, role, dst_hs, bytes, /*verify_block_identity=*/false, fallback_direct);
        if (got != bytes) {
            throw Error(Failure::short_read, "HeteroExperts short expert read");
        }
        record_phase_io(phase, fallback_direct, 1, bytes);
        if (dst_staging) {
            std::memcpy(dst_staging, dst_hs, bytes);
        }
        return;
    }

    const std::size_t got = source_->read_contiguous(
        layer, expert, 1, role, dst_staging, bytes, /*verify_block_identity=*/false, fallback_direct);
    if (got != bytes) {
        throw Error(Failure::short_read, "HeteroExperts short expert read");
    }
    record_phase_io(phase, fallback_direct, 1, bytes);
}

void HeteroExperts::launch_cold_nvme_into_lease(std::size_t il, std::size_t dev_idx, std::size_t cid,
                                                const std::vector<std::int32_t> & cold_ids,
                                                const SlotPool::DecodeLease & lease,
                                                const std::vector<std::uint8_t> & pre_ready,
                                                bool async) {
    const auto & cls = devices_[dev_idx].classes[cid];
    std::vector<std::uint8_t> ready_mask(cold_ids.size(), 0);
    std::size_t nvme_count = 0;
    for (std::size_t s = 0; s < cold_ids.size(); ++s) {
        const bool already = lease.already_ready()[s] || (s < pre_ready.size() && pre_ready[s] != 0);
        if (already) {
            ready_mask[s] = 1;
            ++stats_.host_hs_hits;
            continue;
        }
        // Check BypassPrefetchRing (including late-adoption of an in-flight P2 read) before
        // issuing a P0 NVMe read. On hit, data is promoted directly into lease.dest_ptrs()[s].
        if (bypass_prefetch_ring_) {
            const auto e = static_cast<std::size_t>(cold_ids[s]);
            bool was_late = false;
            if (bypass_prefetch_ring_->try_consume(
                    il, e, /*wait_if_inflight=*/true,
                    lease.dest_ptrs()[s], cls.role_bytes, was_late)) {
                ready_mask[s] = 1;
                ++stats_.host_hs_hits;
                continue;
            }
        }
        ++nvme_count;
    }
    if (nvme_count == 0) {
        return;
    }

    const std::size_t active_roles = source_->active_role_count(il);
    source_->verify_identity();
    const bool use_direct = use_direct_io_for_phase(batch_phase_);
    const bool can_async_uring =
#ifdef __linux__
        (hetero_uring_ != nullptr);
#else
        false;
#endif
    if (worker_count_ > 0 || can_async_uring) {
        std::vector<WaveTask> raw_cold;
        raw_cold.reserve(nvme_count * 3);
        for (std::size_t s = 0; s < cold_ids.size(); ++s) {
            if (ready_mask[s]) {
                continue;
            }
            const auto e = static_cast<std::size_t>(cold_ids[s]);
            const auto & dsts = lease.dest_ptrs()[s];
            for (std::size_t r = 0; r < 3; ++r) {
                if (cls.role_bytes[r] == 0) continue;
                raw_cold.push_back(WaveTask{0, 0, e, 0, static_cast<std::uint8_t>(r), dsts[r], kMissing});
            }
        }
        build_coalesced_groups(il, raw_cold, wave_coalesced_groups_);
        stats_.nvme_coalesced_reads += wave_coalesced_groups_.size();
        for (const auto & cg : wave_coalesced_groups_) {
            if (cg.items.size() > 1) {
                stats_.nvme_coalesced_blocks += cg.items.size();
            }
        }

        wave_phase_ = batch_phase_;
        wave_use_direct_ = use_direct;
        wave_layer_ = il;
        wave_device_id_ = dev_idx;
        wave_class_id_ = cid;
        wave_item_count_ = 0;
        wave_error_ = nullptr;

        cold_wave_in_flight_ = true;
        cold_wave_layer_ = il;
        cold_wave_nvme_count_ = nvme_count;
        cold_wave_stride_ = cls.stride;
        cold_wave_active_roles_ = active_roles;
        cold_wave_launch_ns_ = stage_trace_enabled_ ? steady_now_ns() : 0;
        cold_wave_p0_active_ = true;
        cold_wave_p0_released_.store(false, std::memory_order_release);
        cold_wave_io_done_ns_.store(0, std::memory_order_release);
        cold_wave_p0_start_ns_ = steady_now_ns();
        p0_active_io_.fetch_add(1, std::memory_order_acq_rel);

#ifdef __linux__
        if (hetero_uring_ && !wave_coalesced_groups_.empty()) {
            const std::size_t n_groups = wave_coalesced_groups_.size();
            const std::size_t qd = std::min<std::size_t>(uring_qd_, n_groups);
            const auto page = static_cast<std::size_t>(source_->page_size());
            const auto page_mask = static_cast<std::uint64_t>(page - 1);

            if (uring_bounces_.size() < qd) {
                uring_bounces_.resize(qd);
            }
            cold_uring_slots_.assign(qd, ColdUringSlot{});
            cold_uring_free_slots_.clear();
            cold_uring_free_slots_.reserve(qd);
            for (std::size_t s = 0; s < qd; ++s) {
                cold_uring_free_slots_.push_back(s);
            }
            cold_wave_uring_active_ = true;
            cold_wave_uring_use_direct_ = use_direct;
            cold_wave_uring_next_g_ = 0;
            cold_wave_uring_in_flight_ = 0;

            std::uint32_t queued_now = 0;
            while (cold_wave_uring_next_g_ < n_groups && !cold_uring_free_slots_.empty()) {
                const std::size_t slot = cold_uring_free_slots_.back();
                const auto & grp = wave_coalesced_groups_[cold_wave_uring_next_g_];
                const int fd = use_direct ? source_->shard_direct_fd(grp.shard) : source_->shard_fd(grp.shard);
                const std::uint64_t aligned_off = use_direct ? (grp.offset & ~page_mask) : grp.offset;
                const std::size_t head = use_direct ? static_cast<std::size_t>(grp.offset - aligned_off) : 0;
                const std::size_t need_end = capacity_add(head, grp.span_bytes);
                const std::size_t read_len = use_direct ? align_up_sz(need_end, page) : need_end;

                unsigned char * buf_ptr = nullptr;
                bool direct_into_dst = false;
                if (grp.items.size() == 1 && grp.items[0].direct_dst != nullptr &&
                    head == 0 && read_len == grp.items[0].bytes &&
                    (!use_direct || (reinterpret_cast<std::uintptr_t>(grp.items[0].direct_dst) & page_mask) == 0)) {
                    buf_ptr = grp.items[0].direct_dst;
                    direct_into_dst = true;
                } else {
                    const std::size_t alloc_need = capacity_add(read_len, page);
                    if (uring_bounces_[slot].size() < alloc_need) {
                        uring_bounces_[slot].resize(alloc_need);
                    }
                    const auto raw_p = reinterpret_cast<std::uintptr_t>(uring_bounces_[slot].data());
                    const auto aligned_p = (raw_p + static_cast<std::uintptr_t>(page - 1)) &
                                           ~static_cast<std::uintptr_t>(page - 1);
                    buf_ptr = reinterpret_cast<unsigned char *>(aligned_p);
                }

                if (!hetero_uring_->try_queue_read(fd, static_cast<std::uint64_t>(slot),
                                                   aligned_off, buf_ptr, read_len)) {
                    break;
                }
                cold_uring_free_slots_.pop_back();
                cold_uring_slots_[slot] = ColdUringSlot{
                    cold_wave_uring_next_g_, head, need_end, read_len, buf_ptr, direct_into_dst};
                source_->record_read_request(1);
                ++cold_wave_uring_next_g_;
                ++cold_wave_uring_in_flight_;
                ++queued_now;
            }
            if (queued_now > 0) {
                hetero_uring_->submit_and_wait(0U);
                ++stats_.nvme_uring_submits;
                stats_.nvme_uring_reqs += queued_now;
                source_->record_uring_submit(1, queued_now);
            }
            if (!async) {
                wait_cold_nvme_wave(/*rethrow=*/true);
            }
            return;
        }
#endif

        wave_tasks_.clear();
        for (std::size_t g = 0; g < wave_coalesced_groups_.size(); ++g) {
            WaveTask wt{};
            wt.coalesced_group_idx = g;
            wave_tasks_.push_back(wt);
        }
        wave_is_prefetch_ = false;
        pf_cancel_.store(0, std::memory_order_relaxed);
        wave_next_task_.store(0, std::memory_order_relaxed);

        {
            std::lock_guard<std::mutex> lock(wave_mutex_);
            wave_remaining_ = worker_count_;
            ++wave_gen_;
        }
        wave_cv_.notify_all();
        if (!async) {
            wait_cold_nvme_wave(/*rethrow=*/true);
        }
        return;
    }

    const std::uint64_t sync_p0_t0 = steady_now_ns();
    p0_active_io_.fetch_add(1, std::memory_order_acq_rel);
    struct SyncP0Guard {
        HeteroExperts * self;
        std::atomic<std::uint32_t> & active;
        ~SyncP0Guard() noexcept {
            if (active.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                self->notify_p0_idle_all();
            }
        }
    } sync_p0_guard{this, p0_active_io_};
    for (std::size_t s = 0; s < cold_ids.size(); ++s) {
        if (ready_mask[s]) {
            continue;
        }
        const auto e = static_cast<std::size_t>(cold_ids[s]);
        const auto & dsts = lease.dest_ptrs()[s];
        for (std::size_t r = 0; r < 3; ++r) {
            if (cls.role_bytes[r] == 0) continue;
            read_role_from_source(il, e, r, nullptr, dsts[r], cls.role_bytes[r], 0,
                                  use_direct, batch_phase_);
        }
    }
    const std::uint64_t sync_p0_t1 = steady_now_ns();
    if (sync_p0_t1 >= sync_p0_t0) {
        const std::uint64_t dt = sync_p0_t1 - sync_p0_t0;
        record_p0_io_sample(dt, nvme_count);
        if (ss_prefetch_controller_) {
            token_p0_wait_ns_ += dt;
            token_p0_io_service_ns_ += dt;
            token_p0_nvme_experts_ += nvme_count;
        }
    }
    source_->verify_identity();
    stats_.nvme_reads += nvme_count;
    stats_.nvme_blocks_read += nvme_count * active_roles;
    stats_.nvme_bytes += nvme_count * cls.stride;
}

void HeteroExperts::wait_cold_nvme_wave(bool rethrow) {
    if (!cold_wave_in_flight_) {
        return;
    }
    const std::uint64_t t_w0 = steady_now_ns();
    RoctxScope roctx_cpw(roctx_range_push_fn_, roctx_range_pop_fn_,
                         (rethrow && roctx_enabled_) ? "ppr:cold_prep_decode" : nullptr);

    const std::size_t il = cold_wave_layer_;
    const std::size_t nvme_count = cold_wave_nvme_count_;
    const std::size_t stride = cold_wave_stride_;
    const std::size_t active_roles = cold_wave_active_roles_;
    const std::uint64_t launch_ns = cold_wave_launch_ns_;
    std::exception_ptr err;

#ifdef __linux__
    if (cold_wave_uring_active_) {
        const std::size_t n_groups = wave_coalesced_groups_.size();
        const auto page = static_cast<std::size_t>(source_->page_size());
        const auto page_mask = static_cast<std::uint64_t>(page - 1);
        const bool use_direct = cold_wave_uring_use_direct_;

        while ((cold_wave_uring_in_flight_ > 0 || cold_wave_uring_next_g_ < n_groups) && !err) {
            std::uint32_t queued_now = 0;
            while (cold_wave_uring_next_g_ < n_groups && !cold_uring_free_slots_.empty()) {
                const std::size_t slot = cold_uring_free_slots_.back();
                const auto & grp = wave_coalesced_groups_[cold_wave_uring_next_g_];
                const int fd = use_direct ? source_->shard_direct_fd(grp.shard) : source_->shard_fd(grp.shard);
                const std::uint64_t aligned_off = use_direct ? (grp.offset & ~page_mask) : grp.offset;
                const std::size_t head = use_direct ? static_cast<std::size_t>(grp.offset - aligned_off) : 0;
                const std::size_t need_end = capacity_add(head, grp.span_bytes);
                const std::size_t read_len = use_direct ? align_up_sz(need_end, page) : need_end;

                unsigned char * buf_ptr = nullptr;
                bool direct_into_dst = false;
                if (grp.items.size() == 1 && grp.items[0].direct_dst != nullptr &&
                    head == 0 && read_len == grp.items[0].bytes &&
                    (!use_direct || (reinterpret_cast<std::uintptr_t>(grp.items[0].direct_dst) & page_mask) == 0)) {
                    buf_ptr = grp.items[0].direct_dst;
                    direct_into_dst = true;
                } else {
                    const std::size_t alloc_need = capacity_add(read_len, page);
                    if (uring_bounces_[slot].size() < alloc_need) {
                        uring_bounces_[slot].resize(alloc_need);
                    }
                    const auto raw_p = reinterpret_cast<std::uintptr_t>(uring_bounces_[slot].data());
                    const auto aligned_p = (raw_p + static_cast<std::uintptr_t>(page - 1)) &
                                           ~static_cast<std::uintptr_t>(page - 1);
                    buf_ptr = reinterpret_cast<unsigned char *>(aligned_p);
                }

                if (!hetero_uring_->try_queue_read(fd, static_cast<std::uint64_t>(slot),
                                                   aligned_off, buf_ptr, read_len)) {
                    break;
                }
                cold_uring_free_slots_.pop_back();
                cold_uring_slots_[slot] = ColdUringSlot{
                    cold_wave_uring_next_g_, head, need_end, read_len, buf_ptr, direct_into_dst};
                source_->record_read_request(1);
                ++cold_wave_uring_next_g_;
                ++cold_wave_uring_in_flight_;
                ++queued_now;
            }
            if (queued_now > 0) {
                ++stats_.nvme_uring_submits;
                stats_.nvme_uring_reqs += queued_now;
                source_->record_uring_submit(1, queued_now);
            }
            try {
                hetero_uring_->submit_and_wait(1U);
            } catch (...) {
                err = std::current_exception();
                break;
            }
            IoUringCompletion cqe{};
            while (hetero_uring_->pop_cqe(cqe)) {
                const std::size_t slot = static_cast<std::size_t>(cqe.user_data);
                --cold_wave_uring_in_flight_;
                cold_uring_free_slots_.push_back(slot);
                const auto & inf = cold_uring_slots_[slot];
                const auto & grp = wave_coalesced_groups_[inf.group_idx];
                if (err) {
                    continue;
                }
                if (cqe.res < 0) {
                    err = std::make_exception_ptr(
                        Error(Failure::io, "HeteroExperts cold io_uring read failed",
                              0, -cqe.res, grp.offset));
                    continue;
                }
                if (static_cast<std::size_t>(cqe.res) < inf.need_end) {
                    const std::size_t got = static_cast<std::size_t>(cqe.res) > inf.head
                        ? (static_cast<std::size_t>(cqe.res) - inf.head) : 0;
                    err = std::make_exception_ptr(
                        Error(Failure::short_read, "HeteroExperts cold io_uring short read",
                              got, 0, grp.offset));
                    continue;
                }
                record_phase_io(wave_phase_, use_direct, 1, inf.read_len);
                const unsigned char * base_hot = inf.buf_ptr + inf.head;
                try {
                    for (const auto & it : grp.items) {
                        const unsigned char * src_hot = base_hot + it.rel_offset;
                        if (!inf.direct_into_dst && it.direct_dst != nullptr) {
                            std::memcpy(it.direct_dst, src_hot, it.bytes);
                        }
                        source_->validate_and_advise_extent(
                            il, it.expert, 1, roles[it.role_idx],
                            src_hot, it.bytes, false, false);
                    }
                } catch (...) {
                    if (!err) {
                        err = std::current_exception();
                    }
                }
            }
        }
        // Drain any remaining in-flight CQEs if an error occurred mid-wave.
        while (cold_wave_uring_in_flight_ > 0) {
            try {
                hetero_uring_->submit_and_wait(1U);
                IoUringCompletion cqe{};
                while (hetero_uring_->pop_cqe(cqe)) {
                    --cold_wave_uring_in_flight_;
                }
            } catch (...) {
                break;
            }
        }
        cold_wave_uring_active_ = false;
        cold_wave_uring_in_flight_ = 0;
        cold_wave_uring_next_g_ = 0;
    } else
#endif
    {
        {
            std::unique_lock<std::mutex> lock(wave_mutex_);
            wave_done_cv_.wait(lock, [&]() { return wave_remaining_ == 0; });
        }
        err = wave_error_;
        wave_error_ = nullptr;
    }

    cold_wave_in_flight_ = false;
    cold_wave_layer_ = kMissing;
    cold_wave_nvme_count_ = 0;
    cold_wave_stride_ = 0;
    cold_wave_active_roles_ = 0;
    cold_wave_launch_ns_ = 0;
    if (cold_wave_p0_active_) {
        const std::uint64_t t_end = steady_now_ns();
        if (!cold_wave_p0_released_.exchange(true, std::memory_order_acq_rel)) {
            if (p0_active_io_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                notify_p0_idle_all();
            }
        }
        const std::uint64_t wait_dt = (t_end >= t_w0) ? (t_end - t_w0) : 0;
        const std::uint64_t worker_done_ns = cold_wave_io_done_ns_.load(std::memory_order_acquire);
        // True device I/O service time:
        // - For worker-pool async waves, worker_done_ns - start_ns excludes main-thread reap delay.
        // - For io_uring async waves, use wait_dt when blocking (or wall span when small) so
        //   overlapped Phase-1 CPU GEMV never inflates critical-path exec_ms or p0_io_ms.
        std::uint64_t service_dt = wait_dt;
        if (worker_done_ns > 0 && cold_wave_p0_start_ns_ > 0 && worker_done_ns >= cold_wave_p0_start_ns_) {
            service_dt = worker_done_ns - cold_wave_p0_start_ns_;
        } else if (cold_wave_p0_start_ns_ > 0 && t_end >= cold_wave_p0_start_ns_) {
            const std::uint64_t span_dt = t_end - cold_wave_p0_start_ns_;
            // If wait_dt is nearly the whole span (no Phase-1 overlap), span_dt == true I/O time;
            // if Phase-1 overlapped heavily, use wait_dt (critical-path stall) when > 50us, else span_dt.
            service_dt = (wait_dt >= 50000ULL) ? std::min(span_dt, wait_dt) : span_dt;
        }
        if (rethrow) {
            record_p0_io_sample(service_dt, nvme_count);
        }
        if (ss_prefetch_controller_ && rethrow) {
            token_p0_wait_ns_ += wait_dt;
            token_p0_io_service_ns_ += service_dt;
            token_p0_nvme_experts_ += nvme_count;
        }
        cold_wave_p0_active_ = false;
        cold_wave_p0_start_ns_ = 0;
        cold_wave_io_done_ns_.store(0, std::memory_order_release);
    }

    if (stage_trace_enabled_) {
        const std::uint64_t t_w1 = steady_now_ns();
        const std::uint64_t wait_dt = (t_w1 >= t_w0) ? (t_w1 - t_w0) : 0;
        const std::uint64_t async_dt = (launch_ns > 0 && t_w1 >= launch_ns) ? (t_w1 - launch_ns) : wait_dt;
        stats_.stage_decode.cold_prep_ns += wait_dt;
        stats_.stage_decode.cold_prep_async_ns += async_dt;
        record_trace_event("cold_prep_wait", t_w0, t_w1, il, nvme_count, true);
    }

    if (err) {
        if (rethrow) {
            std::rethrow_exception(err);
        }
        return;
    }
    if (rethrow) {
        source_->verify_identity();
    }
    stats_.nvme_reads += nvme_count;
    stats_.nvme_blocks_read += nvme_count * active_roles;
    stats_.nvme_bytes += nvme_count * stride;
    if (il < layer_decode_stats_.size()) {
        layer_decode_stats_[il].nvme_reads += nvme_count;
    }
}

void HeteroExperts::build_coalesced_groups(std::size_t layer,
                                           const std::vector<WaveTask> & nvme_tasks,
                                           std::vector<CoalescedReadGroup> & out_groups) const {
    out_groups.clear();
    if (nvme_tasks.empty()) {
        return;
    }
    struct RawSpan {
        std::uint32_t shard;
        std::uint64_t offset;
        std::size_t bytes;
        WaveTask task;
    };
    std::vector<RawSpan> raw;
    raw.reserve(nvme_tasks.size());
    for (const auto & t : nvme_tasks) {
        const auto blk = source_->block(layer, t.expert, roles[t.role_idx]);
        raw.push_back(RawSpan{blk.shard, blk.offset, blk.bytes, t});
    }
    std::sort(raw.begin(), raw.end(), [](const RawSpan & a, const RawSpan & b) {
        if (a.shard != b.shard) return a.shard < b.shard;
        return a.offset < b.offset;
    });

    constexpr std::uint64_t kMaxGapBytes = 65536ULL;      // 64 KiB bounded gap
    constexpr std::size_t kMaxSpanBytes = 4ULL << 20;     // 4 MiB max coalesced span

    for (const auto & r : raw) {
        if (!out_groups.empty()) {
            auto & g = out_groups.back();
            const std::uint64_t g_end = g.offset + g.span_bytes;
            if (g.shard == r.shard && r.offset >= g_end) {
                const std::uint64_t gap = r.offset - g_end;
                const std::uint64_t new_span = (r.offset + r.bytes) - g.offset;
                if (gap <= kMaxGapBytes && new_span <= kMaxSpanBytes) {
                    g.items.push_back(CoalescedSubItem{
                        r.task.staging_slot, r.task.item_idx, r.task.expert, r.task.role_idx,
                        r.offset - g.offset, r.bytes, r.task.direct_dst});
                    g.span_bytes = static_cast<std::size_t>(new_span);
                    continue;
                }
            }
        }
        CoalescedReadGroup grp;
        grp.shard = r.shard;
        grp.offset = r.offset;
        grp.span_bytes = r.bytes;
        grp.items.push_back(CoalescedSubItem{
            r.task.staging_slot, r.task.item_idx, r.task.expert, r.task.role_idx,
            0, r.bytes, r.task.direct_dst});
        out_groups.push_back(std::move(grp));
    }
}

void HeteroExperts::execute_coalesced_group(std::size_t worker_idx, const CoalescedReadGroup & grp) {
    const auto & cls = devices_[wave_device_id_].classes[wave_class_id_];
    if (grp.items.size() == 1) {
        const auto & it = grp.items[0];
        if (it.direct_dst != nullptr) {
            read_role_from_source(wave_layer_, it.expert, it.role_idx,
                                  nullptr, it.direct_dst, it.bytes, worker_idx,
                                  wave_use_direct_, wave_phase_);
            return;
        }
        unsigned char * st_ptr = staging_base_ + it.staging_slot * staging_slot_stride_;
        const std::array<unsigned char *, 3> role_ptrs =
            (wave_use_metal_direct_ && !wave_is_prefetch_ &&
             it.item_idx < wave_metal_dst_ptrs_.size() &&
             wave_metal_dst_ptrs_[it.item_idx][it.role_idx] != nullptr)
                ? wave_metal_dst_ptrs_[it.item_idx]
                : std::array<unsigned char *, 3>{
                      st_ptr,
                      st_ptr + cls.role_bytes[0],
                      st_ptr + cls.role_bytes[0] + cls.role_bytes[1],
                  };
        const auto & lease = wave_retain_leases_[it.item_idx];
        unsigned char * hs_dst = lease.valid() ? lease.dest_ptrs()[it.role_idx] : nullptr;
        read_role_from_source(wave_layer_, it.expert, it.role_idx,
                              role_ptrs[it.role_idx], hs_dst, it.bytes, worker_idx,
                              wave_use_direct_, wave_phase_);
        if (wave_roles_left_[it.item_idx].fetch_sub(1, std::memory_order_acq_rel) == 1) {
            wave_from_hs_[it.item_idx].store(0, std::memory_order_relaxed);
            wave_ready_[it.item_idx].store(1, std::memory_order_release);
        }
        return;
    }

    const auto & wb = worker_bounces_[worker_idx < worker_bounces_.size() ? worker_idx : 0];
    const auto page = static_cast<std::size_t>(source_->page_size());
    const auto page_mask = static_cast<std::uint64_t>(page - 1);
    const bool use_direct = wave_use_direct_ && source_->has_direct_io();
    const std::uint64_t read_off = use_direct ? (grp.offset & ~page_mask) : grp.offset;
    const std::size_t head = static_cast<std::size_t>(grp.offset - read_off);
    const std::size_t need_end = capacity_add(head, grp.span_bytes);
    const std::size_t read_len = use_direct ? align_up_sz(need_end, page) : grp.span_bytes;

    if (read_len > wb.usable) {
        // Fallback: execute items individually if span exceeds bounce capacity.
        for (const auto & it : grp.items) {
            CoalescedReadGroup single;
            single.shard = grp.shard;
            single.offset = grp.offset + it.rel_offset;
            single.span_bytes = it.bytes;
            single.items.push_back(it);
            single.items[0].rel_offset = 0;
            execute_coalesced_group(worker_idx, single);
        }
        return;
    }

    source_->record_read_request(1);
    const int fd = use_direct ? source_->shard_direct_fd(grp.shard) : source_->shard_fd(grp.shard);
    std::size_t done = 0;
    int sys_err = 0;
    while (done < read_len) {
        const ssize_t n = ::pread(fd, wb.aligned + done, read_len - done,
                                  static_cast<off_t>(read_off + done));
        if (n > 0) {
            done += static_cast<std::size_t>(n);
            if (done >= need_end && done < read_len) {
                break;
            }
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            sys_err = errno;
            break;
        }
    }
    if (sys_err != 0 || done < need_end) {
        throw Error(sys_err ? Failure::io : Failure::short_read,
                    "HeteroExperts coalesced read failed", done > head ? done - head : 0,
                    sys_err, grp.offset);
    }
    record_phase_io(wave_phase_, use_direct, 1, read_len);

    const unsigned char * base_hot = wb.aligned + head;
    for (const auto & it : grp.items) {
        const unsigned char * src_hot = base_hot + it.rel_offset;
        if (it.direct_dst != nullptr) {
            std::memcpy(it.direct_dst, src_hot, it.bytes);
            source_->validate_and_advise_extent(wave_layer_, it.expert, 1, roles[it.role_idx],
                                                src_hot, it.bytes, false, false);
            continue;
        }
        unsigned char * st_ptr = staging_base_ + it.staging_slot * staging_slot_stride_;
        const std::array<unsigned char *, 3> role_ptrs =
            (wave_use_metal_direct_ && !wave_is_prefetch_ &&
             it.item_idx < wave_metal_dst_ptrs_.size() &&
             wave_metal_dst_ptrs_[it.item_idx][it.role_idx] != nullptr)
                ? wave_metal_dst_ptrs_[it.item_idx]
                : std::array<unsigned char *, 3>{
                      st_ptr,
                      st_ptr + cls.role_bytes[0],
                      st_ptr + cls.role_bytes[0] + cls.role_bytes[1],
                  };
        std::memcpy(role_ptrs[it.role_idx], src_hot, it.bytes);
        const auto & lease = wave_retain_leases_[it.item_idx];
        if (lease.valid() && lease.dest_ptrs()[it.role_idx] != nullptr) {
            std::memcpy(lease.dest_ptrs()[it.role_idx], src_hot, it.bytes);
        }
        source_->validate_and_advise_extent(wave_layer_, it.expert, 1, roles[it.role_idx],
                                            src_hot, it.bytes, false, false);
        if (wave_roles_left_[it.item_idx].fetch_sub(1, std::memory_order_acq_rel) == 1) {
            wave_from_hs_[it.item_idx].store(0, std::memory_order_relaxed);
            wave_ready_[it.item_idx].store(1, std::memory_order_release);
        }
    }
}

void HeteroExperts::execute_wave_task(std::size_t worker_idx, const WaveTask & task) {
    if (task.coalesced_group_idx != kMissing) {
        execute_coalesced_group(worker_idx, wave_coalesced_groups_[task.coalesced_group_idx]);
        return;
    }
    const auto & cls = devices_[wave_device_id_].classes[wave_class_id_];
    if (task.direct_dst != nullptr) {
        // Direct NVMe -> Host HS read for Cold-CPU (zero staging copy, zero PCIe H2D!).
        read_role_from_source(wave_layer_, task.expert, task.role_idx,
                              nullptr, task.direct_dst,
                              cls.role_bytes[task.role_idx], worker_idx,
                              wave_use_direct_, wave_phase_);
        return;
    }

    unsigned char * st_ptr = staging_base_ + task.staging_slot * staging_slot_stride_;
    std::array<unsigned char *, 3> role_ptrs =
        (wave_use_metal_direct_ && !wave_is_prefetch_ &&
         task.item_idx < wave_metal_dst_ptrs_.size() &&
         (task.role_idx < 3 ? wave_metal_dst_ptrs_[task.item_idx][task.role_idx] != nullptr
                            : wave_metal_dst_ptrs_[task.item_idx][0] != nullptr))
            ? wave_metal_dst_ptrs_[task.item_idx]
            : std::array<unsigned char *, 3>{
                  st_ptr,
                  st_ptr + cls.role_bytes[0],
                  st_ptr + cls.role_bytes[0] + cls.role_bytes[1],
              };

    if (task.is_hs_hit) {
        if (task.role_idx < 3) {
            // Fine-grained per-role parallel Host HS -> pinned staging copy for large experts.
            const std::size_t r = task.role_idx;
            bool copied = host_hs_pool_ && host_hs_pool_->supports_layer(wave_layer_) &&
                          host_hs_pool_->copy(wave_layer_, task.expert, roles[r],
                                              role_ptrs[r], cls.role_bytes[r]);
            if (!copied) {
                read_role_from_source(wave_layer_, task.expert, r, role_ptrs[r], nullptr,
                                      cls.role_bytes[r], worker_idx,
                                      wave_use_direct_, wave_phase_);
                wave_from_hs_[task.item_idx].store(0, std::memory_order_relaxed);
            }
            if (wave_roles_left_[task.item_idx].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                wave_ready_[task.item_idx].store(1, std::memory_order_release);
            }
            return;
        }
        bool copied = true;
        if (host_hs_pool_ && host_hs_pool_->supports_layer(wave_layer_)) {
            for (std::size_t r = 0; r < 3; ++r) {
                if (cls.role_bytes[r] == 0) continue;
                if (!host_hs_pool_->copy(wave_layer_, task.expert, roles[r],
                                         role_ptrs[r], cls.role_bytes[r])) {
                    copied = false;
                    break;
                }
            }
        } else {
            copied = false;
        }
        if (copied) {
            wave_from_hs_[task.item_idx].store(1, std::memory_order_relaxed);
            wave_ready_[task.item_idx].store(1, std::memory_order_release);
            return;
        }
        for (std::size_t r = 0; r < 3; ++r) {
            if (cls.role_bytes[r] == 0) continue;
            read_role_from_source(wave_layer_, task.expert, r, role_ptrs[r], nullptr,
                                  cls.role_bytes[r], worker_idx,
                                  wave_use_direct_, wave_phase_);
        }
        wave_from_hs_[task.item_idx].store(0, std::memory_order_relaxed);
        wave_ready_[task.item_idx].store(1, std::memory_order_release);
        return;
    }

    const auto & lease = wave_retain_leases_[task.item_idx];
    unsigned char * hs_dst = lease.valid() ? lease.dest_ptrs()[task.role_idx] : nullptr;
    read_role_from_source(wave_layer_, task.expert, task.role_idx,
                          role_ptrs[task.role_idx], hs_dst,
                          cls.role_bytes[task.role_idx], worker_idx,
                          wave_use_direct_, wave_phase_);
    if (wave_roles_left_[task.item_idx].fetch_sub(1, std::memory_order_acq_rel) == 1) {
        wave_from_hs_[task.item_idx].store(0, std::memory_order_relaxed);
        wave_ready_[task.item_idx].store(1, std::memory_order_release);
    }
}

void HeteroExperts::worker_loop(std::size_t worker_idx) noexcept {
    std::uint64_t seen_gen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(wave_mutex_);
            wave_cv_.wait(lock, [&]() { return workers_stop_ || wave_gen_ != seen_gen; });
            if (workers_stop_) {
                return;
            }
            seen_gen = wave_gen_;
        }

        const std::size_t n_tasks = wave_tasks_.size();
        const bool is_pf = wave_is_prefetch_;
        for (;;) {
            if (is_pf && pf_cancel_.load(std::memory_order_relaxed) != 0) {
                break;
            }
            const std::size_t tid = wave_next_task_.fetch_add(1, std::memory_order_relaxed);
            if (tid >= n_tasks) {
                break;
            }
            const auto & task = wave_tasks_[tid];
            try {
                execute_wave_task(worker_idx, task);
            } catch (...) {
                {
                    std::lock_guard<std::mutex> elock(wave_err_mutex_);
                    if (!wave_error_) {
                        wave_error_ = std::current_exception();
                    }
                }
                if (task.direct_dst == nullptr && task.item_idx < staging_slots_) {
                    wave_ready_[task.item_idx].store(2, std::memory_order_release);
                }
            }
        }

        {
            std::lock_guard<std::mutex> lock(wave_mutex_);
            if (--wave_remaining_ == 0) {
                if (!is_pf && !cold_wave_p0_released_.exchange(true, std::memory_order_acq_rel)) {
                    cold_wave_io_done_ns_.store(steady_now_ns(), std::memory_order_release);
                    if (p0_active_io_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        notify_p0_idle_all();
                    }
                }
                wave_done_cv_.notify_one();
            }
        }
    }
}

void HeteroExperts::finish_prefetch_wave(bool collect_ready) noexcept {
    // Account any unconsumed prefetched experts from the previous ready layer as wasted bytes.
    if (!pf_ready_entries_.empty()) {
        const std::size_t unconsumed = pf_ready_entries_.size() > pf_ready_consumed_count_
            ? (pf_ready_entries_.size() - pf_ready_consumed_count_)
            : 0;
        stats_.pf_wasted_bytes += unconsumed * pf_ready_stride_;
    }
    pf_ready_entries_.clear();
    pf_ready_layer_ = kMissing;
    pf_ready_stride_ = 0;
    pf_ready_consumed_count_ = 0;
    if (!pf_in_flight_) {
        return;
    }
    pf_cancel_.store(1, std::memory_order_relaxed);
    {
        std::unique_lock<std::mutex> lock(wave_mutex_);
        wave_done_cv_.wait(lock, [&]() { return wave_remaining_ == 0; });
    }
    const std::size_t count = pf_cand_experts_.size();
    const std::size_t bank_base = demand_slots_ + pf_active_bank_ * pf_bank_slots_;
    bool ok = !wave_error_;

    // Bug 2 fix: verify source identity BEFORE committing any NVMe-backed prefetch leases into Host HS.
    if (ok) {
        bool any_nvme = false;
        for (std::size_t k = 0; k < count; ++k) {
            if (wave_ready_[k].load(std::memory_order_acquire) == 1 &&
                wave_from_hs_[k].load(std::memory_order_relaxed) == 0) {
                any_nvme = true;
                break;
            }
        }
        if (any_nvme) {
            try {
                source_->verify_identity();
            } catch (...) {
                ok = false;
            }
        }
    }

    const std::size_t pf_stride = (pf_target_layer_ < source_->layers() && layer_owner_[pf_target_layer_] < devices_.size())
        ? devices_[layer_owner_[pf_target_layer_]].classes[
              devices_[layer_owner_[pf_target_layer_]].pool_plan.layers[pf_target_layer_].class_id].stride
        : 0;

    for (std::size_t k = 0; k < count; ++k) {
        const std::uint8_t st = wave_ready_[k].load(std::memory_order_acquire);
        if (ok && st == 1) {
            if (wave_retain_leases_[k].valid()) {
                wave_retain_leases_[k].commit();
            }
            ++stats_.pf_completed;
            ++pf_window_completed_;
            if (collect_ready) {
                pf_ready_entries_.push_back(PrefetchReadyEntry{
                    pf_cand_experts_[k], bank_base + k,
                    wave_from_hs_[k].load(std::memory_order_relaxed) != 0});
            } else {
                stats_.pf_wasted_bytes += pf_stride;
            }
        } else {
            wave_retain_leases_[k].rollback();
        }
    }
    if (collect_ready && !pf_ready_entries_.empty()) {
        pf_ready_layer_ = pf_target_layer_;
        pf_ready_stride_ = pf_stride;
    }
    wave_error_ = nullptr;
    pf_in_flight_ = false;
    pf_target_layer_ = kMissing;
}

void HeteroExperts::launch_prefetch_for_layer(std::size_t next_il) {
    if (pf_bank_slots_ == 0 || worker_count_ == 0 || next_il >= source_->layers() ||
        !source_->is_moe_layer(next_il) || phys_is_resident_[next_il] ||
        layer_owner_[next_il] >= devices_.size()) {
        return;
    }
    // Consumption-rate gate pauses low-value speculative prefetch automatically.
    if (pf_gate_cooldown_ > 0) {
        --pf_gate_cooldown_;
        ++stats_.pf_gate_paused;
        return;
    }
    if (pf_window_completed_ >= 16) {
        const double rate = static_cast<double>(pf_window_consumed_) /
                            static_cast<double>(pf_window_completed_);
        pf_window_completed_ = 0;
        pf_window_consumed_ = 0;
        if (rate < 0.25) {
            pf_gate_cooldown_ = 32;
            ++stats_.pf_gate_paused;
            return;
        }
    }
    const std::size_t next_dev = layer_owner_[next_il];
    const std::size_t next_cid = devices_[next_dev].pool_plan.layers[next_il].class_id;
    const auto & lslots = layer_slots_[next_il];
    const auto & freqs = expert_freq_[next_il];
    const std::size_t n_experts = source_->layer_experts(next_il);

    pf_cand_experts_.clear();
    std::vector<std::size_t> temp;
    temp.reserve(last_routed_[next_il].size());
    for (const std::int32_t e32 : last_routed_[next_il]) {
        const auto e = static_cast<std::size_t>(e32);
        if (e < n_experts && lslots[e] == kMissing) {
            temp.push_back(e);
        }
    }
    std::sort(temp.begin(), temp.end(), [&](std::size_t a, std::size_t b) {
        return freqs[a] > freqs[b];
    });
    for (const std::size_t e : temp) {
        if (pf_cand_experts_.size() >= pf_bank_slots_) {
            break;
        }
        if (std::find(pf_cand_experts_.begin(), pf_cand_experts_.end(), e) == pf_cand_experts_.end()) {
            pf_cand_experts_.push_back(e);
        }
    }

    if (pf_cand_experts_.size() < pf_bank_slots_ && host_hs_pool_ && host_hs_pool_->supports_layer(next_il)) {
        while (pf_cand_experts_.size() < pf_bank_slots_) {
            std::size_t best_e = kMissing;
            std::uint16_t best_f = 7;
            for (std::size_t e = 0; e < n_experts; ++e) {
                if (lslots[e] != kMissing || freqs[e] <= best_f) {
                    continue;
                }
                if (std::find(pf_cand_experts_.begin(), pf_cand_experts_.end(), e) != pf_cand_experts_.end()) {
                    continue;
                }
                if (host_hs_pool_->contains(next_il, e)) {
                    best_f = freqs[e];
                    best_e = e;
                }
            }
            if (best_e == kMissing) {
                break;
            }
            pf_cand_experts_.push_back(best_e);
        }
    }

    if (pf_cand_experts_.empty()) {
        return;
    }

    // Bug 2 fix: pick a prefetch staging bank that has NO in-flight async H2D upload
    // (never blindly index by next_il & 1, which aliases across dense-skipped or looped layers).
    std::size_t bank = kMissing;
    for (std::size_t b = 0; b < pf_banks_.size(); ++b) {
        if (!pf_banks_[b].upload_pending) {
            bank = b;
            break;
        }
    }
    if (bank == kMissing) {
        // Both banks still have an in-flight async upload; skip speculative prefetch safely.
        return;
    }
    const std::size_t bank_base = demand_slots_ + bank * pf_bank_slots_;

    wave_tasks_.clear();
    std::vector<WaveTask> hs_tasks;
    hs_tasks.reserve(pf_cand_experts_.size());

    for (std::size_t k = 0; k < pf_cand_experts_.size(); ++k) {
        const std::size_t e = pf_cand_experts_[k];
        wave_ready_[k].store(0, std::memory_order_relaxed);
        wave_from_hs_[k].store(0, std::memory_order_relaxed);
        wave_retain_leases_[k].rollback();

        const bool in_hs = host_hs_pool_ && host_hs_pool_->supports_layer(next_il) &&
                           host_hs_pool_->contains(next_il, e);
        if (in_hs) {
            wave_roles_left_[k].store(1, std::memory_order_relaxed);
            hs_tasks.push_back(WaveTask{bank_base + k, k, e, 1, 3, nullptr});
        } else {
            if (host_hs_pool_ && host_hs_pool_->supports_layer(next_il)) {
                wave_retain_leases_[k] = host_hs_pool_->acquire_retain_slot(next_il, e);
            }
            const auto next_active = static_cast<std::uint8_t>(source_->active_role_count(next_il));
            wave_roles_left_[k].store(next_active, std::memory_order_relaxed);
            for (std::size_t r = 0; r < 3; ++r) {
                if (!source_->has_role(next_il, roles[r])) continue;
                wave_tasks_.push_back(WaveTask{bank_base + k, k, e, 0, static_cast<std::uint8_t>(r), nullptr});
            }
        }
    }
    if (!hs_tasks.empty()) {
        wave_tasks_.insert(wave_tasks_.begin(), hs_tasks.begin(), hs_tasks.end());
    }

    wave_is_prefetch_ = true;
    wave_phase_ = HeteroBatchPhase::decode;
    wave_use_direct_ = use_direct_io_for_phase(HeteroBatchPhase::decode);
    wave_layer_ = next_il;
    wave_device_id_ = next_dev;
    wave_class_id_ = next_cid;
    wave_item_count_ = pf_cand_experts_.size();
    wave_error_ = nullptr;
    pf_cancel_.store(0, std::memory_order_relaxed);
    wave_next_task_.store(0, std::memory_order_relaxed);
    pf_in_flight_ = true;
    pf_target_layer_ = next_il;
    pf_active_bank_ = bank;
    stats_.pf_launched += pf_cand_experts_.size();

    {
        std::lock_guard<std::mutex> lock(wave_mutex_);
        wave_remaining_ = worker_count_;
        ++wave_gen_;
    }
    wave_cv_.notify_all();
}

bool HeteroExperts::on_copy_slot_map(ggml_backend_t backend, const ggml_tensor * src,
                                     ggml_tensor * dst, ggml_cgraph * graph) {
    const auto it = slot_map_to_layer_.find(src);
    if (it == slot_map_to_layer_.end()) {
        return false;
    }
    const auto t_entry = Clock::now();
    if (hs_warmer_active_) {
        last_p0_activity_ns_.store(steady_now_ns(), std::memory_order_release);
    }
    const std::uint64_t t_entry_ns = stage_trace_enabled_ ? steady_now_ns() : 0;
    const bool roctx_is_dec = (batch_phase_ == HeteroBatchPhase::decode);
    RoctxScope roctx_cb(roctx_range_push_fn_, roctx_range_pop_fn_,
                        roctx_enabled_ ? (roctx_is_dec ? "ppr:copy_slot_map_decode" : "ppr:copy_slot_map_prefill") : nullptr);
    const std::size_t virt_il = it->second;
    const std::size_t il = resolve_phys_layer(virt_il);
    if (!finalized_ || il >= phys_is_resident_.size() || phys_is_resident_[il]) {
        return false;
    }
    const std::size_t dev_idx = layer_owner_[il];
    auto & dev = devices_[dev_idx];
    if (il >= dev.pool_plan.layers.size()) {
        return false;
    }
    const std::size_t cid = dev.pool_plan.layers[il].class_id;
    if (cid >= dev.classes.size()) {
        return false;
    }
    auto & cls = dev.classes[cid];
    const std::size_t active_roles = source_->active_role_count(il);

    try {
        if (failed()) {
            throw Error(last_failure_, last_error_.empty() ? "HeteroExperts already in failed state" : last_error_);
        }
        // Runtime ownership integrity guard: fail closed if an external scheduler/config
        // ever attempts to run layer `il` on a backend other than its registered owner GPU.
        if (backend != dev.gpu_backend) {
            throw Error(Failure::compute,
                        "HeteroExperts: runtime backend mismatch at layer " + std::to_string(il) +
                        " (expected owner GPU " + std::to_string(dev.device_index) +
                        " '" + dev.device_info.backend_name + "')");
        }

        // Release any stale cold lease (defensive if prior graph aborted before custom op ran).
        wait_cold_nvme_wave(/*rethrow=*/false);
        cold_lease_.reset();
        cold_pending_layer_ = kMissing;
        cold_pending_count_ = 0;

        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
                break;
            }
        }
        if (!lookup || !lookup->src[1]) {
            finish_prefetch_wave(false);
            throw Error(Failure::compute, "HeteroExperts: cannot find GET_ROWS lookup node for slot_map");
        }
        const ggml_tensor * sel = lookup->src[1];
        const std::size_t n_ids = static_cast<std::size_t>(ggml_nelements(sel));
        const std::size_t n_used = (sel->op == GGML_OP_RESHAPE && sel->src[0])
            ? static_cast<std::size_t>(sel->src[0]->ne[0])
            : source_->layer_top_k(il);
        const std::size_t n_tokens = n_used > 0 ? (n_ids / n_used) : 1;

        const std::size_t n_experts = source_->layer_experts(il);
        const bool is_decode_candidate =
            (batch_phase_ == HeteroBatchPhase::decode && n_tokens >= 1 && n_tokens <= max_decode_batch_tokens());
        const RouterSignalDesc * sig_desc =
            (is_decode_candidate && router_signal_tap_.has_observers())
                ? router_signal_tap_.lookup(virt_il)
                : nullptr;
        const ggml_tensor * sig_tensor = nullptr;
        std::size_t sig_tokens = 0;
        if (sig_desc && sig_desc->tensor && sig_desc->n_experts == n_experts &&
            n_tokens >= 1 && n_tokens <= max_decode_batch_tokens()) {
            const auto * cand = static_cast<const ggml_tensor *>(sig_desc->tensor);
            if (cand->type == GGML_TYPE_F32 &&
                cand->ne[0] == static_cast<std::int64_t>(n_experts) &&
                cand->ne[1] == static_cast<std::int64_t>(n_tokens) &&
                cand->nb[1] == n_experts * sizeof(float) &&
                cand->buffer != nullptr) {
                sig_tensor = cand;
                sig_tokens = n_tokens;
                router_signal_buf_.resize(sig_tokens * n_experts);
            }
        }

        ids_buf_.resize(n_ids);
        {
            RoctxScope roctx_sync(roctx_range_push_fn_, roctx_range_pop_fn_,
                                  roctx_enabled_ ? (roctx_is_dec ? "ppr:sync_wait_decode" : "ppr:sync_wait_prefill") : nullptr);
            const bool use_pinned_ids = (pinned_ids_ptr_ != nullptr && n_ids <= pinned_ids_cap_);
            std::int32_t * ids_dst = use_pinned_ids ? pinned_ids_ptr_ : ids_buf_.data();
            ggml_backend_tensor_get_async(backend, sel, ids_dst, 0, ggml_nbytes(sel));
            if (sig_tensor) {
                ggml_backend_tensor_get_async(backend, sig_tensor, router_signal_buf_.data(), 0,
                                              sig_tokens * n_experts * sizeof(float));
            }
            ggml_backend_synchronize(backend);
            if (use_pinned_ids) {
                std::memcpy(ids_buf_.data(), pinned_ids_ptr_, n_ids * sizeof(std::int32_t));
            }
        }

        // Backend synchronization guarantees all prior async H2D uploads submitted on `backend`
        // (including prefetch bank uploads and pinned Host HS direct DMAs from previous layers)
        // have completed.
        dev.pinned_hs_leases.clear();
        for (auto & pb : pf_banks_) {
            if (pb.upload_pending && pb.upload_backend == backend) {
                pb.upload_pending = false;
            }
        }

        const auto t_copy_start = Clock::now();
        const std::uint64_t t_after_sync_ns = stage_trace_enabled_ ? steady_now_ns() : 0;
        const std::uint64_t sync_dt_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t_copy_start - t_entry).count());
        stats_.sync_wait_ns += sync_dt_ns;
        dev.dev_stats.sync_wait_ns += sync_dt_ns;

        // Decouple business decode phase (including multi-seq -np > 1 decode batches) from
        // single-token operator constraints (Cold-CPU, single-token router signal tap, lookahead).
        const bool is_decode_step = (batch_phase_ == HeteroBatchPhase::decode);
        const bool is_single_tok_decode = (is_decode_step && n_tokens == 1);
        auto & st_bkt = is_decode_step ? stats_.stage_decode : stats_.stage_prefill;
        if (stage_trace_enabled_) {
            ++st_bkt.callbacks;
            if (!cb_seen_in_step_) {
                if (phase_start_ns_ > 0 && t_entry_ns >= phase_start_ns_) {
                    st_bkt.first_layer_gap_ns += (t_entry_ns - phase_start_ns_);
                }
                cb_seen_in_step_ = true;
            } else if (last_cb_exit_ns_ > 0 && t_entry_ns >= last_cb_exit_ns_) {
                st_bkt.inter_callback_ns += (t_entry_ns - last_cb_exit_ns_);
            }
            st_bkt.sync_wait_ns += sync_dt_ns;
            record_trace_event("sync_wait", t_entry_ns, t_after_sync_ns, il, 0, is_decode_step);
        }
        const std::uint64_t hs_hits_before = stats_.host_hs_hits;
        const std::uint64_t nvme_reads_before = stats_.nvme_reads;
        std::size_t layer_vram_hits = 0;

        finish_prefetch_wave(is_single_tok_decode);

        if (is_decode_step && virt_il == first_moe_virt_layer_) {
            ++decode_steps_;
            if ((decode_steps_ & 255ULL) == 0) {
                decay_frequencies();
            }
        }

        if (++current_gen_ == 0) {
            std::fill(seen_gen_.begin(), seen_gen_.end(), 0);
            current_gen_ = 1;
        }
        unique_experts_.clear();
        miss_plans_.clear();

        const std::size_t last_tok_begin = n_ids >= n_used ? (n_ids - n_used) : 0;
        for (std::size_t i = 0; i < n_ids; ++i) {
            const std::int32_t e = ids_buf_[i];
            if (e < 0 || static_cast<std::size_t>(e) >= n_experts) {
                throw Error(Failure::out_of_range,
                            "HeteroExperts: selected expert id out of range: " + std::to_string(e));
            }
            const auto eu = static_cast<std::size_t>(e);
            const bool in_last_tok = (i >= last_tok_begin);
            if (seen_gen_[eu] != current_gen_) {
                seen_gen_[eu] = current_gen_;
                batch_hits_scratch_[eu] = 1;
                batch_last_tok_scratch_[eu] = in_last_tok ? 1 : 0;
                unique_experts_.push_back(e);
            } else {
                ++batch_hits_scratch_[eu];
                if (in_last_tok) {
                    batch_last_tok_scratch_[eu] = 1;
                }
            }
        }

        // During multi-token prefill, order unique experts by ascending (batch_hits, is_last_token)
        // so coldest 1-hit tail experts run in earlier waves while hottest & last-token experts
        // execute last and stay resident in VRAM and Host HS (eliminates global-LRU belt thrash).
        if (!is_decode_step && n_tokens > 1 && unique_experts_.size() > 1) {
            std::stable_sort(unique_experts_.begin(), unique_experts_.end(),
                             [&](std::int32_t a, std::int32_t b) {
                                 const auto ua = static_cast<std::size_t>(a);
                                 const auto ub = static_cast<std::size_t>(b);
                                 if (batch_hits_scratch_[ua] != batch_hits_scratch_[ub]) {
                                     return batch_hits_scratch_[ua] < batch_hits_scratch_[ub];
                                 }
                                 return batch_last_tok_scratch_[ua] < batch_last_tok_scratch_[ub];
                             });
        }

        if (is_single_tok_decode) {
            last_routed_[il].assign(ids_buf_.begin(), ids_buf_.end());
        }
        if (is_decode_step && sig_tensor && sig_tokens == n_tokens && router_signal_tap_.has_observers()) {
            const bool has_hs = host_hs_pool_ && host_hs_pool_->supports_layer(il);
            const auto & lslots_ro = layer_slots_[il];
            const std::size_t mask_bytes = (n_experts + 7U) / 8U;
            const bool record_mask = (router_signal_recorder_ != nullptr && n_tokens == 1);
            if (n_tokens == 1) {
                router_signal_tier_buf_.resize(n_used);
                for (std::size_t r = 0; r < n_used; ++r) {
                    const auto eu = static_cast<std::size_t>(ids_buf_[r]);
                    if (lslots_ro[eu] != kMissing) {
                        router_signal_tier_buf_[r] = kTierVramHit;
                    } else if (has_hs && host_hs_pool_->contains(il, eu)) {
                        router_signal_tier_buf_[r] = kTierHsHit;
                    } else {
                        router_signal_tier_buf_[r] = kTierNvmeMiss;
                    }
                }
                if (record_mask) {
                    router_signal_rmask_buf_.assign(mask_bytes, 0U);
                    for (std::size_t eu = 0; eu < n_experts; ++eu) {
                        if (lslots_ro[eu] != kMissing || (has_hs && host_hs_pool_->contains(il, eu))) {
                            router_signal_rmask_buf_[eu >> 3] |= static_cast<std::uint8_t>(1U << (eu & 7U));
                        }
                    }
                }
            }
            const bool has_batch_meta = (batch_seq_ids_.size() == n_tokens);
            RouterSignalEvent ev{};
            ev.pos = batch_first_pos_;
            ev.token_id = batch_first_token_;
            ev.virt_layer = virt_il;
            ev.phys_layer = il;
            ev.n_experts = n_experts;
            ev.top_k = n_used;
            ev.kind = sig_desc->kind;
            ev.signal = router_signal_buf_.data();
            ev.selected = ids_buf_.data();
            ev.selected_tier = (n_tokens == 1) ? router_signal_tier_buf_.data() : nullptr;
            ev.resident_mask = record_mask ? router_signal_rmask_buf_.data() : nullptr;
            ev.resident_mask_bytes = record_mask ? mask_bytes : 0;
            ev.n_tokens = n_tokens;
            ev.seq_ids = has_batch_meta ? batch_seq_ids_.data() : nullptr;
            ev.positions = has_batch_meta ? batch_positions_.data() : nullptr;
            ev.token_ids = has_batch_meta ? batch_token_ids_.data() : nullptr;
            router_signal_tap_.notify_signal(ev);
        }

        const bool is_cold_batch_decode =
            (is_decode_step && n_tokens >= 1 && n_tokens <= max_cold_batch_tokens_);
        const bool use_cold_cpu_this_layer =
            dev.cold_cpu_active && is_cold_batch_decode && host_hs_pool_ && host_hs_pool_->supports_layer(il);

        if (!use_cold_cpu_this_layer && unique_experts_.size() > cls.slots) {
            throw Error(Failure::insufficient_budget,
                        "HeteroExperts: layer " + std::to_string(il) + " batch needs " +
                        std::to_string(unique_experts_.size()) + " unique experts, GPU " +
                        std::to_string(dev.device_index) + " VRAM class holds " +
                        std::to_string(cls.slots) + " (reduce -ub or increase VRAM CS budget)");
        }

        // Pass 1: Update decayed frequencies (weighted by actual token hits in batch), touch all
        // VRAM hits, and partition misses between VRAM promotion (GPU) vs in-place Cold-CPU (Host HS).
        auto & lslots = layer_slots_[il];
        auto & lfreq = expert_freq_[il];
        auto & lcool = cs_cooldown_until_step_[il];
        cold_ids_scratch_.clear();
        std::size_t promo_this_layer = 0;
        std::size_t shared_gpu_promos = 0;
        const std::size_t max_shared_gpu_promos = (n_tokens > 1)
            ? std::min<std::size_t>(4, std::max<std::size_t>(1, cls.slots / 8))
            : 0;
        std::size_t hs_max_cold_slots = SIZE_MAX;
        std::size_t total_layer_vram_hits = 0;
        if (use_cold_cpu_this_layer) {
            const auto & hp = host_hs_pool_->plan();
            if (il < hp.layers.size() && hp.layers[il].class_id < hp.classes.size()) {
                const std::size_t hcap = (hp.policy == CsPolicy::fixed)
                    ? hp.layers[il].target
                    : hp.classes[hp.layers[il].class_id].slots;
                hs_max_cold_slots = hcap;
            }
            for (const std::int32_t e_i32 : unique_experts_) {
                if (lslots[static_cast<std::size_t>(e_i32)] != kMissing) {
                    ++total_layer_vram_hits;
                }
            }
        }
        const std::size_t evictable_gpu_slots =
            cls.slots > total_layer_vram_hits ? (cls.slots - total_layer_vram_hits) : 0;
        std::uint16_t cur_coldest_vram = use_cold_cpu_this_layer && cls.occupied_count >= cls.slots
            ? coldest_vram_freq(cls, il, /*respect_grace=*/true)
            : 0;
        const std::size_t hs_layer_target =
            (!is_decode_step && host_hs_pool_ && host_hs_pool_->supports_layer(il))
                ? host_hs_pool_->layer_fair_share(il)
                : 0;

        for (std::size_t u_idx = 0; u_idx < unique_experts_.size(); ++u_idx) {
            const std::int32_t e_i32 = unique_experts_[u_idx];
            const auto e = static_cast<std::size_t>(e_i32);
            const std::uint32_t hits_w = std::min<std::uint32_t>(batch_hits_scratch_[e], 64U);
            const std::uint32_t nf = static_cast<std::uint32_t>(lfreq[e]) + hits_w * 4U;
            lfreq[e] = static_cast<std::uint16_t>(nf > 65535U ? 65535U : nf);

            ++stats_.requests;
            ++dev.dev_stats.requests;
            const std::size_t s = lslots[e];
            if (s != kMissing) {
                cls.entries[s].last_use = ++clock_;
                maybe_promote_to_protected(dev, cls, s, il, e);
                ++stats_.vram_hits;
                stats_.vram_hit_bytes += cls.stride;
                ++dev.dev_stats.vram_hits;
                ++layer_vram_hits;
            } else if (use_cold_cpu_this_layer) {
                const bool has_free_slot = cls.occupied_count + miss_plans_.size() < cls.slots;
                const bool can_evict_gpu = miss_plans_.size() < evictable_gpu_slots;
                const bool high_reuse_shared = (n_tokens > 1 && batch_hits_scratch_[e] >= 3);
                bool admit_p2 = false;
                if (!has_free_slot && can_evict_gpu && high_reuse_shared && shared_gpu_promos < max_shared_gpu_promos) {
                    // High-reuse cold expert shared by >= 3 concurrent tokens in this batch:
                    // eligible for bounded GPU VRAM execution/promotion if not in cooldown & beats coldest.
                    if (lcool[e] > decode_steps_) {
                        ++stats_.vram_promo_blocked_cooldown;
                    } else if (cur_coldest_vram == UINT16_MAX ||
                               static_cast<std::uint32_t>(lfreq[e]) <
                                   static_cast<std::uint32_t>(cur_coldest_vram) + config_.vram_promo_hysteresis) {
                        ++stats_.vram_promo_blocked_hysteresis;
                    } else {
                        admit_p2 = true;
                        ++shared_gpu_promos;
                    }
                } else if (!has_free_slot && can_evict_gpu && promo_this_layer < config_.max_promotions_per_layer && lfreq[e] >= 8) {
                    if (lcool[e] > decode_steps_) {
                        ++stats_.vram_promo_blocked_cooldown;
                    } else if (cur_coldest_vram == UINT16_MAX ||
                               static_cast<std::uint32_t>(lfreq[e]) <
                                   static_cast<std::uint32_t>(cur_coldest_vram) + config_.vram_promo_hysteresis) {
                        ++stats_.vram_promo_blocked_hysteresis;
                    } else {
                        admit_p2 = true;
                        ++promo_this_layer;
                    }
                }
                const bool hs_full = (cold_ids_scratch_.size() >= hs_max_cold_slots);
                const bool spill_hs_full = (!has_free_slot && !admit_p2 && hs_full && can_evict_gpu);
                if (has_free_slot || admit_p2 || spill_hs_full) {
                    if (admit_p2) {
                        ++stats_.vram_promotions;
                        ++dev.dev_stats.vram_promotions;
                        cur_coldest_vram = lfreq[e];
                    }
                    miss_plans_.push_back(MissPlan{e, kMissing, kMissing, admit_p2, true, false});
                } else if (!hs_full) {
                    cold_ids_scratch_.push_back(e_i32);
                } else {
                    throw Error(Failure::insufficient_budget,
                                "HeteroExperts: layer " + std::to_string(il) +
                                " concurrent decode batch exceeds combined evictable GPU VRAM slots (" +
                                std::to_string(evictable_gpu_slots) + ") and Host HS slots (" +
                                std::to_string(hs_max_cold_slots) + ")");
                }
            } else {
                // Mandatory GPU demand (prefill or Cold-CPU OFF): NEVER blocked by cooldown!
                std::size_t pf_slot = kMissing;
                if (pf_ready_layer_ == il) {
                    for (const auto & pfe : pf_ready_entries_) {
                        if (pfe.expert == e) {
                            pf_slot = pfe.staging_slot;
                            if (pfe.from_hs) {
                                ++stats_.host_hs_hits;
                            } else {
                                ++stats_.nvme_reads;
                                stats_.nvme_blocks_read += active_roles;
                                stats_.nvme_bytes += cls.stride;
                            }
                            ++stats_.pf_hits;
                            ++stats_.pf_consumed;
                            ++pf_window_consumed_;
                            ++pf_ready_consumed_count_;
                            break;
                        }
                    }
                }
                bool retain_hs = true;
                bool prefer_warm_hs = false;
                if (!is_decode_step && hs_layer_target > 0) {
                    const std::size_t rank_from_hottest = (unique_experts_.size() - 1) - u_idx;
                    if (unique_experts_.size() > hs_layer_target && rank_from_hottest >= hs_layer_target) {
                        retain_hs = false;
                    } else {
                        prefer_warm_hs = (batch_hits_scratch_[e] >= 2 || batch_last_tok_scratch_[e] != 0);
                    }
                }
                miss_plans_.push_back(MissPlan{e, kMissing, pf_slot, false, retain_hs, prefer_warm_hs});
            }
        }

        std::uint64_t h2d_sub_this_cb_ns = 0;
        std::uint64_t verify_this_cb_ns = 0;
        std::uint64_t demand_wave_this_cb_ns = 0;
        const std::uint64_t t_before_miss_ns = stage_trace_enabled_ ? steady_now_ns() : 0;
        if (stage_trace_enabled_) {
            const std::uint64_t span = (t_before_miss_ns >= t_after_sync_ns) ? (t_before_miss_ns - t_after_sync_ns) : 0;
            st_bkt.plan_ns += span;
        }

        if (!miss_plans_.empty()) {
            // Pass 2a: Select VRAM victims for promoted / GPU-computed misses.
            demand_miss_indices_.clear();
            std::array<bool, 2> pf_bank_uploaded{false, false};
            for (std::size_t mi = 0; mi < miss_plans_.size(); ++mi) {
                auto & mp = miss_plans_[mi];
                bool overrode_grace = false;
                const std::size_t victim = select_vram_victim(dev, cls, il, /*allow_grace_override=*/true, &overrode_grace);
                if (victim == kMissing) {
                    throw Error(Failure::busy, "HeteroExperts: no evictable VRAM slot available");
                }
                if (overrode_grace) {
                    ++stats_.vram_grace_overrides;
                }
                auto & ent = cls.entries[victim];
                if (ent.occupied) {
                    const std::size_t ev_layer = ent.layer;
                    const std::size_t ev_expert = ent.expert;
                    layer_slots_[ev_layer][ev_expert] = kMissing;
                    set_vram_resident_flag(ev_layer, ev_expert, false);
                    phys_slot_maps_[ev_layer][ev_expert] = static_cast<std::int32_t>(cls.guard_slot);
                    if (ent.protected_hot && cls.protected_count > 0) {
                        --cls.protected_count;
                    }
                    if (use_cold_cpu_this_layer && config_.vram_evict_cooldown_steps > 0) {
                        cs_cooldown_until_step_[ev_layer][ev_expert] =
                            decode_steps_ + config_.vram_evict_cooldown_steps;
                    }
                    if (use_cold_cpu_this_layer && config_.hs_cold_warm_tiering && host_hs_pool_ &&
                        host_hs_pool_->hint_promote_to_warm(ev_layer, ev_expert)) {
                        ++stats_.hs_promoted_to_warm;
                    }
                    ++stats_.vram_evictions;
                    ++dev.dev_stats.vram_evictions;
                } else {
                    ++cls.occupied_count;
                }
                ent.layer = il;
                ent.expert = mp.expert;
                ent.last_use = ++clock_;
                ent.grace_until_step = (mp.is_p2_promotion && config_.vram_promo_grace_steps > 0)
                    ? (decode_steps_ + config_.vram_promo_grace_steps)
                    : 0;
                ent.occupied = true;
                ent.protected_hot = false;
                lslots[mp.expert] = victim;
                set_vram_resident_flag(il, mp.expert, true);
                phys_slot_maps_[il][mp.expert] = static_cast<std::int32_t>(victim);
                mp.victim = victim;
                maybe_promote_to_protected(dev, cls, victim, il, mp.expert);
                if (use_cold_cpu_this_layer && config_.hs_cold_warm_tiering && host_hs_pool_ &&
                    host_hs_pool_->hint_demote_to_cold(il, mp.expert)) {
                    ++stats_.hs_demoted_to_cold;
                }

                if (mp.prefetched_staging_slot != kMissing) {
                    unsigned char * st_ptr = staging_base_ + mp.prefetched_staging_slot * staging_slot_stride_;
                    const std::array<unsigned char *, 3> role_ptrs = {
                        st_ptr,
                        st_ptr + cls.role_bytes[0],
                        st_ptr + cls.role_bytes[0] + cls.role_bytes[1],
                    };
                    for (std::size_t r = 0; r < 3; ++r) {
                        if (cls.role_bytes[r] == 0) continue;
                        ggml_backend_tensor_set_async(
                            backend, cls.banks[r], role_ptrs[r],
                            mp.victim * cls.role_bytes[r], cls.role_bytes[r]);
                        for (std::size_t k = 0; k < 2; ++k) {
                            if (!cls.scale_banks[r][k]) continue;
                            const std::size_t sbytes = cls.scale_rows[r][k] * sizeof(float);
                            const float * sptr = source_->expert_scale_ptr(
                                il, mp.expert, roles[r], static_cast<ScaleKind>(k));
                            ggml_backend_tensor_set_async(
                                backend, cls.scale_banks[r][k], sptr, mp.victim * sbytes, sbytes);
                            stats_.h2d_bytes += sbytes;
                            dev.dev_stats.h2d_bytes += sbytes;
                        }
                    }
                    if (pf_bank_slots_ > 0 && mp.prefetched_staging_slot >= demand_slots_) {
                        const std::size_t b = (mp.prefetched_staging_slot - demand_slots_) / pf_bank_slots_;
                        if (b < pf_bank_uploaded.size()) {
                            pf_bank_uploaded[b] = true;
                        }
                    }
                    stats_.h2d_bytes += cls.stride;
                    dev.dev_stats.h2d_bytes += cls.stride;
                } else {
                    demand_miss_indices_.push_back(mi);
                }
            }

            // Bug 2 fix: mark every prefetch staging bank that issued an async H2D upload as busy
            // and record a backend event so it cannot be overwritten before DMA completes.
            for (std::size_t b = 0; b < pf_banks_.size(); ++b) {
                if (!pf_bank_uploaded[b]) {
                    continue;
                }
                auto & pb = pf_banks_[b];
                if (pb.upload_backend != backend) {
                    if (pb.upload_event) {
                        ggml_backend_event_free(pb.upload_event);
                        pb.upload_event = nullptr;
                    }
                    pb.upload_backend = backend;
                    ggml_backend_dev_t bdev = ggml_backend_get_device(backend);
                    if (bdev) {
                        pb.upload_event = ggml_backend_event_new(bdev);
                    }
                }
                if (pb.upload_event) {
                    ggml_backend_event_record(pb.upload_event, backend);
                }
                pb.upload_pending = true;
            }

            if (!demand_miss_indices_.empty()) {
                const std::uint64_t t_dem0 = stage_trace_enabled_ ? steady_now_ns() : 0;
                if (stage_trace_enabled_ && t_dem0 >= t_before_miss_ns) {
                    st_bkt.plan_ns += (t_dem0 - t_before_miss_ns);
                }
                RoctxScope roctx_dem(roctx_range_push_fn_, roctx_range_pop_fn_,
                                     roctx_enabled_ ? (roctx_is_dec ? "ppr:demand_io_decode" : "ppr:demand_io_prefill") : nullptr);
                bool verified_pre = false;
                bool any_nvme_this_layer = false;
                auto ensure_pre_verified = [&]() {
                    if (!verified_pre) {
                        const std::uint64_t tv0 = stage_trace_enabled_ ? steady_now_ns() : 0;
                        source_->verify_identity();
                        if (stage_trace_enabled_) {
                            const std::uint64_t tv1 = steady_now_ns();
                            verify_this_cb_ns += (tv1 >= tv0) ? (tv1 - tv0) : 0;
                        }
                        verified_pre = true;
                    }
                };
                auto submit_h2d_expert = [&](const MissPlan & mp_item, const std::array<unsigned char *, 3> & rptrs) {
                    const std::uint64_t th0 = stage_trace_enabled_ ? steady_now_ns() : 0;
                    RoctxScope roctx_h2d(roctx_range_push_fn_, roctx_range_pop_fn_,
                                         roctx_enabled_ ? (roctx_is_dec ? "ppr:h2d_submit_decode" : "ppr:h2d_submit_prefill") : nullptr);
                    for (std::size_t r = 0; r < 3; ++r) {
                        if (cls.role_bytes[r] == 0) continue;
                        const std::size_t slot_off = mp_item.victim * cls.role_bytes[r];
                        const bool already_in_metal_bank =
                            cls.metal_direct_shared &&
                            cls.metal_role_ptrs[r] != nullptr &&
                            rptrs[r] == (cls.metal_role_ptrs[r] + slot_off);
                        if (!already_in_metal_bank) {
                            if (dev.is_metal_uma) {
                                // Synchronous ggml_backend_tensor_set uses direct memcpy on shared Metal
                                // buffers (avoiding ggml_metal_set_tensor_async's temp MTLBuffer + GPU blit!).
                                ggml_backend_tensor_set(cls.banks[r], rptrs[r], slot_off, cls.role_bytes[r]);
                            } else {
                                ggml_backend_tensor_set_async(
                                    backend, cls.banks[r], rptrs[r], slot_off, cls.role_bytes[r]);
                            }
                        }
                        for (std::size_t k = 0; k < 2; ++k) {
                            if (!cls.scale_banks[r][k]) continue;
                            const std::size_t sbytes = cls.scale_rows[r][k] * sizeof(float);
                            const float * sptr = source_->expert_scale_ptr(
                                il, mp_item.expert, roles[r], static_cast<ScaleKind>(k));
                            if (dev.is_metal_uma) {
                                ggml_backend_tensor_set(cls.scale_banks[r][k], sptr, mp_item.victim * sbytes, sbytes);
                            } else {
                                ggml_backend_tensor_set_async(
                                    backend, cls.scale_banks[r][k], sptr, mp_item.victim * sbytes, sbytes);
                            }
                            stats_.h2d_bytes += sbytes;
                            dev.dev_stats.h2d_bytes += sbytes;
                        }
                    }
                    if (stage_trace_enabled_) {
                        const std::uint64_t th1 = steady_now_ns();
                        h2d_sub_this_cb_ns += (th1 >= th0) ? (th1 - th0) : 0;
                    }
                };

                const std::size_t orig_demand_misses = demand_miss_indices_.size();

                // Direction 3: Zero-copy direct H2D DMA from bounded pinned Host HS slots.
                // Bypasses staging_buf_ memcpy, worker wakeups, and staging batch syncs while
                // pinning each source HS slot until the next ggml_backend_synchronize(backend).
                if (!pinned_hs_spans_.empty() && host_hs_pool_ && host_hs_pool_->supports_layer(il)) {
                    const std::size_t hs_cid = host_hs_pool_->plan().layers[il].class_id;
                    if (hs_cid < pinned_hs_class_ranges_.size()) {
                        struct PinnedFilterCtx {
                            const std::array<PinnedHsRoleRange, 3> * ranges;
                            const std::array<std::size_t, 3> * role_bytes;
                        };
                        const PinnedFilterCtx fctx{&pinned_hs_class_ranges_[hs_cid], &cls.role_bytes};
                        const SlotPool::ReadPinFilterFn filter_fn =
                            [](const std::array<const unsigned char *, 3> & ptrs, void * ud) noexcept -> bool {
                                const auto * ctx = static_cast<const PinnedFilterCtx *>(ud);
                                for (std::size_t r = 0; r < 3; ++r) {
                                    const std::size_t rb = (*ctx->role_bytes)[r];
                                    if (rb == 0) continue;
                                    const auto & rg = (*ctx->ranges)[r];
                                    if (!ptrs[r] || !rg.begin || ptrs[r] < rg.begin || ptrs[r] + rb > rg.end) {
                                        return false;
                                    }
                                }
                                return true;
                            };
                        const std::size_t max_direct_pins = std::max<std::size_t>(16u, stats_.host_hs_slots / 8u);
                        // Pre-reserve pinned_hs_leases BEFORE submitting async H2D so push_back cannot
                        // throw after enqueueing DMA (prevents premature lease unlock window on bad_alloc).
                        if (dev.pinned_hs_leases.size() < max_direct_pins) {
                            dev.pinned_hs_leases.reserve(std::min<std::size_t>(
                                max_direct_pins,
                                dev.pinned_hs_leases.size() + demand_miss_indices_.size()));
                        }
                        std::size_t write_idx = 0;
                        for (std::size_t read_idx = 0; read_idx < demand_miss_indices_.size(); ++read_idx) {
                            const std::size_t mi = demand_miss_indices_[read_idx];
                            const auto & mp = miss_plans_[mi];
                            bool handled_direct = false;
                            if (dev.pinned_hs_leases.size() < max_direct_pins) {
                                std::array<const unsigned char *, 3> pinned_ptrs{};
                                auto pin_lease = host_hs_pool_->try_pin_ready_read(
                                    il, mp.expert, pinned_ptrs, filter_fn, const_cast<PinnedFilterCtx *>(&fctx));
                                if (pin_lease.valid()) {
                                    const std::array<unsigned char *, 3> dma_ptrs{
                                        const_cast<unsigned char *>(pinned_ptrs[0]),
                                        const_cast<unsigned char *>(pinned_ptrs[1]),
                                        const_cast<unsigned char *>(pinned_ptrs[2]),
                                    };
                                    // Transfer ownership into dev.pinned_hs_leases BEFORE submit_h2d_expert
                                    // so any exception cleanly synchronizes backend before releasing the lease.
                                    dev.pinned_hs_leases.push_back(std::move(pin_lease));
                                    submit_h2d_expert(mp, dma_ptrs);
                                    ++stats_.host_hs_hits;
                                    ++stats_.pinned_hs_direct_hits;
                                    stats_.pinned_hs_direct_bytes += cls.stride;
                                    stats_.h2d_bytes += cls.stride;
                                    dev.dev_stats.h2d_bytes += cls.stride;
                                    handled_direct = true;
                                }
                            }
                            if (!handled_direct) {
                                demand_miss_indices_[write_idx++] = mi;
                            }
                        }
                        demand_miss_indices_.resize(write_idx);
                    }
                }

                const bool use_metal_direct_wave = cls.metal_direct_shared;
                auto item_role_ptrs = [&](std::size_t slot_idx, const MissPlan & mp_item) -> std::array<unsigned char *, 3> {
                    if (use_metal_direct_wave) {
                        return {
                            cls.metal_role_ptrs[0] ? (cls.metal_role_ptrs[0] + mp_item.victim * cls.role_bytes[0]) : nullptr,
                            cls.metal_role_ptrs[1] ? (cls.metal_role_ptrs[1] + mp_item.victim * cls.role_bytes[1]) : nullptr,
                            cls.metal_role_ptrs[2] ? (cls.metal_role_ptrs[2] + mp_item.victim * cls.role_bytes[2]) : nullptr,
                        };
                    }
                    unsigned char * st_ptr = staging_base_ + slot_idx * staging_slot_stride_;
                    return {
                        st_ptr,
                        st_ptr + cls.role_bytes[0],
                        st_ptr + cls.role_bytes[0] + cls.role_bytes[1],
                    };
                };

                for (std::size_t base = 0; base < demand_miss_indices_.size(); base += demand_slots_) {
                    if (base > 0 && !use_metal_direct_wave) {
                        ggml_backend_synchronize(backend);
                        dev.pinned_hs_leases.clear();
                    }
                    const std::size_t wcount = std::min(demand_slots_, demand_miss_indices_.size() - base);
                    wave_use_metal_direct_ = use_metal_direct_wave;
                    if (use_metal_direct_wave) {
                        for (std::size_t i = 0; i < wcount; ++i) {
                            const auto & mp = miss_plans_[demand_miss_indices_[base + i]];
                            wave_metal_dst_ptrs_[i] = item_role_ptrs(i, mp);
                        }
                    }

                    if (worker_count_ > 0) {
                        wave_tasks_.clear();
                        const bool split_hs_roles = (worker_count_ >= 2 && cls.stride >= (4ULL << 20));
                        std::vector<WaveTask> hs_tasks;
                        hs_tasks.reserve(split_hs_roles ? (wcount * 3) : wcount);
                        bool wave_has_nvme = false;
                        std::size_t wave_nvme_exps = 0;

                        for (std::size_t i = 0; i < wcount; ++i) {
                            const auto & mp = miss_plans_[demand_miss_indices_[base + i]];
                            wave_ready_[i].store(0, std::memory_order_relaxed);
                            wave_from_hs_[i].store(0, std::memory_order_relaxed);
                            wave_issued_[i] = 0;
                            wave_retain_leases_[i].rollback();

                            const bool in_hs = host_hs_pool_ && host_hs_pool_->supports_layer(il) &&
                                               host_hs_pool_->contains_or_inflight(il, mp.expert);
                            if (in_hs) {
                                wave_from_hs_[i].store(1, std::memory_order_relaxed);
                                if (split_hs_roles) {
                                    const auto active_roles = static_cast<std::uint8_t>(source_->active_role_count(il));
                                    wave_roles_left_[i].store(active_roles, std::memory_order_relaxed);
                                    for (std::size_t r = 0; r < 3; ++r) {
                                        if (cls.role_bytes[r] == 0) continue;
                                        hs_tasks.push_back(WaveTask{i, i, mp.expert, 1, static_cast<std::uint8_t>(r), nullptr});
                                    }
                                } else {
                                    wave_roles_left_[i].store(1, std::memory_order_relaxed);
                                    hs_tasks.push_back(WaveTask{i, i, mp.expert, 1, 3, nullptr});
                                }
                            } else {
                                bool ring_hit = false;
                                if (bypass_prefetch_ring_) {
                                    const auto st_role_ptrs = item_role_ptrs(i, mp);
                                    bool was_late = false;
                                    if (bypass_prefetch_ring_->try_consume(
                                            il, mp.expert, /*wait_if_inflight=*/true,
                                            st_role_ptrs, cls.role_bytes, was_late)) {
                                        ring_hit = true;
                                        if (mp.retain_hs && host_hs_pool_ && host_hs_pool_->supports_layer(il)) {
                                            const std::array<const void *, 3> c_ptrs = {
                                                st_role_ptrs[0], st_role_ptrs[1], st_role_ptrs[2]};
                                            host_hs_pool_->retain(il, mp.expert, c_ptrs);
                                        }
                                        wave_from_hs_[i].store(1, std::memory_order_relaxed);
                                        wave_roles_left_[i].store(0, std::memory_order_relaxed);
                                        wave_ready_[i].store(1, std::memory_order_release);
                                    }
                                }
                                if (!ring_hit) {
                                    wave_has_nvme = true;
                                    ++wave_nvme_exps;
                                    if (mp.retain_hs && host_hs_pool_ && host_hs_pool_->supports_layer(il)) {
                                        wave_retain_leases_[i] =
                                            host_hs_pool_->acquire_retain_slot(il, mp.expert, mp.prefer_warm_hs);
                                    }
                                    const auto active_roles = static_cast<std::uint8_t>(source_->active_role_count(il));
                                    wave_roles_left_[i].store(active_roles, std::memory_order_relaxed);
                                    for (std::size_t r = 0; r < 3; ++r) {
                                        if (cls.role_bytes[r] == 0) continue;
                                        wave_tasks_.push_back(
                                            WaveTask{i, i, mp.expert, 0, static_cast<std::uint8_t>(r), nullptr});
                                    }
                                }
                            }
                        }

                        if (wave_has_nvme) {
                            ensure_pre_verified();
                        }
                        struct DemandP0Guard {
                            HeteroExperts * self;
                            std::atomic<std::uint32_t> & active;
                            SsPrefetchController * ctrl;
                            std::uint64_t & tok_wait_ns;
                            std::uint64_t & tok_svc_ns;
                            std::uint64_t & tok_exps;
                            std::uint64_t t0;
                            std::size_t nvme_exps;
                            bool engaged;
                            bool record_decode_stats;
                            DemandP0Guard(HeteroExperts * s,
                                          std::atomic<std::uint32_t> & a, SsPrefetchController * c,
                                          std::uint64_t & twns, std::uint64_t & tsns, std::uint64_t & tex,
                                          std::size_t nex, bool on, bool rec_dec) noexcept
                                : self(s), active(a), ctrl(c), tok_wait_ns(twns), tok_svc_ns(tsns), tok_exps(tex),
                                  t0((on && rec_dec) ? steady_now_ns() : 0), nvme_exps(nex),
                                  engaged(on), record_decode_stats(rec_dec) {
                                if (engaged) {
                                    active.fetch_add(1, std::memory_order_acq_rel);
                                }
                            }
                            ~DemandP0Guard() noexcept {
                                if (engaged) {
                                    if (active.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                                        self->notify_p0_idle_all();
                                    }
                                    if (record_decode_stats && t0 > 0 && nvme_exps > 0) {
                                        const std::uint64_t t1 = steady_now_ns();
                                        if (t1 >= t0) {
                                            const std::uint64_t dt = t1 - t0;
                                            self->record_p0_io_sample(dt, nvme_exps);
                                            if (ctrl) {
                                                tok_wait_ns += dt;
                                                tok_svc_ns += dt;
                                                tok_exps += nvme_exps;
                                            }
                                        }
                                    }
                                }
                            }
                        } demand_p0_guard(this, p0_active_io_, ss_prefetch_controller_.get(),
                                          token_p0_wait_ns_, token_p0_io_service_ns_, token_p0_nvme_experts_,
                                          wave_nvme_exps, wave_has_nvme, is_decode_step);

                        if (wcount == 1 && !wave_has_nvme && !split_hs_roles) {
                            const auto & mp = miss_plans_[demand_miss_indices_[base]];
                            unsigned char * st_ptr = staging_base_;
                            const std::array<unsigned char *, 3> role_ptrs = {
                                st_ptr,
                                st_ptr + cls.role_bytes[0],
                                st_ptr + cls.role_bytes[0] + cls.role_bytes[1],
                            };
                            bool copied = (wave_ready_[0].load(std::memory_order_acquire) == 1);
                            if (!copied) {
                                copied = true;
                                for (std::size_t r = 0; r < 3; ++r) {
                                    if (cls.role_bytes[r] == 0) continue;
                                    if (!host_hs_pool_->copy(il, mp.expert, roles[r],
                                                             role_ptrs[r], cls.role_bytes[r])) {
                                        copied = false;
                                        break;
                                    }
                                }
                            }
                            if (copied) {
                                ++stats_.host_hs_hits;
                            } else {
                                ensure_pre_verified();
                                any_nvme_this_layer = true;
                                for (std::size_t r = 0; r < 3; ++r) {
                                    if (cls.role_bytes[r] == 0) continue;
                                    read_role_from_source(il, mp.expert, r, role_ptrs[r], nullptr,
                                                          cls.role_bytes[r], 0,
                                                          use_direct_io_for_phase(batch_phase_), batch_phase_);
                                }
                                ++stats_.nvme_reads;
                                stats_.nvme_blocks_read += active_roles;
                                stats_.nvme_bytes += cls.stride;
                            }
                            submit_h2d_expert(mp, role_ptrs);
                            stats_.h2d_bytes += cls.stride;
                            dev.dev_stats.h2d_bytes += cls.stride;
                            continue;
                        }

                        // Sort NVMe role tasks by (shard, offset) and coalesce adjacent
                        // bounded-gap extents (<= 64 KiB gap, <= 4 MiB span).
                        std::vector<WaveTask> raw_nvme_tasks;
                        if (wave_has_nvme) {
                            raw_nvme_tasks.swap(wave_tasks_);
                            build_coalesced_groups(il, raw_nvme_tasks, wave_coalesced_groups_);
                            stats_.nvme_coalesced_reads += wave_coalesced_groups_.size();
                            for (const auto & cg : wave_coalesced_groups_) {
                                if (cg.items.size() > 1) {
                                    stats_.nvme_coalesced_blocks += cg.items.size();
                                }
                            }
                        } else {
                            wave_coalesced_groups_.clear();
                        }

                        bool ran_uring_nvme = false;
#ifdef __linux__
                        // Batch-submit coalesced NVMe reads via io_uring when >= 2 groups exist,
                        // overlapping Host HS worker copies and out-of-order H2D streaming!
                        if (hetero_uring_ && wave_coalesced_groups_.size() >= 2) {
                            ran_uring_nvme = true;
                            const bool has_hs_workers = !hs_tasks.empty();
                            if (has_hs_workers) {
                                wave_tasks_ = std::move(hs_tasks);
                                wave_is_prefetch_ = false;
                                wave_phase_ = batch_phase_;
                                wave_use_direct_ = use_direct_io_for_phase(batch_phase_);
                                wave_layer_ = il;
                                wave_device_id_ = dev_idx;
                                wave_class_id_ = cid;
                                wave_item_count_ = wcount;
                                wave_error_ = nullptr;
                                pf_cancel_.store(0, std::memory_order_relaxed);
                                wave_next_task_.store(0, std::memory_order_relaxed);
                                {
                                    std::lock_guard<std::mutex> lock(wave_mutex_);
                                    wave_remaining_ = worker_count_;
                                    ++wave_gen_;
                                }
                                wave_cv_.notify_all();
                            }

                            const std::size_t n_groups = wave_coalesced_groups_.size();
                            const std::size_t qd = std::min<std::size_t>(uring_qd_, n_groups);
                            const auto page = static_cast<std::size_t>(source_->page_size());
                            const auto page_mask = static_cast<std::uint64_t>(page - 1);
                            const bool use_direct = use_direct_io_for_phase(batch_phase_);

                            if (uring_bounces_.size() < qd) {
                                uring_bounces_.resize(qd);
                            }
                            struct UringInFlight {
                                std::size_t group_idx = kMissing;
                                std::size_t head = 0;
                                std::size_t need_end = 0;
                                std::size_t read_len = 0;
                                unsigned char * buf_ptr = nullptr;
                                bool direct_into_dst = false;
                            };
                            std::vector<UringInFlight> slots(qd);
                            std::vector<std::size_t> free_slots;
                            free_slots.reserve(qd);
                            for (std::size_t s = 0; s < qd; ++s) {
                                free_slots.push_back(s);
                            }

                            std::size_t next_g = 0;
                            std::size_t in_flight = 0;
                            std::size_t issued = 0;
                            std::exception_ptr uring_err;

                            auto flush_ready_h2d = [&]() {
                                for (std::size_t i = 0; i < wcount; ++i) {
                                    if (wave_issued_[i]) continue;
                                    const std::uint8_t st = wave_ready_[i].load(std::memory_order_acquire);
                                    if (st == 0) continue;
                                    if (st != 1) {
                                        if (!uring_err) {
                                            uring_err = std::make_exception_ptr(
                                                Error(Failure::io, "HeteroExperts HS worker failed during uring wave"));
                                        }
                                        return;
                                    }
                                    const auto & mp = miss_plans_[demand_miss_indices_[base + i]];
                                    const auto role_ptrs = item_role_ptrs(i, mp);
                                    submit_h2d_expert(mp, role_ptrs);
                                    wave_issued_[i] = 1;
                                    ++issued;
                                }
                            };

                            while ((next_g < n_groups || in_flight > 0) && !uring_err) {
                                std::size_t queued_now = 0;
                                while (next_g < n_groups && !free_slots.empty()) {
                                    const std::size_t slot = free_slots.back();
                                    const auto & grp = wave_coalesced_groups_[next_g];
                                    const int fd = use_direct
                                        ? source_->shard_direct_fd(grp.shard)
                                        : source_->shard_fd(grp.shard);
                                    const std::uint64_t read_off = use_direct ? (grp.offset & ~page_mask) : grp.offset;
                                    const std::size_t head = static_cast<std::size_t>(grp.offset - read_off);
                                    const std::size_t need_end = capacity_add(head, grp.span_bytes);
                                    const std::size_t read_len = use_direct ? align_up_sz(need_end, page) : grp.span_bytes;

                                    unsigned char * dst_buf = nullptr;
                                    bool direct_into_dst = false;
                                    if (!use_direct && grp.items.size() == 1) {
                                        const auto & it = grp.items[0];
                                        const auto & lease = wave_retain_leases_[it.item_idx];
                                        unsigned char * hs_dst = lease.valid() ? lease.dest_ptrs()[it.role_idx] : nullptr;
                                        unsigned char * st_ptr = staging_base_ + it.staging_slot * staging_slot_stride_;
                                        const std::array<unsigned char *, 3> role_ptrs = {
                                            st_ptr,
                                            st_ptr + cls.role_bytes[0],
                                            st_ptr + cls.role_bytes[0] + cls.role_bytes[1],
                                        };
                                        dst_buf = hs_dst ? hs_dst : role_ptrs[it.role_idx];
                                        direct_into_dst = true;
                                    } else {
                                        const std::size_t alloc_need = read_len + page;
                                        if (uring_bounces_[slot].size() < alloc_need) {
                                            uring_bounces_[slot].resize(alloc_need);
                                        }
                                        const auto raw_p = reinterpret_cast<std::uintptr_t>(uring_bounces_[slot].data());
                                        const auto al_p = (raw_p + static_cast<std::uintptr_t>(page - 1)) &
                                                          ~static_cast<std::uintptr_t>(page - 1);
                                        dst_buf = reinterpret_cast<unsigned char *>(al_p);
                                    }

                                    if (!hetero_uring_->try_queue_read(fd, static_cast<std::uint64_t>(slot),
                                                                       read_off, dst_buf, read_len)) {
                                        break;
                                    }
                                    free_slots.pop_back();
                                    slots[slot] = UringInFlight{next_g, head, need_end, read_len, dst_buf, direct_into_dst};
                                    ++next_g;
                                    ++in_flight;
                                    ++queued_now;
                                }
                                if (queued_now > 0) {
                                    ++stats_.nvme_uring_submits;
                                    stats_.nvme_uring_reqs += queued_now;
                                    source_->record_read_request(queued_now);
                                    source_->record_uring_submit(1, queued_now);
                                }
                                try {
                                    hetero_uring_->submit_and_wait(in_flight > 0 ? 1U : 0U);
                                } catch (...) {
                                    uring_err = std::current_exception();
                                    break;
                                }

                                IoUringCompletion cqe{};
                                while (hetero_uring_->pop_cqe(cqe)) {
                                    const auto slot = static_cast<std::size_t>(cqe.user_data);
                                    const auto inf = slots[slot];
                                    free_slots.push_back(slot);
                                    --in_flight;

                                    const auto & grp = wave_coalesced_groups_[inf.group_idx];
                                    if (cqe.res < 0 || static_cast<std::size_t>(cqe.res) < inf.need_end) {
                                        if (!uring_err) {
                                            const int serr = cqe.res < 0 ? -cqe.res : 0;
                                            uring_err = std::make_exception_ptr(Error(
                                                serr ? Failure::io : Failure::short_read,
                                                "HeteroExperts io_uring coalesced read failed",
                                                cqe.res > 0 ? static_cast<std::size_t>(cqe.res) : 0,
                                                serr, grp.offset));
                                        }
                                        continue;
                                    }
                                    record_phase_io(batch_phase_, use_direct, 1, inf.read_len);
                                    try {
                                        const unsigned char * base_hot = inf.buf_ptr + inf.head;
                                        for (const auto & it : grp.items) {
                                            const unsigned char * src_hot = base_hot + it.rel_offset;
                                            unsigned char * st_ptr = staging_base_ + it.staging_slot * staging_slot_stride_;
                                            const std::array<unsigned char *, 3> role_ptrs = {
                                                st_ptr,
                                                st_ptr + cls.role_bytes[0],
                                                st_ptr + cls.role_bytes[0] + cls.role_bytes[1],
                                            };
                                            const auto & lease = wave_retain_leases_[it.item_idx];
                                            unsigned char * hs_dst = lease.valid() ? lease.dest_ptrs()[it.role_idx] : nullptr;
                                            if (inf.direct_into_dst) {
                                                if (hs_dst && hs_dst == inf.buf_ptr) {
                                                    std::memcpy(role_ptrs[it.role_idx], hs_dst, it.bytes);
                                                }
                                            } else {
                                                std::memcpy(role_ptrs[it.role_idx], src_hot, it.bytes);
                                                if (hs_dst) {
                                                    std::memcpy(hs_dst, src_hot, it.bytes);
                                                }
                                            }
                                            source_->validate_and_advise_extent(
                                                il, it.expert, 1, roles[it.role_idx],
                                                role_ptrs[it.role_idx], it.bytes, false, false);
                                            if (wave_roles_left_[it.item_idx].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                                                wave_from_hs_[it.item_idx].store(0, std::memory_order_relaxed);
                                                wave_ready_[it.item_idx].store(1, std::memory_order_release);
                                            }
                                        }
                                    } catch (...) {
                                        if (!uring_err) {
                                            uring_err = std::current_exception();
                                        }
                                    }
                                }
                                flush_ready_h2d();
                            }

                            // Drain any remaining in-flight CQEs if an error occurred mid-wave.
                            while (in_flight > 0) {
                                try {
                                    hetero_uring_->submit_and_wait(1U);
                                    IoUringCompletion cqe{};
                                    while (hetero_uring_->pop_cqe(cqe)) {
                                        --in_flight;
                                    }
                                } catch (...) {
                                    break;
                                }
                            }
                            if (has_hs_workers) {
                                {
                                    std::unique_lock<std::mutex> lock(wave_mutex_);
                                    wave_done_cv_.wait(lock, [&]() { return wave_remaining_ == 0; });
                                }
                                flush_ready_h2d();
                            }
                            if (uring_err || wave_error_) {
                                for (std::size_t i = 0; i < wcount; ++i) {
                                    wave_retain_leases_[i].rollback();
                                }
                                if (uring_err) std::rethrow_exception(uring_err);
                                std::rethrow_exception(wave_error_);
                            }
                            for (std::size_t i = 0; i < wcount; ++i) {
                                if (wave_retain_leases_[i].valid()) {
                                    wave_retain_leases_[i].commit();
                                }
                                if (wave_from_hs_[i].load(std::memory_order_relaxed)) {
                                    ++stats_.host_hs_hits;
                                } else {
                                    any_nvme_this_layer = true;
                                    ++stats_.nvme_reads;
                                    stats_.nvme_blocks_read += active_roles;
                                    stats_.nvme_bytes += cls.stride;
                                }
                                stats_.h2d_bytes += cls.stride;
                                dev.dev_stats.h2d_bytes += cls.stride;
                            }
                        }
#endif
                        if (!ran_uring_nvme) {
                            wave_tasks_.clear();
                            for (std::size_t g = 0; g < wave_coalesced_groups_.size(); ++g) {
                                WaveTask wt{};
                                wt.coalesced_group_idx = g;
                                wave_tasks_.push_back(wt);
                            }
                            for (const auto & t : hs_tasks) {
                                wave_tasks_.push_back(t);
                            }

                            wave_is_prefetch_ = false;
                            wave_phase_ = batch_phase_;
                            wave_use_direct_ = use_direct_io_for_phase(batch_phase_);
                            wave_layer_ = il;
                            wave_device_id_ = dev_idx;
                            wave_class_id_ = cid;
                            wave_item_count_ = wcount;
                            wave_error_ = nullptr;
                            pf_cancel_.store(0, std::memory_order_relaxed);
                            wave_next_task_.store(0, std::memory_order_relaxed);
                            {
                                std::lock_guard<std::mutex> lock(wave_mutex_);
                                wave_remaining_ = worker_count_;
                                ++wave_gen_;
                            }
                            wave_cv_.notify_all();

                            // For pure Host-HS waves (no NVMe), let the caller thread also execute
                            // tasks immediately while workers wake up (hides condvar latency!).
                            if (!wave_has_nvme) {
                                for (;;) {
                                    const std::size_t idx = wave_next_task_.fetch_add(1, std::memory_order_relaxed);
                                    if (idx >= wave_tasks_.size()) {
                                        break;
                                    }
                                    try {
                                        execute_wave_task(worker_count_, wave_tasks_[idx]);
                                    } catch (...) {
                                        {
                                            std::lock_guard<std::mutex> err_lock(wave_err_mutex_);
                                            if (!wave_error_) {
                                                wave_error_ = std::current_exception();
                                            }
                                        }
                                        wave_ready_[wave_tasks_[idx].item_idx].store(2, std::memory_order_release);
                                        break;
                                    }
                                }
                            }

                            std::size_t issued = 0;
                            bool had_err = false;
                            std::uint32_t idle_spins = 0;
                            while (issued < wcount && !had_err) {
                                bool progressed = false;
                                for (std::size_t i = 0; i < wcount; ++i) {
                                    if (wave_issued_[i]) {
                                        continue;
                                    }
                                    const std::uint8_t st = wave_ready_[i].load(std::memory_order_acquire);
                                    if (st == 0) {
                                        continue;
                                    }
                                    if (st != 1) {
                                        had_err = true;
                                        break;
                                    }
                                    const auto & mp = miss_plans_[demand_miss_indices_[base + i]];
                                    const auto role_ptrs = item_role_ptrs(i, mp);
                                    submit_h2d_expert(mp, role_ptrs);
                                    wave_issued_[i] = 1;
                                    ++issued;
                                    progressed = true;
                                }
                                if (!progressed && issued < wcount && !had_err) {
                                    if (++idle_spins < 64) {
                                        cpu_relax();
                                    } else {
                                        idle_spins = 0;
                                        std::this_thread::yield();
                                    }
                                } else {
                                    idle_spins = 0;
                                }
                            }

                            {
                                std::unique_lock<std::mutex> lock(wave_mutex_);
                                wave_done_cv_.wait(lock, [&]() { return wave_remaining_ == 0; });
                            }
                            if (had_err || wave_error_) {
                                for (std::size_t i = 0; i < wcount; ++i) {
                                    wave_retain_leases_[i].rollback();
                                }
                                if (wave_error_) {
                                    std::rethrow_exception(wave_error_);
                                }
                                throw Error(Failure::io, "HeteroExperts parallel demand wave failed");
                            }

                            for (std::size_t i = 0; i < wcount; ++i) {
                                if (wave_retain_leases_[i].valid()) {
                                    wave_retain_leases_[i].commit();
                                }
                                if (wave_from_hs_[i].load(std::memory_order_relaxed)) {
                                    ++stats_.host_hs_hits;
                                } else {
                                    any_nvme_this_layer = true;
                                    ++stats_.nvme_reads;
                                    stats_.nvme_blocks_read += active_roles;
                                    stats_.nvme_bytes += cls.stride;
                                }
                                stats_.h2d_bytes += cls.stride;
                                dev.dev_stats.h2d_bytes += cls.stride;
                            }
                        }
                    } else {
                        for (std::size_t i = 0; i < wcount; ++i) {
                            const auto & mp = miss_plans_[demand_miss_indices_[base + i]];
                            const auto role_ptrs = item_role_ptrs(i, mp);
                            bool hs_hit = false;
                            if (host_hs_pool_ && host_hs_pool_->supports_layer(il)) {
                                bool copied = true;
                                for (std::size_t r = 0; r < 3; ++r) {
                                    if (cls.role_bytes[r] == 0) continue;
                                    if (!host_hs_pool_->copy(il, mp.expert, roles[r],
                                                             role_ptrs[r], cls.role_bytes[r])) {
                                        copied = false;
                                        break;
                                    }
                                }
                                hs_hit = copied;
                            }
                            if (!hs_hit && bypass_prefetch_ring_) {
                                bool was_late = false;
                                if (bypass_prefetch_ring_->try_consume(
                                        il, mp.expert, /*wait_if_inflight=*/true,
                                        role_ptrs, cls.role_bytes, was_late)) {
                                    hs_hit = true;
                                    if (mp.retain_hs && host_hs_pool_ && host_hs_pool_->supports_layer(il)) {
                                        const std::array<const void *, 3> c_ptrs = {
                                            role_ptrs[0], role_ptrs[1], role_ptrs[2]};
                                        host_hs_pool_->retain(il, mp.expert, c_ptrs);
                                    }
                                }
                            }
                            if (hs_hit) {
                                ++stats_.host_hs_hits;
                            } else {
                                // Track synchronous single-thread P0 disk reads so hs_warmer / ss_prefetch
                                // never mistake an active slow P0 read for an idle storage window.
                                struct SyncP0IoGuard {
                                    HeteroExperts * self;
                                    explicit SyncP0IoGuard(HeteroExperts * s) noexcept : self(s) {
                                        self->p0_active_io_.fetch_add(1, std::memory_order_acq_rel);
                                    }
                                    ~SyncP0IoGuard() noexcept {
                                        if (self->p0_active_io_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                                            self->notify_p0_idle_all();
                                        }
                                    }
                                } sync_p0_guard(this);
                                ensure_pre_verified();
                                any_nvme_this_layer = true;
                                SlotPool::PrefetchLease lease;
                                if (mp.retain_hs && host_hs_pool_ && host_hs_pool_->supports_layer(il)) {
                                    lease = host_hs_pool_->acquire_retain_slot(il, mp.expert, mp.prefer_warm_hs);
                                }
                                for (std::size_t r = 0; r < 3; ++r) {
                                    if (cls.role_bytes[r] == 0) continue;
                                    unsigned char * hs_dst = lease.valid() ? lease.dest_ptrs()[r] : nullptr;
                                    read_role_from_source(il, mp.expert, r, role_ptrs[r], hs_dst,
                                                          cls.role_bytes[r], 0,
                                                          use_direct_io_for_phase(batch_phase_), batch_phase_);
                                }
                                if (lease.valid()) {
                                    lease.commit();
                                }
                                ++stats_.nvme_reads;
                                stats_.nvme_blocks_read += active_roles;
                                stats_.nvme_bytes += cls.stride;
                            }
                            submit_h2d_expert(mp, role_ptrs);
                            stats_.h2d_bytes += cls.stride;
                            dev.dev_stats.h2d_bytes += cls.stride;
                        }
                    }
                }

                if (any_nvme_this_layer) {
                    const std::uint64_t tv0 = stage_trace_enabled_ ? steady_now_ns() : 0;
                    source_->verify_identity();
                    if (stage_trace_enabled_) {
                        const std::uint64_t tv1 = steady_now_ns();
                        verify_this_cb_ns += (tv1 >= tv0) ? (tv1 - tv0) : 0;
                    }
                }
                if (stage_trace_enabled_) {
                    const std::uint64_t t_dem1 = steady_now_ns();
                    demand_wave_this_cb_ns = (t_dem1 >= t_dem0) ? (t_dem1 - t_dem0) : 0;
                    const std::uint64_t excl = h2d_sub_this_cb_ns + verify_this_cb_ns;
                    const std::uint64_t net_io = demand_wave_this_cb_ns >= excl ? (demand_wave_this_cb_ns - excl) : 0;
                    if (any_nvme_this_layer) {
                        st_bkt.demand_nvme_wave_ns += net_io;
                    } else {
                        st_bkt.demand_hs_only_ns += net_io;
                    }
                    st_bkt.h2d_submit_ns += h2d_sub_this_cb_ns;
                    st_bkt.verify_ns += verify_this_cb_ns;
                    record_trace_event(any_nvme_this_layer ? "demand_nvme_io" : "demand_hs_io",
                                       t_dem0, t_dem1, il, orig_demand_misses, is_decode_step);
                }
            } else if (stage_trace_enabled_) {
                const std::uint64_t t_after_pf = steady_now_ns();
                if (t_after_pf >= t_before_miss_ns) {
                    st_bkt.plan_ns += (t_after_pf - t_before_miss_ns);
                }
            }
        }

        // Always snapshot phys_slot_maps_[il] into pinned DMA mirror (if available) and upload onto GPU dst.
        const std::uint64_t t_sm0 = stage_trace_enabled_ ? steady_now_ns() : 0;
        {
            RoctxScope roctx_sm(roctx_range_push_fn_, roctx_range_pop_fn_,
                                roctx_enabled_ ? (roctx_is_dec ? "ppr:slotmap_upload_decode" : "ppr:slotmap_upload_prefill") : nullptr);
            std::int32_t * sm_src = (virt_il < pinned_slotmap_ptrs_.size() && pinned_slotmap_ptrs_[virt_il] != nullptr)
                                        ? pinned_slotmap_ptrs_[virt_il]
                                        : host_slot_map_ptrs_[virt_il];
            std::memcpy(sm_src, phys_slot_maps_[il].data(),
                        phys_slot_maps_[il].size() * sizeof(std::int32_t));
            if (dev.is_metal_uma) {
                ggml_backend_tensor_set(dst, sm_src, 0, ggml_nbytes(dst));
            } else {
                ggml_backend_tensor_set_async(backend, dst, sm_src, 0, ggml_nbytes(dst));
            }
        }
        if (stage_trace_enabled_) {
            const std::uint64_t t_sm1 = steady_now_ns();
            st_bkt.slotmap_upload_ns += (t_sm1 >= t_sm0) ? (t_sm1 - t_sm0) : 0;
            record_trace_event("slotmap_upload", t_sm0, t_sm1, il, 0, is_decode_step);
        }

        if (config_.route_observer) {
            config_.route_observer(batch_first_pos_, n_tokens, virt_il, n_used, ids_buf_.data(), nullptr,
                                   config_.route_observer_data);
        }

        // Launch Cold-CPU Host HS lease & async NVMe reads AFTER slot_map H2D upload so cold NVMe
        // I/O overlaps with GPU GET_ROWS + MUL_MAT_ID + D2H cur_2d AND Phase 1 HS-hit Cold-CPU GEMV!
        if (use_cold_cpu_this_layer && !cold_ids_scratch_.empty()) {
            const std::uint64_t t_cp0 = stage_trace_enabled_ ? steady_now_ns() : 0;
            // Release any cross-device pinned Host HS read leases before Cold-CPU acquires its
            // decode group so temporary DMA pins on another GPU cannot starve Cold-CPU slots.
            for (auto & other_dev : devices_) {
                if (!other_dev.pinned_hs_leases.empty() && other_dev.gpu_backend) {
                    ggml_backend_synchronize(other_dev.gpu_backend);
                    other_dev.pinned_hs_leases.clear();
                }
            }
            cold_lease_.emplace(host_hs_pool_->acquire_decode_group(
                il, cold_ids_scratch_.data(), cold_ids_scratch_.size()));
            cold_already_ready_scratch_.assign(cold_ids_scratch_.size(), 0);
            for (std::size_t ci = 0; ci < cold_ids_scratch_.size(); ++ci) {
                if (cold_lease_->already_ready()[ci]) {
                    cold_already_ready_scratch_[ci] = 1;
                } else if (bypass_prefetch_ring_) {
                    // Promote timely BypassPrefetchRing hits immediately into the HS lease slot
                    // so they execute in Phase 1 CPU GEMV with zero NVMe wait!
                    bool was_late = false;
                    if (bypass_prefetch_ring_->try_consume(
                            il, static_cast<std::size_t>(cold_ids_scratch_[ci]),
                            /*wait_if_inflight=*/false,
                            cold_lease_->dest_ptrs()[ci], cls.role_bytes, was_late)) {
                        cold_already_ready_scratch_[ci] = 1;
                    }
                }
            }
            std::fill(cold_phys_slot_for_rank_.begin(), cold_phys_slot_for_rank_.end(), -1);
            cold_p1_slots_.clear();
            cold_p1_ranks_.clear();
            cold_p2_slots_.clear();
            cold_p2_ranks_.clear();
            cold_p1_active_count_ = 0;
            cold_p2_active_count_ = 0;
            if (n_tokens == 1) {
                for (std::size_t rank = 0; rank < n_used; ++rank) {
                    const std::int32_t eid = ids_buf_[rank];
                    for (std::size_t ci = 0; ci < cold_ids_scratch_.size(); ++ci) {
                        if (cold_ids_scratch_[ci] == eid) {
                            const auto pslot = static_cast<std::int32_t>(cold_lease_->physical_slot(ci));
                            cold_phys_slot_for_rank_[rank] = pslot;
                            if (cold_already_ready_scratch_[ci]) {
                                cold_p1_slots_.push_back(pslot);
                                cold_p1_ranks_.push_back(static_cast<std::uint8_t>(rank));
                            } else {
                                cold_p2_slots_.push_back(pslot);
                                cold_p2_ranks_.push_back(static_cast<std::uint8_t>(rank));
                            }
                            break;
                        }
                    }
                }
            } else {
                if (cold_slot_by_expert_.size() < n_experts) {
                    cold_slot_by_expert_.assign(n_experts, -1);
                    cold_p1_by_expert_.assign(n_experts, 0);
                }
                for (std::size_t ci = 0; ci < cold_ids_scratch_.size(); ++ci) {
                    const auto eid = static_cast<std::size_t>(cold_ids_scratch_[ci]);
                    cold_slot_by_expert_[eid] = static_cast<std::int32_t>(cold_lease_->physical_slot(ci));
                    cold_p1_by_expert_[eid] = cold_already_ready_scratch_[ci];
                }
                cold_p1_matrix_.assign(n_tokens * n_used, -1);
                cold_p2_matrix_.assign(n_tokens * n_used, -1);
                for (std::size_t idx = 0; idx < n_ids; ++idx) {
                    const auto eid = static_cast<std::size_t>(ids_buf_[idx]);
                    const std::int32_t pslot = cold_slot_by_expert_[eid];
                    if (pslot >= 0) {
                        if (cold_p1_by_expert_[eid]) {
                            cold_p1_matrix_[idx] = pslot;
                            ++cold_p1_active_count_;
                        } else {
                            cold_p2_matrix_[idx] = pslot;
                            ++cold_p2_active_count_;
                        }
                    }
                }
                for (std::size_t ci = 0; ci < cold_ids_scratch_.size(); ++ci) {
                    const auto eid = static_cast<std::size_t>(cold_ids_scratch_[ci]);
                    cold_slot_by_expert_[eid] = -1;
                    cold_p1_by_expert_[eid] = 0;
                }
            }
            cold_pending_layer_ = il;
            cold_pending_count_ = cold_ids_scratch_.size();
            cold_pending_n_tokens_ = n_tokens;
            cold_pending_top_k_ = n_used;
            const bool can_async_cold =
#ifdef __linux__
                (worker_count_ > 0 || hetero_uring_ != nullptr);
#else
                (worker_count_ > 0);
#endif
            launch_cold_nvme_into_lease(il, dev_idx, cid, cold_ids_scratch_, *cold_lease_,
                                        cold_already_ready_scratch_, /*async=*/can_async_cold);
            if (stage_trace_enabled_ && !cold_wave_in_flight_) {
                const std::uint64_t t_cp1 = steady_now_ns();
                st_bkt.cold_prep_ns += (t_cp1 >= t_cp0) ? (t_cp1 - t_cp0) : 0;
            }
        }

        // Only launch speculative next-paged-MoE-layer pre-staging when explicitly enabled,
        // in decode phase, and not in Cold-CPU mode.
        if (!use_cold_cpu_this_layer && is_single_tok_decode) {
            for (std::size_t nv = virt_il + 1; nv < virtual_to_phys_.size(); ++nv) {
                const std::size_t next_phys = virtual_to_phys_[nv];
                if (source_->is_moe_layer(next_phys) && !phys_is_resident_[next_phys]) {
                    if (next_phys != il) {
                        launch_prefetch_for_layer(next_phys);
                    }
                    break;
                }
            }
        }

        // Always-on lightweight per-layer decode hit-rate & miss histogram stats.
        if (is_decode_step) {
            const std::size_t layer_vram_misses = unique_experts_.size() >= layer_vram_hits
                ? (unique_experts_.size() - layer_vram_hits) : 0;
            const std::uint64_t layer_hs_delta = stats_.host_hs_hits - hs_hits_before;
            const std::uint64_t sync_nvme_delta = stats_.nvme_reads - nvme_reads_before;
            const std::uint64_t total_layer_nvme =
                sync_nvme_delta + (cold_wave_in_flight_ ? cold_wave_nvme_count_ : 0);
            ++stats_.decode_layer_steps;
            if (layer_vram_misses == 0) {
                ++stats_.decode_layer_full_vram_hits;
            }
            if (miss_plans_.empty()) {
                ++stats_.decode_layer_zero_h2d;
            }
            if (total_layer_nvme == 0) {
                ++stats_.decode_layer_zero_nvme;
            }
            ++stats_.decode_vram_miss_hist[std::min<std::size_t>(layer_vram_misses, 9)];
            if (il < layer_decode_stats_.size()) {
                auto & ls = layer_decode_stats_[il];
                ++ls.steps;
                ls.requests += unique_experts_.size();
                ls.vram_hits += layer_vram_hits;
                if (layer_vram_misses == 0) ++ls.full_vram_hits;
                if (miss_plans_.empty()) ++ls.zero_h2d;
                if (total_layer_nvme == 0) ++ls.zero_nvme;
                ls.hs_hits += layer_hs_delta;
                ls.nvme_reads += sync_nvme_delta;
            }
        }

        ++stats_.copy_callbacks;
        const std::uint64_t copy_dt_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t_copy_start).count());
        if (stage_trace_enabled_) {
            last_cb_exit_ns_ = steady_now_ns();
        }
        stats_.copy_ns += copy_dt_ns;
        dev.dev_stats.copy_ns += copy_dt_ns;
        if (is_decode_step) {
            stats_.prepare_decode_ns += copy_dt_ns;
            ++stats_.prepare_decode_groups;
        } else {
            stats_.prepare_prefill_ns += copy_dt_ns;
            ++stats_.prepare_prefill_groups;
        }
        return true;
    } catch (const Error & err) {
        finish_prefetch_wave(false);
        wait_cold_nvme_wave(false);
        if (!dev.pinned_hs_leases.empty()) {
            if (backend) {
                ggml_backend_synchronize(backend);
            }
            dev.pinned_hs_leases.clear();
        }
        cold_lease_.reset();
        cold_pending_layer_ = kMissing;
        cold_pending_count_ = 0;
        has_failure_ = true;
        last_failure_ = err.failure;
        last_error_ = err.what();
        ++stats_.groups_failed;
        std::fprintf(stderr, "[ppr-hetero] ERROR at layer %zu: %s\n", il, last_error_.c_str());
        throw;
    } catch (const std::exception & err) {
        finish_prefetch_wave(false);
        wait_cold_nvme_wave(false);
        if (!dev.pinned_hs_leases.empty()) {
            if (backend) {
                ggml_backend_synchronize(backend);
            }
            dev.pinned_hs_leases.clear();
        }
        cold_lease_.reset();
        cold_pending_layer_ = kMissing;
        cold_pending_count_ = 0;
        has_failure_ = true;
        last_failure_ = Failure::compute;
        last_error_ = err.what();
        ++stats_.groups_failed;
        std::fprintf(stderr, "[ppr-hetero] ERROR at layer %zu: %s\n", il, last_error_.c_str());
        throw;
    }
}

std::string HeteroExperts::summary_json() const {
    const auto & d0 = devices_[0];
    const double cap_res = compute_capacity_residency_ratio();
    const double occ_res = compute_occupied_residency_ratio();
    double p0_p50 = 0.0, p0_p95 = 0.0;
    compute_p0_io_percentiles(p0_p50, p0_p95);
    std::ostringstream oss;
    oss << "{\"gpu_count\":" << devices_.size()
        << ",\"backend\":\"" << d0.device_info.backend_name << "\""
        << ",\"device\":\"" << d0.device_info.device_name << "\""
        << ",\"topology\":\"" << device_topology_name(d0.device_info.topology) << "\""
        << ",\"env_class\":\"" << env_class_name(env_class_) << "\""
        << ",\"env_host_hs_usable\":" << (env_host_hs_usable_ ? "true" : "false")
        << ",\"env_policy_reason\":\"" << env_policy_reason_ << "\""
        << ",\"vram_policy\":\"" << vram_policy_name(d0.effective_vram_policy) << "\""
        << ",\"cold_cpu_active\":" << (cold_cpu_active_ ? "true" : "false")
        << ",\"vram_budget\":" << d0.vram_budget.json()
        << ",\"pool_plan\":" << d0.pool_plan.json()
        << ",\"stats\":{\"vram_allocated_bytes\":" << stats_.vram_allocated_bytes
        << ",\"resident_vram_bytes\":" << stats_.resident_vram_bytes
        << ",\"paged_vram_bytes\":" << stats_.paged_vram_bytes
        << ",\"resident_layers\":" << stats_.resident_layers
        << ",\"paged_layers\":" << stats_.paged_layers
        << ",\"resident_load_ms\":" << stats_.resident_load_ms
        << ",\"safe_ubatch_limit\":" << stats_.safe_ubatch_limit
        << ",\"vram_chunks\":" << stats_.vram_chunks
        << ",\"vram_slots\":" << stats_.vram_slots
        << ",\"paged_vram_slots\":" << stats_.paged_vram_slots
        << ",\"host_hs_bytes\":" << stats_.host_hs_bytes
        << ",\"host_hs_slots\":" << stats_.host_hs_slots
        << ",\"pinned_hs_bytes\":" << stats_.pinned_hs_bytes
        << ",\"pinned_hs_register_ms\":" << stats_.pinned_hs_register_ms
        << ",\"pinned_hs_direct_hits\":" << stats_.pinned_hs_direct_hits
        << ",\"pinned_hs_direct_bytes\":" << stats_.pinned_hs_direct_bytes
        << ",\"hs_warmer_active\":" << (hs_warmer_active_ ? "true" : "false")
        << ",\"hs_warmer_completed\":" << (hs_warmer_completed_.load(std::memory_order_acquire) ? "true" : "false")
        << ",\"hs_warmer_experts\":" << hs_warmer_experts_.load(std::memory_order_relaxed)
        << ",\"hs_warmer_bytes\":" << hs_warmer_bytes_.load(std::memory_order_relaxed)
        << ",\"hs_warmer_yields\":" << hs_warmer_yields_.load(std::memory_order_relaxed)
        << ",\"hs_warmer_ms\":" << (static_cast<double>(hs_warmer_ns_.load(std::memory_order_acquire)) / 1.0e6)
        << ",\"bypass_ring_bytes\":" << stats_.bypass_ring_bytes
        << ",\"bypass_ring_slots\":" << stats_.bypass_ring_slots
        << ",\"capacity_residency_ratio\":" << cap_res
        << ",\"occupied_residency_ratio\":" << occ_res
        << ",\"p0_nvme_p50_ms\":" << p0_p50
        << ",\"p0_nvme_p95_ms\":" << p0_p95
        << ",\"io_threads\":" << stats_.io_threads
        << ",\"cold_cpu_threads\":" << stats_.cold_cpu_threads
        << ",\"requests\":" << stats_.requests
        << ",\"vram_hits\":" << stats_.vram_hits
        << ",\"vram_hit_bytes\":" << stats_.vram_hit_bytes
        << ",\"vram_evictions\":" << stats_.vram_evictions
        << ",\"vram_promotions\":" << stats_.vram_promotions
        << ",\"vram_promo_blocked_cooldown\":" << stats_.vram_promo_blocked_cooldown
        << ",\"vram_promo_blocked_hysteresis\":" << stats_.vram_promo_blocked_hysteresis
        << ",\"vram_grace_overrides\":" << stats_.vram_grace_overrides
        << ",\"hs_demoted_to_cold\":" << stats_.hs_demoted_to_cold
        << ",\"hs_promoted_to_warm\":" << stats_.hs_promoted_to_warm
        << ",\"host_hs_hits\":" << stats_.host_hs_hits
        << ",\"nvme_reads\":" << stats_.nvme_reads
        << ",\"nvme_blocks_read\":" << stats_.nvme_blocks_read
        << ",\"nvme_bytes\":" << stats_.nvme_bytes
        << ",\"nvme_coalesced_reads\":" << stats_.nvme_coalesced_reads
        << ",\"nvme_coalesced_blocks\":" << stats_.nvme_coalesced_blocks
        << ",\"nvme_uring_submits\":" << stats_.nvme_uring_submits
        << ",\"nvme_uring_reqs\":" << stats_.nvme_uring_reqs
        << ",\"direct_io_mode\":\"" << io_direct_mode_name(direct_io_mode_) << "\""
        << ",\"prefill_direct_reads\":" << prefill_direct_reads_.load(std::memory_order_relaxed)
        << ",\"prefill_direct_bytes\":" << prefill_direct_bytes_.load(std::memory_order_relaxed)
        << ",\"prefill_buffered_reads\":" << prefill_buffered_reads_.load(std::memory_order_relaxed)
        << ",\"prefill_buffered_bytes\":" << prefill_buffered_bytes_.load(std::memory_order_relaxed)
        << ",\"decode_direct_reads\":" << decode_direct_reads_.load(std::memory_order_relaxed)
        << ",\"decode_direct_bytes\":" << decode_direct_bytes_.load(std::memory_order_relaxed)
        << ",\"decode_buffered_reads\":" << decode_buffered_reads_.load(std::memory_order_relaxed)
        << ",\"decode_buffered_bytes\":" << decode_buffered_bytes_.load(std::memory_order_relaxed)
        << ",\"other_direct_reads\":" << other_direct_reads_.load(std::memory_order_relaxed)
        << ",\"other_direct_bytes\":" << other_direct_bytes_.load(std::memory_order_relaxed)
        << ",\"other_buffered_reads\":" << other_buffered_reads_.load(std::memory_order_relaxed)
        << ",\"other_buffered_bytes\":" << other_buffered_bytes_.load(std::memory_order_relaxed)
        << ",\"h2d_bytes\":" << stats_.h2d_bytes
        << ",\"cold_cpu_experts\":" << stats_.cold_cpu_experts
        << ",\"cold_cpu_ns\":" << stats_.cold_cpu_ns
        << ",\"copy_callbacks\":" << stats_.copy_callbacks
        << ",\"sync_wait_ns\":" << stats_.sync_wait_ns
        << ",\"copy_ns\":" << stats_.copy_ns
        << ",\"prepare_prefill_ns\":" << stats_.prepare_prefill_ns
        << ",\"prepare_prefill_groups\":" << stats_.prepare_prefill_groups
        << ",\"prepare_decode_ns\":" << stats_.prepare_decode_ns
        << ",\"prepare_decode_groups\":" << stats_.prepare_decode_groups
        << ",\"pf_launched\":" << stats_.pf_launched
        << ",\"pf_completed\":" << stats_.pf_completed
        << ",\"pf_hits\":" << stats_.pf_hits
        << ",\"pf_consumed\":" << stats_.pf_consumed
        << ",\"pf_wasted_bytes\":" << stats_.pf_wasted_bytes
        << ",\"pf_gate_paused\":" << stats_.pf_gate_paused
        << ",\"decode_layer_steps\":" << stats_.decode_layer_steps
        << ",\"decode_layer_full_vram_hits\":" << stats_.decode_layer_full_vram_hits
        << ",\"decode_layer_full_vram_hit_rate\":"
        << (stats_.decode_layer_steps > 0
                ? static_cast<double>(stats_.decode_layer_full_vram_hits) /
                      static_cast<double>(stats_.decode_layer_steps)
                : 0.0)
        << ",\"decode_layer_zero_h2d\":" << stats_.decode_layer_zero_h2d
        << ",\"decode_layer_zero_nvme\":" << stats_.decode_layer_zero_nvme
        << ",\"decode_vram_miss_hist\":[";
    for (std::size_t b = 0; b < stats_.decode_vram_miss_hist.size(); ++b) {
        if (b) oss << ',';
        oss << stats_.decode_vram_miss_hist[b];
    }
    oss << "]";
    if (stats_.stage_trace_enabled) {
        auto emit_stage = [&](const char * label, const HeteroStageTraceBuckets & bk) {
            oss << ",\"" << label << "\":{"
                << "\"callbacks\":" << bk.callbacks
                << ",\"inter_callback_ns\":" << bk.inter_callback_ns
                << ",\"first_layer_gap_ns\":" << bk.first_layer_gap_ns
                << ",\"sync_wait_ns\":" << bk.sync_wait_ns
                << ",\"plan_ns\":" << bk.plan_ns
                << ",\"cold_prep_ns\":" << bk.cold_prep_ns
                << ",\"cold_prep_async_ns\":" << bk.cold_prep_async_ns
                << ",\"demand_hs_only_ns\":" << bk.demand_hs_only_ns
                << ",\"demand_nvme_wave_ns\":" << bk.demand_nvme_wave_ns
                << ",\"h2d_submit_ns\":" << bk.h2d_submit_ns
                << ",\"verify_ns\":" << bk.verify_ns
                << ",\"slotmap_upload_ns\":" << bk.slotmap_upload_ns
                << ",\"cold_cpu_exec_ns\":" << bk.cold_cpu_exec_ns
                << "}";
        };
        oss << ",\"stage_trace\":{\"enabled\":true";
        emit_stage("prefill", stats_.stage_prefill);
        emit_stage("decode", stats_.stage_decode);
        oss << "}";
    }
    if (ss_prefetch_controller_) {
        oss << ",\"ss_prefetch\":" << ss_prefetch_controller_->summary_json();
    } else if (ss_prefetch_disabled_by_gate_) {
        oss << ",\"ss_prefetch\":{\"enabled\":false,\"ss_pf_policy\":\"disabled\",\"ss_pf_target\":\"none\","
            << "\"ss_pf_io_backend\":\"none\",\"ss_pf_gate_final_active\":false}";
    }
    oss << "},\"layer_decode_stats\":[";
    bool first_ls = true;
    for (std::size_t il = 0; il < layer_decode_stats_.size(); ++il) {
        if (!source_->is_moe_layer(il)) {
            continue;
        }
        const auto & ls = layer_decode_stats_[il];
        const bool is_res = il < phys_is_resident_.size() && phys_is_resident_[il];
        if (!first_ls) oss << ',';
        first_ls = false;
        oss << "{\"layer\":" << il
            << ",\"resident\":" << (is_res ? "true" : "false")
            << ",\"steps\":" << ls.steps
            << ",\"requests\":" << ls.requests
            << ",\"vram_hits\":" << ls.vram_hits
            << ",\"full_vram_hits\":" << ls.full_vram_hits
            << ",\"zero_h2d\":" << ls.zero_h2d
            << ",\"zero_nvme\":" << ls.zero_nvme
            << ",\"hs_hits\":" << ls.hs_hits
            << ",\"nvme_reads\":" << ls.nvme_reads
            << ",\"cold_cpu_experts\":" << ls.cold_cpu_experts
            << "}";
    }
    oss << "],\"devices\":[";

    double min_hit = 1.0, max_hit = 0.0;
    double min_evict = 1.0, max_evict = 0.0;
    double min_cold = 1.0, max_cold = 0.0;
    std::size_t active_gpus = 0;

    for (std::size_t d = 0; d < devices_.size(); ++d) {
        if (d) oss << ',';
        const auto & ds = devices_[d];
        const auto & st = ds.dev_stats;
        const double hit_rate = st.requests > 0
            ? static_cast<double>(st.vram_hits) / static_cast<double>(st.requests) : 0.0;
        const double evict_rate = st.requests > 0
            ? static_cast<double>(st.vram_evictions) / static_cast<double>(st.requests) : 0.0;
        const double cold_rate = st.requests > 0
            ? static_cast<double>(st.cold_cpu_experts) / static_cast<double>(st.requests) : 0.0;

        // Compute low-frequency / empty slot fraction for multi-GPU skew assessment.
        std::size_t total_slots_d = 0;
        std::size_t low_freq_or_empty_d = 0;
        for (const auto & cs : ds.classes) {
            total_slots_d += cs.slots;
            for (std::size_t s = 0; s < cs.slots; ++s) {
                const auto & ent = cs.entries[s];
                if (!ent.occupied || expert_freq_[ent.layer][ent.expert] <= 4) {
                    ++low_freq_or_empty_d;
                }
            }
        }
        const double low_freq_ratio = total_slots_d > 0
            ? static_cast<double>(low_freq_or_empty_d) / static_cast<double>(total_slots_d) : 0.0;

        if (st.requests > 0) {
            min_hit = std::min(min_hit, hit_rate);
            max_hit = std::max(max_hit, hit_rate);
            min_evict = std::min(min_evict, evict_rate);
            max_evict = std::max(max_evict, evict_rate);
            min_cold = std::min(min_cold, cold_rate);
            max_cold = std::max(max_cold, cold_rate);
            ++active_gpus;
        }

        oss << "{\"device_index\":" << st.device_index
            << ",\"backend\":\"" << st.backend_name << "\""
            << ",\"device\":\"" << st.device_name << "\""
            << ",\"topology\":\"" << device_topology_name(st.topology) << "\""
            << ",\"vram_policy\":\"" << vram_policy_name(st.vram_policy) << "\""
            << ",\"cold_cpu_active\":" << (st.cold_cpu_active ? "true" : "false")
            << ",\"owned_layers\":" << st.owned_layers
            << ",\"resident_layers\":" << st.resident_layers
            << ",\"paged_layers\":" << st.paged_layers
            << ",\"model_non_expert_bytes\":" << st.model_non_expert_bytes
            << ",\"kv_and_ssm_bytes\":" << st.kv_and_ssm_bytes
            << ",\"compute_workspace_bytes\":" << st.compute_workspace_bytes
            << ",\"driver_misc_reserve_bytes\":" << st.driver_misc_reserve_bytes
            << ",\"vram_budget_bytes\":" << st.vram_budget_bytes
            << ",\"vram_allocated_bytes\":" << st.vram_allocated_bytes
            << ",\"resident_vram_bytes\":" << st.resident_vram_bytes
            << ",\"paged_vram_bytes\":" << st.paged_vram_bytes
            << ",\"vram_chunks\":" << st.vram_chunks
            << ",\"vram_slots\":" << st.vram_slots
            << ",\"vram_residency_ratio\":" << st.vram_residency_ratio
            << ",\"requests\":" << st.requests
            << ",\"vram_hits\":" << st.vram_hits
            << ",\"vram_hit_rate\":" << hit_rate
            << ",\"vram_evictions\":" << st.vram_evictions
            << ",\"vram_evict_rate\":" << evict_rate
            << ",\"vram_promotions\":" << st.vram_promotions
            << ",\"cold_cpu_experts\":" << st.cold_cpu_experts
            << ",\"cold_cpu_rate\":" << cold_rate
            << ",\"cold_cpu_ns\":" << st.cold_cpu_ns
            << ",\"low_freq_slot_ratio\":" << low_freq_ratio
            << ",\"h2d_bytes\":" << st.h2d_bytes
            << ",\"copy_ns\":" << st.copy_ns
            << ",\"sync_wait_ns\":" << st.sync_wait_ns
            << "}";
    }
    if (active_gpus == 0) {
        min_hit = max_hit = min_evict = max_evict = min_cold = max_cold = 0.0;
    }
    oss << "],\"multi_gpu_skew\":{\"active_gpus\":" << active_gpus
        << ",\"vram_hit_rate_min\":" << min_hit
        << ",\"vram_hit_rate_max\":" << max_hit
        << ",\"vram_hit_rate_skew\":" << (max_hit - min_hit)
        << ",\"vram_evict_rate_min\":" << min_evict
        << ",\"vram_evict_rate_max\":" << max_evict
        << ",\"vram_evict_rate_skew\":" << (max_evict - min_evict)
        << ",\"cold_cpu_rate_min\":" << min_cold
        << ",\"cold_cpu_rate_max\":" << max_cold
        << ",\"cold_cpu_rate_skew\":" << (max_cold - min_cold)
        << "}}";
    return oss.str();
}

} // namespace ppr
