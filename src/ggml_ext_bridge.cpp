#include "ppr/ggml_ext_bridge.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#if PPR_GGML_EXT_HIP_ASYNC_H2D || PPR_GGML_EXT_CUDA_ASYNC_H2D || PPR_GGML_EXT_HIP_KV_QUANT_WARM || PPR_GGML_EXT_CUDA_KV_QUANT_WARM || PPR_GGML_EXT_HIP_FATTN_KV_ROWS || PPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK || PPR_GGML_EXT_HIP_RDNA3_MMVQ
#include "ggml-cuda.h"
#endif
#if PPR_GGML_EXT_VULKAN_ASYNC_H2D || PPR_GGML_EXT_VULKAN_ADRENO_Q4K || PPR_GGML_EXT_VULKAN_INKLING2_FUSION || PPR_GGML_EXT_VULKAN_KV_QUANT_WARM || PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH
#include "ggml-vulkan.h"
#endif
#if PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH
#include "ggml-vulkan-ppr-mmid.h"
#endif
#if PPR_GGML_EXT_METAL_TOP_K_ROWS
#include "ggml-metal.h"
#endif

#if defined(__APPLE__) && (defined(__arm64__) || defined(__aarch64__))
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif

// Compile-time fail-fast contract checks:
// Enabling any PPR_GGML_EXT_* flag against an unpatched ggml/ tree must fail compilation immediately.
#if PPR_GGML_EXT_COMMON_SCHED
#if !defined(GGML_PPR_EXT_COMMON_SCHED_ABI) || (GGML_PPR_EXT_COMMON_SCHED_ABI < 1)
#error "PPR_GGML_EXT_COMMON_SCHED=ON requires ABI >= 1 ggml-ext/common/sched-hooks.patch applied to ggml/"
#endif
#endif

#if PPR_GGML_EXT_HIP_ASYNC_H2D
#if !defined(GGML_PPR_EXT_HIP_ASYNC_H2D_ABI) || (GGML_PPR_EXT_HIP_ASYNC_H2D_ABI < 2)
#error "PPR_GGML_EXT_HIP_ASYNC_H2D=ON requires ABI >= 2 ggml-ext/backends/hip/sched-async-h2d.patch applied to ggml/"
#endif
#endif

#if PPR_GGML_EXT_CUDA_ASYNC_H2D
#if !defined(GGML_PPR_EXT_CUDA_ASYNC_H2D_ABI) || (GGML_PPR_EXT_CUDA_ASYNC_H2D_ABI < 2)
#error "PPR_GGML_EXT_CUDA_ASYNC_H2D=ON requires ABI >= 2 ggml-ext/backends/cuda/sched-async-h2d.patch applied to ggml/"
#endif
#endif

#if PPR_GGML_EXT_VULKAN_ASYNC_H2D
#if !defined(GGML_PPR_EXT_VULKAN_ASYNC_H2D_ABI) || (GGML_PPR_EXT_VULKAN_ASYNC_H2D_ABI < 2)
#error "PPR_GGML_EXT_VULKAN_ASYNC_H2D=ON requires ABI >= 2 ggml-ext/backends/vulkan/sched-async-h2d.patch applied to ggml/"
#endif
#endif

#if PPR_GGML_EXT_VULKAN_ADRENO_Q4K
#if !defined(GGML_PPR_EXT_VULKAN_ADRENO_Q4K_ABI) || (GGML_PPR_EXT_VULKAN_ADRENO_Q4K_ABI < 2)
#error "PPR_GGML_EXT_VULKAN_ADRENO_Q4K=ON requires ABI >= 2 ggml-ext/backends/vulkan/adreno-q4k.patch applied to ggml/"
#endif
#endif

#if PPR_GGML_EXT_VULKAN_INKLING2_FUSION
#if !defined(GGML_PPR_EXT_VULKAN_INKLING2_FUSION_ABI) || (GGML_PPR_EXT_VULKAN_INKLING2_FUSION_ABI < 2)
#error "PPR_GGML_EXT_VULKAN_INKLING2_FUSION=ON requires ABI >= 2 ggml-ext/backends/vulkan/inkling2-fusion.patch applied to ggml/"
#endif
#endif

#if PPR_GGML_EXT_VULKAN_KV_QUANT_WARM
#if !defined(GGML_PPR_EXT_VULKAN_KV_QUANT_WARM_ABI) || (GGML_PPR_EXT_VULKAN_KV_QUANT_WARM_ABI < 1)
#error "PPR_GGML_EXT_VULKAN_KV_QUANT_WARM=ON requires ABI >= 1 ggml-ext/backends/vulkan/kv-quant-warm.patch applied to ggml/"
#endif
#endif

#if PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH
#if !defined(GGML_PPR_EXT_VULKAN_MMID_SMALL_BATCH_ABI) || (GGML_PPR_EXT_VULKAN_MMID_SMALL_BATCH_ABI < 2)
#error "PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH=ON requires ABI >= 2 ggml-ext/backends/vulkan/mmid-small-batch.patch applied to ggml/"
#endif
#endif

#if PPR_GGML_EXT_HIP_KV_QUANT_WARM
#if !defined(GGML_PPR_EXT_HIP_KV_QUANT_WARM_ABI) || (GGML_PPR_EXT_HIP_KV_QUANT_WARM_ABI < 2)
#error "PPR_GGML_EXT_HIP_KV_QUANT_WARM=ON requires ABI >= 2 ggml-ext/backends/hip/kv-quant-warm.patch applied to ggml/"
#endif
#endif

#if PPR_GGML_EXT_CUDA_KV_QUANT_WARM
#if !defined(GGML_PPR_EXT_CUDA_KV_QUANT_WARM_ABI) || (GGML_PPR_EXT_CUDA_KV_QUANT_WARM_ABI < 2)
#error "PPR_GGML_EXT_CUDA_KV_QUANT_WARM=ON requires ABI >= 2 ggml-ext/backends/cuda/kv-quant-warm.patch applied to ggml/"
#endif
#endif

#if PPR_GGML_EXT_HIP_FATTN_KV_ROWS
#if !defined(GGML_PPR_EXT_HIP_FATTN_KV_ROWS_ABI) || (GGML_PPR_EXT_HIP_FATTN_KV_ROWS_ABI < 1)
#error "PPR_GGML_EXT_HIP_FATTN_KV_ROWS=ON requires ABI >= 1 ggml-ext/backends/hip/fattn-kv-rows.patch applied to ggml/"
#endif
#endif

#if PPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK
#if !defined(GGML_PPR_EXT_HIP_FATTN_BIAS_SCAN_MASK_ABI) || (GGML_PPR_EXT_HIP_FATTN_BIAS_SCAN_MASK_ABI < 1)
#error "PPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK=ON requires ABI >= 1 ggml-ext/backends/hip/fattn-bias-scan-mask.patch applied to ggml/"
#endif
#endif

#if PPR_GGML_EXT_HIP_RDNA3_MMVQ
#if !defined(GGML_PPR_EXT_HIP_RDNA3_MMVQ_ABI) || (GGML_PPR_EXT_HIP_RDNA3_MMVQ_ABI < 2)
#error "PPR_GGML_EXT_HIP_RDNA3_MMVQ=ON requires ABI >= 2 ggml-ext/backends/hip/rdna3-mmvq.patch applied to ggml/"
#endif
#endif

#if PPR_GGML_EXT_METAL_TOP_K_ROWS
#if !defined(GGML_PPR_EXT_METAL_TOP_K_ROWS_ABI) || (GGML_PPR_EXT_METAL_TOP_K_ROWS_ABI < 1)
#error "PPR_GGML_EXT_METAL_TOP_K_ROWS=ON requires ABI >= 1 ggml-ext/backends/metal/top-k-rows.patch applied to ggml/"
#endif
#endif

namespace ppr::ggml_ext {

#if PPR_GGML_EXT_COMMON_SCHED
static_assert(kAbiVersions.common_sched == static_cast<std::uint8_t>(GGML_PPR_EXT_COMMON_SCHED_ABI));
#endif
#if PPR_GGML_EXT_HIP_ASYNC_H2D
static_assert(kAbiVersions.hip_async_h2d == static_cast<std::uint8_t>(GGML_PPR_EXT_HIP_ASYNC_H2D_ABI));
#endif
#if PPR_GGML_EXT_CUDA_ASYNC_H2D
static_assert(kAbiVersions.cuda_async_h2d == static_cast<std::uint8_t>(GGML_PPR_EXT_CUDA_ASYNC_H2D_ABI));
#endif
#if PPR_GGML_EXT_VULKAN_ASYNC_H2D
static_assert(kAbiVersions.vulkan_async_h2d == static_cast<std::uint8_t>(GGML_PPR_EXT_VULKAN_ASYNC_H2D_ABI));
#endif
#if PPR_GGML_EXT_VULKAN_ADRENO_Q4K
static_assert(kAbiVersions.vulkan_adreno_q4k == static_cast<std::uint8_t>(GGML_PPR_EXT_VULKAN_ADRENO_Q4K_ABI));
#endif
#if PPR_GGML_EXT_VULKAN_INKLING2_FUSION
static_assert(kAbiVersions.vulkan_inkling2_fusion == static_cast<std::uint8_t>(GGML_PPR_EXT_VULKAN_INKLING2_FUSION_ABI));
#endif
#if PPR_GGML_EXT_VULKAN_KV_QUANT_WARM
static_assert(kAbiVersions.vulkan_kv_quant_warm == static_cast<std::uint8_t>(GGML_PPR_EXT_VULKAN_KV_QUANT_WARM_ABI));
#endif
#if PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH
static_assert(kAbiVersions.vulkan_mmid_small_batch == static_cast<std::uint8_t>(GGML_PPR_EXT_VULKAN_MMID_SMALL_BATCH_ABI));
#endif
#if PPR_GGML_EXT_HIP_KV_QUANT_WARM
static_assert(kAbiVersions.hip_kv_quant_warm == static_cast<std::uint8_t>(GGML_PPR_EXT_HIP_KV_QUANT_WARM_ABI));
#endif
#if PPR_GGML_EXT_CUDA_KV_QUANT_WARM
static_assert(kAbiVersions.cuda_kv_quant_warm == static_cast<std::uint8_t>(GGML_PPR_EXT_CUDA_KV_QUANT_WARM_ABI));
#endif
#if PPR_GGML_EXT_HIP_FATTN_KV_ROWS
static_assert(kAbiVersions.hip_fattn_kv_rows == static_cast<std::uint8_t>(GGML_PPR_EXT_HIP_FATTN_KV_ROWS_ABI));
#endif
#if PPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK
static_assert(kAbiVersions.hip_fattn_bias_scan_mask == static_cast<std::uint8_t>(GGML_PPR_EXT_HIP_FATTN_BIAS_SCAN_MASK_ABI));
#endif
#if PPR_GGML_EXT_HIP_RDNA3_MMVQ
static_assert(kAbiVersions.hip_rdna3_mmvq == static_cast<std::uint8_t>(GGML_PPR_EXT_HIP_RDNA3_MMVQ_ABI));
#endif
#if PPR_GGML_EXT_METAL_TOP_K_ROWS
static_assert(kAbiVersions.metal_top_k_rows == static_cast<std::uint8_t>(GGML_PPR_EXT_METAL_TOP_K_ROWS_ABI));
#endif

const char * profile_name() noexcept {
    if constexpr (!kCaps.any_enabled()) {
        return "core-0diff";
    } else {
        static const std::string kProfile = [] {
            std::string s;
            auto append = [&](const char * tag) {
                if (!s.empty()) {
                    s.push_back(',');
                }
                s.append(tag);
            };
            if (kCaps.common_sched) append("common:sched");
            if (kCaps.hip_async_h2d) append("hip:async_h2d");
            if (kCaps.cuda_async_h2d) append("cuda:async_h2d");
            if (kCaps.vulkan_async_h2d) append("vulkan:async_h2d");
            if (kCaps.vulkan_adreno_q4k) append("vulkan:adreno_q4k");
            if (kCaps.vulkan_inkling2_fusion) append("vulkan:inkling2_fusion");
            if (kCaps.vulkan_kv_quant_warm) append("vulkan:kv_quant_warm");
            if (kCaps.vulkan_mmid_small_batch) append("vulkan:mmid_small_batch");
            if (kCaps.hip_kv_quant_warm) append("hip:kv_quant_warm");
            if (kCaps.cuda_kv_quant_warm) append("cuda:kv_quant_warm");
            if (kCaps.hip_fattn_kv_rows) append("hip:fattn_kv_rows");
            if (kCaps.hip_fattn_bias_scan_mask) append("hip:fattn_bias_scan_mask");
            if (kCaps.hip_rdna3_mmvq) append("hip:rdna3_mmvq");
            if (kCaps.metal_top_k_rows) append("metal:top_k_rows");
            return s;
        }();
        return kProfile.c_str();
    }
}

ggml_tensor * SchedBridge::build_cold_custom_op(ggml_context * ctx,
                                                ggml_tensor * cur_2d,
                                                ggml_tensor * slots_2d,
                                                std::size_t phys_layer,
                                                ggml_custom_op_t callback,
                                                void * userdata) {
    ggml_tensor * args[] = { cur_2d };
    auto * output = ggml_custom_4d(
        ctx, GGML_TYPE_F32, cur_2d->ne[0], slots_2d->ne[0], slots_2d->ne[1], 1,
        args, 1, callback, 1, userdata);
    static_assert(sizeof(output->op_params) - sizeof(std::int32_t) >=
                  sizeof(ggml_custom_op_t) + 2 * sizeof(void *));
    output->op_params[GGML_MAX_OP_PARAMS / sizeof(std::int32_t) - 1] =
        static_cast<std::int32_t>(phys_layer);
    return output;
}

ColdBranchNodes SchedBridge::build_and_merge_cold_branch(ggml_context * ctx,
                                                         ggml_backend_sched_t sched,
                                                         ggml_backend_t backend_cpu,
                                                         ggml_tensor * cur_2d,
                                                         ggml_tensor * slots_2d,
                                                         ggml_tensor * experts,
                                                         std::size_t phys_layer,
                                                         ggml_custom_op_t callback,
                                                         void * userdata,
                                                         ggml_backend_t backend_owner) {
    ColdBranchNodes res;
    res.cold_out = build_cold_custom_op(ctx, cur_2d, slots_2d, phys_layer, callback, userdata);
    ggml_backend_sched_set_tensor_backend(sched, res.cold_out, backend_cpu);
#if PPR_GGML_EXT_COMMON_SCHED
    // In-place merge guarantees merged->data == experts->data so skipping both cold_out
    // and merged leaves the GPU hot-expert output intact with zero extra copy or kernel.
    res.merged = ggml_add_inplace(ctx, experts, res.cold_out);
#else
    res.merged = ggml_add(ctx, experts, res.cold_out);
#endif
    // Multi-GPU safety: cold_out runs on CPU, which causes ggml_backend_sched Pass 2a
    // ("expand gpu down") to reset cur_backend_id = -1. On the last layer of GPU i before
    // GPU i+1, Pass 2b ("expand gpu up") would otherwise assign res.merged to GPU i+1,
    // causing ggml_add_inplace on GPU i+1 to write through experts->data on GPU i (illegal
    // memory access) and forcing an unnecessary cross-GPU copy of experts. Pinning
    // res.merged to the layer's owner GPU keeps the merge strictly same-device.
    if (sched && res.merged && backend_owner && ggml_backend_supports_op(backend_owner, res.merged)) {
        ggml_backend_sched_set_tensor_backend(sched, res.merged, backend_owner);
    }
    return res;
}

void SchedBridge::set_cold_branch_skipped(ggml_backend_sched_t sched,
                                          ggml_tensor * cold_out,
                                          ggml_tensor * merge_add,
                                          bool skip) noexcept {
#if PPR_GGML_EXT_COMMON_SCHED
    if (sched) {
        if (cold_out && cold_out->op == GGML_OP_CUSTOM) {
            ggml_backend_sched_ppr_set_skip_node(sched, cold_out, skip);
        }
        if (merge_add && merge_add->op == GGML_OP_ADD) {
            ggml_backend_sched_ppr_set_skip_node(sched, merge_add, skip);
        }
    }
#else
    (void) sched;
    (void) cold_out;
    (void) merge_add;
    (void) skip;
#endif
}

void SchedBridge::set_node_skipped(ggml_backend_sched_t sched,
                                   const ggml_tensor * node,
                                   bool skip) noexcept {
#if PPR_GGML_EXT_COMMON_SCHED
    if (sched && node) {
        ggml_backend_sched_ppr_set_skip_node(sched, node, skip);
    }
#else
    (void) sched;
    (void) node;
    (void) skip;
#endif
}

void SchedBridge::signal_copy_abort(ggml_backend_sched_t sched) noexcept {
#if PPR_GGML_EXT_COMMON_SCHED
    if (sched) {
        ggml_backend_sched_ppr_set_copy_abort(sched, true);
    }
#else
    (void) sched;
#endif
}

void SchedBridge::query_stats(ggml_backend_sched_t sched,
                              std::uint64_t & skipped_splits,
                              std::uint64_t & skipped_nodes) noexcept {
#if PPR_GGML_EXT_COMMON_SCHED
    if (sched) {
        ggml_backend_sched_ppr_get_stats(sched, &skipped_splits, &skipped_nodes);
        return;
    }
#else
    (void) sched;
#endif
    skipped_splits = 0;
    skipped_nodes = 0;
}

DirectSharedProbeResult TransferBridge::probe_metal_shared_bank(
    const std::array<ggml_tensor *, 3> & banks,
    const std::array<std::size_t, 3> & role_bytes,
    const std::array<std::size_t, 3> & buf_bytes,
    std::size_t guard_slot,
    bool is_metal_uma,
    bool env_enabled) {
    DirectSharedProbeResult result;
#if defined(__APPLE__) && (defined(__arm64__) || defined(__aarch64__))
    if (!is_metal_uma || !env_enabled ||
        std::getenv("GGML_METAL_SHARED_BUFFERS_DISABLE") != nullptr) {
        return result;
    }
    bool all_roles_shared = true;
    std::array<unsigned char *, 3> probed_ptrs{nullptr, nullptr, nullptr};
    for (std::size_t r = 0; r < 3; ++r) {
        if (role_bytes[r] == 0) {
            continue;
        }
        ggml_tensor * t = banks[r];
        const std::size_t bsz = buf_bytes[r];
        if (!t || !t->data || bsz < role_bytes[r]) {
            all_roles_shared = false;
            break;
        }
        const auto addr = reinterpret_cast<std::uintptr_t>(t->data);
        if (addr < (1ULL << 20)) {
            all_roles_shared = false;
            break;
        }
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
        const std::size_t g_off = guard_slot * role_bytes[r];
        if (role_bytes[r] >= sizeof(std::uint64_t)) {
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
        result.enabled = true;
        result.role_ptrs = probed_ptrs;
    }
#else
    (void) banks;
    (void) role_bytes;
    (void) buf_bytes;
    (void) guard_slot;
    (void) is_metal_uma;
    (void) env_enabled;
#endif
    return result;
}

unsigned char * TransferBridge::probe_metal_shared_tensor(
    ggml_tensor * tensor,
    std::size_t nbytes,
    bool is_metal_uma,
    bool env_enabled) {
#if defined(__APPLE__) && (defined(__arm64__) || defined(__aarch64__))
    if (!is_metal_uma || !env_enabled ||
        std::getenv("GGML_METAL_SHARED_BUFFERS_DISABLE") != nullptr ||
        !tensor || !tensor->data || nbytes == 0) {
        return nullptr;
    }
    const auto addr = reinterpret_cast<std::uintptr_t>(tensor->data);
    if (addr < (1ULL << 20)) {
        return nullptr;
    }
    mach_vm_address_t check_addr = static_cast<mach_vm_address_t>(addr);
    const mach_vm_address_t end_addr = check_addr + static_cast<mach_vm_address_t>(nbytes);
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
            return nullptr;
        }
        check_addr = reg_addr + reg_size;
    }
    return static_cast<unsigned char *>(tensor->data);
#else
    (void) tensor;
    (void) nbytes;
    (void) is_metal_uma;
    (void) env_enabled;
    return nullptr;
#endif
}

bool TransferBridge::backend_supports_async_h2d(ggml_backend_t backend) noexcept {
    if (!backend) {
        return false;
    }
#if PPR_GGML_EXT_HIP_ASYNC_H2D || PPR_GGML_EXT_CUDA_ASYNC_H2D
    if (ggml_backend_is_cuda(backend)) {
        return true;
    }
#endif
#if PPR_GGML_EXT_VULKAN_ASYNC_H2D
    if (ggml_backend_is_vk(backend)) {
        return ggml_backend_vk_ppr_has_async_h2d(backend);
    }
#endif
    return false;
}

bool TransferBridge::backend_async_h2d_uses_dynamic_threshold(ggml_backend_t backend) noexcept {
    // v0.6.2 Step 5b: On dGPU Vulkan, dedicated transfer_queue submission + timeline semaphore
    // sync carries fixed RADV cross-queue overhead. Route layers dynamically by miss_bytes /
    // NVMe presence so small Host-RAM misses stay inline on compute_ctx while heavy misses or
    // Disk-Bound NVMe layers overlap on transfer_queue.
    if (!backend) {
        return false;
    }
#if PPR_GGML_EXT_VULKAN_ASYNC_H2D
    if (ggml_backend_is_vk(backend)) {
        return ggml_backend_vk_ppr_has_async_h2d(backend);
    }
#endif
    return false;
}

void TransferBridge::wait_compute_for_h2d(ggml_backend_t backend, bool use_async_h2d) noexcept {
    if (!backend) {
        return;
    }
#if PPR_GGML_EXT_HIP_ASYNC_H2D || PPR_GGML_EXT_CUDA_ASYNC_H2D
    if (use_async_h2d && ggml_backend_is_cuda(backend)) {
        ggml_backend_cuda_ppr_wait_compute_for_h2d(backend);
        return;
    }
#endif
#if PPR_GGML_EXT_VULKAN_ASYNC_H2D
    if (ggml_backend_is_vk(backend)) {
        // Upstream ggml-vulkan may use its dedicated transfer_queue for set_tensor_async even
        // when PPR use_async_h2d==false (e.g. prefill on RADV), so always wait compute before H2D.
        ggml_backend_vk_ppr_wait_compute_for_h2d(backend);
        return;
    }
#endif
    (void) use_async_h2d;
    const char * bname = ggml_backend_name(backend);
    if (bname != nullptr && std::strncmp(bname, "Vulkan", 6) == 0) {
        ggml_backend_synchronize(backend);
    }
}

void TransferBridge::d2d_barrier(ggml_backend_t backend) noexcept {
    if (!backend) {
        return;
    }
#if PPR_GGML_EXT_VULKAN_ASYNC_H2D
    if (ggml_backend_is_vk(backend)) {
        ggml_backend_vk_ppr_d2d_barrier(backend);
        return;
    }
#endif
    const char * bname = ggml_backend_name(backend);
    if (bname != nullptr &&
        (std::strncmp(bname, "Vulkan", 6) == 0 ||
         std::strncmp(bname, "MTL", 3) == 0 ||
         std::strncmp(bname, "Metal", 5) == 0)) {
        // core-0diff Vulkan fallback + Apple Metal UMA:
        // On Vulkan, queue sync guarantees Vulkan §7.1 memory visibility between consecutive
        // vkCmdCopyBuffer calls and subsequent compute dispatches.
        // On Metal UMA, L1->L2 demote uses async MTLBlitCommandEncoder while demand misses
        // write shared L1 via CPU memcpy (PPR_METAL_DIRECT_SHARED / ggml_backend_tensor_set);
        // synchronizing guarantees all L1->L2 blit reads complete before CPU writes overwrite L1.
        ggml_backend_synchronize(backend);
    }
}

void TransferBridge::upload_expert_role(ggml_backend_t backend,
                                        ggml_tensor * bank,
                                        const void * src,
                                        std::size_t offset,
                                        std::size_t nbytes,
                                        bool is_metal_uma,
                                        bool already_in_direct_bank,
                                        bool use_async_h2d) noexcept {
    if (already_in_direct_bank || nbytes == 0) {
        return;
    }
    if (is_metal_uma) {
        ggml_backend_tensor_set(bank, src, offset, nbytes);
    } else {
#if PPR_GGML_EXT_HIP_ASYNC_H2D || PPR_GGML_EXT_CUDA_ASYNC_H2D
        if (use_async_h2d && ggml_backend_is_cuda(backend)) {
            ggml_backend_cuda_ppr_set_tensor_h2d_async(backend, bank, src, offset, nbytes);
            return;
        }
#endif
#if PPR_GGML_EXT_VULKAN_ASYNC_H2D
        if (use_async_h2d && ggml_backend_is_vk(backend)) {
            ggml_backend_vk_ppr_set_tensor_h2d_async(backend, bank, src, offset, nbytes);
            return;
        }
#endif
        (void) use_async_h2d;
        ggml_backend_tensor_set_async(backend, bank, src, offset, nbytes);
    }
}

void TransferBridge::upload_scale_slice(ggml_backend_t backend,
                                        ggml_tensor * scale_bank,
                                        const void * src,
                                        std::size_t offset,
                                        std::size_t nbytes,
                                        bool is_metal_uma,
                                        bool use_async_h2d) noexcept {
    if (nbytes == 0) {
        return;
    }
    if (is_metal_uma) {
        ggml_backend_tensor_set(scale_bank, src, offset, nbytes);
    } else {
#if PPR_GGML_EXT_HIP_ASYNC_H2D || PPR_GGML_EXT_CUDA_ASYNC_H2D
        if (use_async_h2d && ggml_backend_is_cuda(backend)) {
            ggml_backend_cuda_ppr_set_tensor_h2d_async(backend, scale_bank, src, offset, nbytes);
            return;
        }
#endif
#if PPR_GGML_EXT_VULKAN_ASYNC_H2D
        if (use_async_h2d && ggml_backend_is_vk(backend)) {
            ggml_backend_vk_ppr_set_tensor_h2d_async(backend, scale_bank, src, offset, nbytes);
            return;
        }
#endif
        (void) use_async_h2d;
        ggml_backend_tensor_set_async(backend, scale_bank, src, offset, nbytes);
    }
}

void TransferBridge::upload_slot_map(ggml_backend_t backend,
                                     ggml_tensor * dst,
                                     const void * src,
                                     std::size_t nbytes,
                                     bool is_metal_uma) noexcept {
    if (nbytes == 0) {
        return;
    }
    if (is_metal_uma) {
        ggml_backend_tensor_set(dst, src, 0, nbytes);
    } else {
        // Keep tiny slot_map on compute stream (GET_ROWS reads it immediately) while
        // expert weight/scale H2Ds stream on the dedicated async H2D stream.
        ggml_backend_tensor_set_async(backend, dst, src, 0, nbytes);
    }
}

void TransferBridge::fetch_route_and_signal_sync(ggml_backend_t backend,
                                                 const ggml_tensor * sel,
                                                 void * ids_dst,
                                                 std::size_t ids_bytes,
                                                 const ggml_tensor * sig_tensor,
                                                 void * sig_dst,
                                                 std::size_t sig_bytes,
                                                 bool use_compute_only_sync) noexcept {
    // Metal's ggml_metal_get_tensor_async wraps host `data` with newBufferWithBytesNoCopy,
    // which requires 16 KiB page alignment on Apple Silicon and asserts GGML_ASSERT(buf_dst)
    // on standard heap vectors. On Metal UMA, synchronizing the compute queue and reading via
    // ggml_backend_tensor_get is a direct shared-memory memcpy with zero alignment restriction
    // and zero extra MTLBlitCommandEncoder overhead.
    const char * bname = backend ? ggml_backend_name(backend) : nullptr;
    const bool is_metal = (bname != nullptr &&
        (std::strncmp(bname, "MTL", 3) == 0 || std::strncmp(bname, "Metal", 5) == 0));
    if (is_metal) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(sel, ids_dst, 0, ids_bytes);
        if (sig_tensor && sig_dst && sig_bytes > 0) {
            ggml_backend_tensor_get(sig_tensor, sig_dst, 0, sig_bytes);
        }
        return;
    }
#if PPR_GGML_EXT_HIP_ASYNC_H2D || PPR_GGML_EXT_CUDA_ASYNC_H2D
    if (use_compute_only_sync && ggml_backend_is_cuda(backend)) {
        ggml_backend_cuda_ppr_get_tensor_compute_sync(
            backend, sel, ids_dst, 0, ids_bytes,
            sig_tensor, sig_dst, sig_tensor ? sig_bytes : 0);
        return;
    }
#endif
#if PPR_GGML_EXT_VULKAN_ASYNC_H2D
    if (use_compute_only_sync && ggml_backend_is_vk(backend)) {
        ggml_backend_vk_ppr_get_tensor_compute_sync(
            backend, sel, ids_dst, 0, ids_bytes,
            sig_tensor, sig_dst, sig_tensor ? sig_bytes : 0);
        return;
    }
#endif
    (void) use_compute_only_sync;
    ggml_backend_tensor_get_async(backend, sel, ids_dst, 0, ids_bytes);
    if (sig_tensor && sig_dst && sig_bytes > 0) {
        ggml_backend_tensor_get_async(backend, sig_tensor, sig_dst, 0, sig_bytes);
    }
    ggml_backend_synchronize(backend);
}

void TransferBridge::flush_h2d(ggml_backend_t backend, bool use_async_h2d) noexcept {
#if PPR_GGML_EXT_VULKAN_ASYNC_H2D
    if (use_async_h2d && backend && ggml_backend_is_vk(backend)) {
        ggml_backend_vk_ppr_flush_h2d(backend);
        return;
    }
#endif
    (void) backend;
    (void) use_async_h2d;
}

void TransferBridge::sync_transfer_to_compute(ggml_backend_t backend, bool use_async_h2d) noexcept {
#if PPR_GGML_EXT_HIP_ASYNC_H2D || PPR_GGML_EXT_CUDA_ASYNC_H2D
    if (use_async_h2d && ggml_backend_is_cuda(backend)) {
        ggml_backend_cuda_ppr_sync_h2d_to_compute(backend);
        return;
    }
#endif
#if PPR_GGML_EXT_VULKAN_ASYNC_H2D
    if (use_async_h2d && ggml_backend_is_vk(backend)) {
        ggml_backend_vk_ppr_sync_h2d_to_compute(backend);
        return;
    }
#endif
    (void) backend;
    (void) use_async_h2d;
}

void TransferBridge::sync_backend(ggml_backend_t backend) noexcept {
    if (backend) {
        ggml_backend_synchronize(backend);
    }
}

void TransferBridge::device_event_timing_begin(ggml_backend_t backend) noexcept {
#if (PPR_GGML_EXT_HIP_ASYNC_H2D && defined(GGML_PPR_EXT_HIP_ASYNC_H2D_ABI) && (GGML_PPR_EXT_HIP_ASYNC_H2D_ABI >= 3)) || \
    (PPR_GGML_EXT_CUDA_ASYNC_H2D && defined(GGML_PPR_EXT_CUDA_ASYNC_H2D_ABI) && (GGML_PPR_EXT_CUDA_ASYNC_H2D_ABI >= 3))
    if (backend && ggml_backend_is_cuda(backend)) {
        ggml_backend_cuda_ppr_event_timing_begin(backend);
        return;
    }
#endif
    (void) backend;
}

std::uint64_t TransferBridge::device_event_timing_end_ns(ggml_backend_t backend) noexcept {
#if (PPR_GGML_EXT_HIP_ASYNC_H2D && defined(GGML_PPR_EXT_HIP_ASYNC_H2D_ABI) && (GGML_PPR_EXT_HIP_ASYNC_H2D_ABI >= 3)) || \
    (PPR_GGML_EXT_CUDA_ASYNC_H2D && defined(GGML_PPR_EXT_CUDA_ASYNC_H2D_ABI) && (GGML_PPR_EXT_CUDA_ASYNC_H2D_ABI >= 3))
    if (backend && ggml_backend_is_cuda(backend)) {
        return ggml_backend_cuda_ppr_event_timing_end_ns(backend);
    }
#endif
    (void) backend;
    return 0;
}

bool OpBridge::supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) noexcept {
    return ggml_backend_dev_supports_op(dev, op);
}

bool OpBridge::supports_kv_quant_warm(ggml_backend_dev_t dev) noexcept {
#if PPR_GGML_EXT_HIP_KV_QUANT_WARM || PPR_GGML_EXT_CUDA_KV_QUANT_WARM || PPR_GGML_EXT_VULKAN_KV_QUANT_WARM
    if (!dev) {
        return false;
    }
    alignas(16) std::uint8_t mem_buf[4096];
    ggml_init_params params = {
        /* .mem_size   = */ sizeof(mem_buf),
        /* .mem_buffer = */ mem_buf,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        return false;
    }
    ggml_tensor * warm = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, 28, 1);
    ggml_tensor * rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_tensor * args[2] = { warm, rows };
    ggml_tensor * op = ggml_custom_4d(
        ctx, GGML_TYPE_F16, 64, 1, 1, 1,
        args, 2, nullptr, (3 << 16) | 64,
        const_cast<char *>("ppr_ext_kv_quant_warm_gather"));
    const bool ok = (op != nullptr) && ggml_backend_dev_supports_op(dev, op);
    ggml_free(ctx);
    return ok;
#else
    (void) dev;
    return false;
#endif
}

std::uint32_t OpBridge::compiled_tuning_mask(ggml_backend_t backend) noexcept {
    if (!backend) {
        return ppr::kKernelTuneDefaultZero;
    }
    std::uint32_t mask = ppr::kKernelTuneDefaultZero;
#if PPR_GGML_EXT_HIP_RDNA3_MMVQ
    if (ggml_backend_is_cuda(backend)) {
        mask |= ppr::kKernelTuneHipRdna3MmvqMaxBatch | ppr::kKernelTuneHipRdna3MmvqRowsPerBlk;
    }
#endif
#if PPR_GGML_EXT_VULKAN_INKLING2_FUSION
    if (ggml_backend_is_vk(backend)) {
        mask |= ppr::kKernelTuneVkInkling2Fusion;
    }
#endif
#if PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH
    if (ggml_backend_is_vk(backend)) {
        mask |= ppr::kKernelTuneVkMmidSmallBatch;
    }
#endif
    return mask;
}

void OpBridge::bind_backend_tuning(ggml_backend_t backend, std::uint32_t tuning_flags) noexcept {
    if (!backend) {
        return;
    }
#if PPR_GGML_EXT_HIP_RDNA3_MMVQ
    if (ggml_backend_is_cuda(backend)) {
        std::uint32_t hip_flags = 0u;
        if ((tuning_flags & ppr::kKernelTuneHipRdna3MmvqMaxBatch) != 0u) {
            hip_flags |= GGML_PPR_HIP_RDNA3_MMVQ_TUNE_MAX_BATCH;
        }
        if ((tuning_flags & ppr::kKernelTuneHipRdna3MmvqRowsPerBlk) != 0u) {
            hip_flags |= GGML_PPR_HIP_RDNA3_MMVQ_TUNE_ROWS_PER_BLK;
        }
        ggml_backend_cuda_set_ppr_rdna3_mmvq_tuning(backend, hip_flags);
    }
#endif
#if PPR_GGML_EXT_VULKAN_INKLING2_FUSION
    if (ggml_backend_is_vk(backend)) {
        const int mode = ((tuning_flags & ppr::kKernelTuneVkInkling2Fusion) != 0u) ? 1 : 0;
        ggml_backend_vk_set_ppr_inkling2_fusion(backend, mode);
    }
#endif
#if PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH
    if (ggml_backend_is_vk(backend)) {
        const int mode = ((tuning_flags & ppr::kKernelTuneVkMmidSmallBatch) != 0u) ? 1 : 0;
        ggml_backend_vk_set_ppr_mmid_small_batch(backend, mode);
    }
#endif
    (void) tuning_flags;
}

std::uint32_t OpBridge::query_backend_tuning(ggml_backend_t backend) noexcept {
    if (!backend) {
        return ppr::kKernelTuneDefaultZero;
    }
    std::uint32_t out = ppr::kKernelTuneDefaultZero;
#if PPR_GGML_EXT_HIP_RDNA3_MMVQ
    if (ggml_backend_is_cuda(backend)) {
        const std::uint32_t hip_flags = ggml_backend_cuda_get_ppr_rdna3_mmvq_tuning(backend);
        if ((hip_flags & GGML_PPR_HIP_RDNA3_MMVQ_TUNE_MAX_BATCH) != 0u) {
            out |= ppr::kKernelTuneHipRdna3MmvqMaxBatch;
        }
        if ((hip_flags & GGML_PPR_HIP_RDNA3_MMVQ_TUNE_ROWS_PER_BLK) != 0u) {
            out |= ppr::kKernelTuneHipRdna3MmvqRowsPerBlk;
        }
    }
#endif
#if PPR_GGML_EXT_VULKAN_INKLING2_FUSION
    if (ggml_backend_is_vk(backend)) {
        if (ggml_backend_vk_get_ppr_inkling2_fusion(backend) > 0) {
            out |= ppr::kKernelTuneVkInkling2Fusion;
        }
    }
#endif
#if PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH
    if (ggml_backend_is_vk(backend)) {
        if (ggml_backend_vk_get_ppr_mmid_small_batch(backend) > 0) {
            out |= ppr::kKernelTuneVkMmidSmallBatch;
        }
    }
#endif
    return out;
}

} // namespace ppr::ggml_ext
