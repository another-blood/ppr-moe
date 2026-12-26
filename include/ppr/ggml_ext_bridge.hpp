#pragma once

#include "ggml-backend.h"
#include "ggml.h"
#include "ppr/instance_dispatch.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

// Compile-time ggml extension capability flags (injected by CMake; all default to 0 = core 0 ggml/ diff).
// Classification:
//   Primary axis (scope):    common vs per-backend
//   Secondary axis (role):   sched_mem (scheduling & memory management) vs ops (backend kernels)
//   Policy invariant:        common extensions are strictly limited to sched_mem; adding generic
//                            enum ggml_op entries in common ggml.h is forbidden.
#ifndef PPR_GGML_EXT_COMMON_SCHED
#define PPR_GGML_EXT_COMMON_SCHED 0
#endif
#ifndef PPR_GGML_EXT_HIP_ASYNC_H2D
#define PPR_GGML_EXT_HIP_ASYNC_H2D 0
#endif
#ifndef PPR_GGML_EXT_CUDA_ASYNC_H2D
#define PPR_GGML_EXT_CUDA_ASYNC_H2D 0
#endif
#ifndef PPR_GGML_EXT_VULKAN_ASYNC_H2D
#define PPR_GGML_EXT_VULKAN_ASYNC_H2D 0
#endif
#ifndef PPR_GGML_EXT_VULKAN_ADRENO_Q4K
#define PPR_GGML_EXT_VULKAN_ADRENO_Q4K 0
#endif
#ifndef PPR_GGML_EXT_VULKAN_INKLING2_FUSION
#define PPR_GGML_EXT_VULKAN_INKLING2_FUSION 0
#endif
#ifndef PPR_GGML_EXT_VULKAN_KV_QUANT_WARM
#define PPR_GGML_EXT_VULKAN_KV_QUANT_WARM 0
#endif
#ifndef PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH
#define PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH 0
#endif
#ifndef PPR_GGML_EXT_HIP_KV_QUANT_WARM
#define PPR_GGML_EXT_HIP_KV_QUANT_WARM 0
#endif
#ifndef PPR_GGML_EXT_CUDA_KV_QUANT_WARM
#define PPR_GGML_EXT_CUDA_KV_QUANT_WARM 0
#endif
#ifndef PPR_GGML_EXT_HIP_FATTN_KV_ROWS
#define PPR_GGML_EXT_HIP_FATTN_KV_ROWS 0
#endif
#ifndef PPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK
#define PPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK 0
#endif
#ifndef PPR_GGML_EXT_HIP_RDNA3_MMVQ
#define PPR_GGML_EXT_HIP_RDNA3_MMVQ 0
#endif
#ifndef PPR_GGML_EXT_METAL_TOP_K_ROWS
#define PPR_GGML_EXT_METAL_TOP_K_ROWS 0
#endif

// Conditionally include backend headers when corresponding compile-time extensions are enabled
// so ABI macros are verified directly against real headers (zero hardcoded fallback versions).
#if PPR_GGML_EXT_HIP_ASYNC_H2D || PPR_GGML_EXT_CUDA_ASYNC_H2D || \
    PPR_GGML_EXT_HIP_KV_QUANT_WARM || PPR_GGML_EXT_CUDA_KV_QUANT_WARM || \
    PPR_GGML_EXT_HIP_FATTN_KV_ROWS || PPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK || \
    PPR_GGML_EXT_HIP_RDNA3_MMVQ
#include "ggml-cuda.h"
#endif
#if PPR_GGML_EXT_VULKAN_ASYNC_H2D || PPR_GGML_EXT_VULKAN_ADRENO_Q4K || \
    PPR_GGML_EXT_VULKAN_INKLING2_FUSION || PPR_GGML_EXT_VULKAN_KV_QUANT_WARM || \
    PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH
#include "ggml-vulkan.h"
#endif
#if PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH
#include "ggml-vulkan-ppr-mmid.h"
#endif
#if PPR_GGML_EXT_METAL_TOP_K_ROWS
#include "ggml-metal.h"
#endif

// Compile-time fail-fast ABI contract checks (and lossless uint8_t bounds check).
#if PPR_GGML_EXT_COMMON_SCHED
#if !defined(GGML_PPR_EXT_COMMON_SCHED_ABI) || (GGML_PPR_EXT_COMMON_SCHED_ABI < 1) || (GGML_PPR_EXT_COMMON_SCHED_ABI > 255)
#error "PPR_GGML_EXT_COMMON_SCHED=ON requires ABI in [1, 255] from ggml-ext/common/sched-hooks.patch"
#endif
#define PPR_GGML_EXT_COMMON_SCHED_ABI_VAL GGML_PPR_EXT_COMMON_SCHED_ABI
#else
#define PPR_GGML_EXT_COMMON_SCHED_ABI_VAL 0
#endif

#if PPR_GGML_EXT_HIP_ASYNC_H2D
#if !defined(GGML_PPR_EXT_HIP_ASYNC_H2D_ABI) || (GGML_PPR_EXT_HIP_ASYNC_H2D_ABI < 2) || (GGML_PPR_EXT_HIP_ASYNC_H2D_ABI > 255)
#error "PPR_GGML_EXT_HIP_ASYNC_H2D=ON requires ABI in [2, 255] from ggml-ext/backends/hip/sched-async-h2d.patch"
#endif
#define PPR_GGML_EXT_HIP_ASYNC_H2D_ABI_VAL GGML_PPR_EXT_HIP_ASYNC_H2D_ABI
#else
#define PPR_GGML_EXT_HIP_ASYNC_H2D_ABI_VAL 0
#endif

#if PPR_GGML_EXT_CUDA_ASYNC_H2D
#if !defined(GGML_PPR_EXT_CUDA_ASYNC_H2D_ABI) || (GGML_PPR_EXT_CUDA_ASYNC_H2D_ABI < 2) || (GGML_PPR_EXT_CUDA_ASYNC_H2D_ABI > 255)
#error "PPR_GGML_EXT_CUDA_ASYNC_H2D=ON requires ABI in [2, 255] from ggml-ext/backends/cuda/sched-async-h2d.patch"
#endif
#define PPR_GGML_EXT_CUDA_ASYNC_H2D_ABI_VAL GGML_PPR_EXT_CUDA_ASYNC_H2D_ABI
#else
#define PPR_GGML_EXT_CUDA_ASYNC_H2D_ABI_VAL 0
#endif

#if PPR_GGML_EXT_VULKAN_ASYNC_H2D
#if !defined(GGML_PPR_EXT_VULKAN_ASYNC_H2D_ABI) || (GGML_PPR_EXT_VULKAN_ASYNC_H2D_ABI < 2) || (GGML_PPR_EXT_VULKAN_ASYNC_H2D_ABI > 255)
#error "PPR_GGML_EXT_VULKAN_ASYNC_H2D=ON requires ABI in [2, 255] from ggml-ext/backends/vulkan/sched-async-h2d.patch"
#endif
#define PPR_GGML_EXT_VULKAN_ASYNC_H2D_ABI_VAL GGML_PPR_EXT_VULKAN_ASYNC_H2D_ABI
#else
#define PPR_GGML_EXT_VULKAN_ASYNC_H2D_ABI_VAL 0
#endif

#if PPR_GGML_EXT_VULKAN_ADRENO_Q4K
#if !defined(GGML_PPR_EXT_VULKAN_ADRENO_Q4K_ABI) || (GGML_PPR_EXT_VULKAN_ADRENO_Q4K_ABI < 2) || (GGML_PPR_EXT_VULKAN_ADRENO_Q4K_ABI > 255)
#error "PPR_GGML_EXT_VULKAN_ADRENO_Q4K=ON requires ABI in [2, 255] from ggml-ext/backends/vulkan/adreno-q4k.patch"
#endif
#define PPR_GGML_EXT_VULKAN_ADRENO_Q4K_ABI_VAL GGML_PPR_EXT_VULKAN_ADRENO_Q4K_ABI
#else
#define PPR_GGML_EXT_VULKAN_ADRENO_Q4K_ABI_VAL 0
#endif

#if PPR_GGML_EXT_VULKAN_INKLING2_FUSION
#if !defined(GGML_PPR_EXT_VULKAN_INKLING2_FUSION_ABI) || (GGML_PPR_EXT_VULKAN_INKLING2_FUSION_ABI < 2) || (GGML_PPR_EXT_VULKAN_INKLING2_FUSION_ABI > 255)
#error "PPR_GGML_EXT_VULKAN_INKLING2_FUSION=ON requires ABI in [2, 255] from ggml-ext/backends/vulkan/inkling2-fusion.patch"
#endif
#define PPR_GGML_EXT_VULKAN_INKLING2_FUSION_ABI_VAL GGML_PPR_EXT_VULKAN_INKLING2_FUSION_ABI
#else
#define PPR_GGML_EXT_VULKAN_INKLING2_FUSION_ABI_VAL 0
#endif

#if PPR_GGML_EXT_VULKAN_KV_QUANT_WARM
#if !defined(GGML_PPR_EXT_VULKAN_KV_QUANT_WARM_ABI) || (GGML_PPR_EXT_VULKAN_KV_QUANT_WARM_ABI < 1) || (GGML_PPR_EXT_VULKAN_KV_QUANT_WARM_ABI > 255)
#error "PPR_GGML_EXT_VULKAN_KV_QUANT_WARM=ON requires ABI in [1, 255] from ggml-ext/backends/vulkan/kv-quant-warm.patch"
#endif
#define PPR_GGML_EXT_VULKAN_KV_QUANT_WARM_ABI_VAL GGML_PPR_EXT_VULKAN_KV_QUANT_WARM_ABI
#else
#define PPR_GGML_EXT_VULKAN_KV_QUANT_WARM_ABI_VAL 0
#endif

#if PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH
#if !defined(GGML_PPR_EXT_VULKAN_MMID_SMALL_BATCH_ABI) || (GGML_PPR_EXT_VULKAN_MMID_SMALL_BATCH_ABI < 2) || (GGML_PPR_EXT_VULKAN_MMID_SMALL_BATCH_ABI > 255)
#error "PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH=ON requires ABI in [2, 255] from ggml-ext/backends/vulkan/mmid-small-batch.patch"
#endif
#define PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH_ABI_VAL GGML_PPR_EXT_VULKAN_MMID_SMALL_BATCH_ABI
#else
#define PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH_ABI_VAL 0
#endif

#if PPR_GGML_EXT_HIP_KV_QUANT_WARM
#if !defined(GGML_PPR_EXT_HIP_KV_QUANT_WARM_ABI) || (GGML_PPR_EXT_HIP_KV_QUANT_WARM_ABI < 2) || (GGML_PPR_EXT_HIP_KV_QUANT_WARM_ABI > 255)
#error "PPR_GGML_EXT_HIP_KV_QUANT_WARM=ON requires ABI in [2, 255] from ggml-ext/backends/hip/kv-quant-warm.patch"
#endif
#define PPR_GGML_EXT_HIP_KV_QUANT_WARM_ABI_VAL GGML_PPR_EXT_HIP_KV_QUANT_WARM_ABI
#else
#define PPR_GGML_EXT_HIP_KV_QUANT_WARM_ABI_VAL 0
#endif

#if PPR_GGML_EXT_CUDA_KV_QUANT_WARM
#if !defined(GGML_PPR_EXT_CUDA_KV_QUANT_WARM_ABI) || (GGML_PPR_EXT_CUDA_KV_QUANT_WARM_ABI < 2) || (GGML_PPR_EXT_CUDA_KV_QUANT_WARM_ABI > 255)
#error "PPR_GGML_EXT_CUDA_KV_QUANT_WARM=ON requires ABI in [2, 255] from ggml-ext/backends/cuda/kv-quant-warm.patch"
#endif
#define PPR_GGML_EXT_CUDA_KV_QUANT_WARM_ABI_VAL GGML_PPR_EXT_CUDA_KV_QUANT_WARM_ABI
#else
#define PPR_GGML_EXT_CUDA_KV_QUANT_WARM_ABI_VAL 0
#endif

#if PPR_GGML_EXT_HIP_FATTN_KV_ROWS
#if !defined(GGML_PPR_EXT_HIP_FATTN_KV_ROWS_ABI) || (GGML_PPR_EXT_HIP_FATTN_KV_ROWS_ABI < 1) || (GGML_PPR_EXT_HIP_FATTN_KV_ROWS_ABI > 255)
#error "PPR_GGML_EXT_HIP_FATTN_KV_ROWS=ON requires ABI in [1, 255] from ggml-ext/backends/hip/fattn-kv-rows.patch"
#endif
#define PPR_GGML_EXT_HIP_FATTN_KV_ROWS_ABI_VAL GGML_PPR_EXT_HIP_FATTN_KV_ROWS_ABI
#else
#define PPR_GGML_EXT_HIP_FATTN_KV_ROWS_ABI_VAL 0
#endif

#if PPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK
#if !defined(GGML_PPR_EXT_HIP_FATTN_BIAS_SCAN_MASK_ABI) || (GGML_PPR_EXT_HIP_FATTN_BIAS_SCAN_MASK_ABI < 1) || (GGML_PPR_EXT_HIP_FATTN_BIAS_SCAN_MASK_ABI > 255)
#error "PPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK=ON requires ABI in [1, 255] from ggml-ext/backends/hip/fattn-bias-scan-mask.patch"
#endif
#define PPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK_ABI_VAL GGML_PPR_EXT_HIP_FATTN_BIAS_SCAN_MASK_ABI
#else
#define PPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK_ABI_VAL 0
#endif

#if PPR_GGML_EXT_HIP_RDNA3_MMVQ
#if !defined(GGML_PPR_EXT_HIP_RDNA3_MMVQ_ABI) || (GGML_PPR_EXT_HIP_RDNA3_MMVQ_ABI < 2) || (GGML_PPR_EXT_HIP_RDNA3_MMVQ_ABI > 255)
#error "PPR_GGML_EXT_HIP_RDNA3_MMVQ=ON requires ABI in [2, 255] from ggml-ext/backends/hip/rdna3-mmvq.patch"
#endif
#define PPR_GGML_EXT_HIP_RDNA3_MMVQ_ABI_VAL GGML_PPR_EXT_HIP_RDNA3_MMVQ_ABI
#else
#define PPR_GGML_EXT_HIP_RDNA3_MMVQ_ABI_VAL 0
#endif

#if PPR_GGML_EXT_METAL_TOP_K_ROWS
#if !defined(GGML_PPR_EXT_METAL_TOP_K_ROWS_ABI) || (GGML_PPR_EXT_METAL_TOP_K_ROWS_ABI < 1) || (GGML_PPR_EXT_METAL_TOP_K_ROWS_ABI > 255)
#error "PPR_GGML_EXT_METAL_TOP_K_ROWS=ON requires ABI in [1, 255] from ggml-ext/backends/metal/top-k-rows.patch"
#endif
#define PPR_GGML_EXT_METAL_TOP_K_ROWS_ABI_VAL GGML_PPR_EXT_METAL_TOP_K_ROWS_ABI
#else
#define PPR_GGML_EXT_METAL_TOP_K_ROWS_ABI_VAL 0
#endif

namespace ppr::ggml_ext {

struct CompileTimeCaps {
    // Primary: common | Secondary: sched_mem
    bool common_sched;
    // Primary: per-backend | Secondary: sched_mem
    bool hip_async_h2d;
    bool cuda_async_h2d;
    bool vulkan_async_h2d;
    // Primary: per-backend | Secondary: ops
    bool vulkan_adreno_q4k;
    bool vulkan_inkling2_fusion;
    bool vulkan_kv_quant_warm;
    bool vulkan_mmid_small_batch;
    bool hip_kv_quant_warm;
    bool cuda_kv_quant_warm;
    bool hip_fattn_kv_rows;
    bool hip_fattn_bias_scan_mask;
    bool hip_rdna3_mmvq;
    bool metal_top_k_rows;

    constexpr bool any_enabled() const noexcept {
        return common_sched || hip_async_h2d || cuda_async_h2d ||
               vulkan_async_h2d ||
               vulkan_adreno_q4k || vulkan_inkling2_fusion ||
               vulkan_kv_quant_warm || vulkan_mmid_small_batch ||
               hip_kv_quant_warm || cuda_kv_quant_warm ||
               hip_fattn_kv_rows || hip_fattn_bias_scan_mask || hip_rdna3_mmvq ||
               metal_top_k_rows;
    }
};

struct CompileTimeAbiVersions {
    std::uint8_t common_sched;
    std::uint8_t hip_async_h2d;
    std::uint8_t cuda_async_h2d;
    std::uint8_t vulkan_async_h2d;
    std::uint8_t vulkan_adreno_q4k;
    std::uint8_t vulkan_inkling2_fusion;
    std::uint8_t vulkan_kv_quant_warm;
    std::uint8_t vulkan_mmid_small_batch;
    std::uint8_t hip_kv_quant_warm;
    std::uint8_t cuda_kv_quant_warm;
    std::uint8_t hip_fattn_kv_rows;
    std::uint8_t hip_fattn_bias_scan_mask;
    std::uint8_t hip_rdna3_mmvq;
    std::uint8_t metal_top_k_rows;
};

inline constexpr CompileTimeCaps kCaps = {
    PPR_GGML_EXT_COMMON_SCHED != 0,
    PPR_GGML_EXT_HIP_ASYNC_H2D != 0,
    PPR_GGML_EXT_CUDA_ASYNC_H2D != 0,
    PPR_GGML_EXT_VULKAN_ASYNC_H2D != 0,
    PPR_GGML_EXT_VULKAN_ADRENO_Q4K != 0,
    PPR_GGML_EXT_VULKAN_INKLING2_FUSION != 0,
    PPR_GGML_EXT_VULKAN_KV_QUANT_WARM != 0,
    PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH != 0,
    PPR_GGML_EXT_HIP_KV_QUANT_WARM != 0,
    PPR_GGML_EXT_CUDA_KV_QUANT_WARM != 0,
    PPR_GGML_EXT_HIP_FATTN_KV_ROWS != 0,
    PPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK != 0,
    PPR_GGML_EXT_HIP_RDNA3_MMVQ != 0,
    PPR_GGML_EXT_METAL_TOP_K_ROWS != 0,
};

inline constexpr CompileTimeAbiVersions kAbiVersions = {
    static_cast<std::uint8_t>(PPR_GGML_EXT_COMMON_SCHED_ABI_VAL),
    static_cast<std::uint8_t>(PPR_GGML_EXT_HIP_ASYNC_H2D_ABI_VAL),
    static_cast<std::uint8_t>(PPR_GGML_EXT_CUDA_ASYNC_H2D_ABI_VAL),
    static_cast<std::uint8_t>(PPR_GGML_EXT_VULKAN_ASYNC_H2D_ABI_VAL),
    static_cast<std::uint8_t>(PPR_GGML_EXT_VULKAN_ADRENO_Q4K_ABI_VAL),
    static_cast<std::uint8_t>(PPR_GGML_EXT_VULKAN_INKLING2_FUSION_ABI_VAL),
    static_cast<std::uint8_t>(PPR_GGML_EXT_VULKAN_KV_QUANT_WARM_ABI_VAL),
    static_cast<std::uint8_t>(PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH_ABI_VAL),
    static_cast<std::uint8_t>(PPR_GGML_EXT_HIP_KV_QUANT_WARM_ABI_VAL),
    static_cast<std::uint8_t>(PPR_GGML_EXT_CUDA_KV_QUANT_WARM_ABI_VAL),
    static_cast<std::uint8_t>(PPR_GGML_EXT_HIP_FATTN_KV_ROWS_ABI_VAL),
    static_cast<std::uint8_t>(PPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK_ABI_VAL),
    static_cast<std::uint8_t>(PPR_GGML_EXT_HIP_RDNA3_MMVQ_ABI_VAL),
    static_cast<std::uint8_t>(PPR_GGML_EXT_METAL_TOP_K_ROWS_ABI_VAL),
};

#undef PPR_GGML_EXT_COMMON_SCHED_ABI_VAL
#undef PPR_GGML_EXT_HIP_ASYNC_H2D_ABI_VAL
#undef PPR_GGML_EXT_CUDA_ASYNC_H2D_ABI_VAL
#undef PPR_GGML_EXT_VULKAN_ASYNC_H2D_ABI_VAL
#undef PPR_GGML_EXT_VULKAN_ADRENO_Q4K_ABI_VAL
#undef PPR_GGML_EXT_VULKAN_INKLING2_FUSION_ABI_VAL
#undef PPR_GGML_EXT_VULKAN_KV_QUANT_WARM_ABI_VAL
#undef PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH_ABI_VAL
#undef PPR_GGML_EXT_HIP_KV_QUANT_WARM_ABI_VAL
#undef PPR_GGML_EXT_CUDA_KV_QUANT_WARM_ABI_VAL
#undef PPR_GGML_EXT_HIP_FATTN_KV_ROWS_ABI_VAL
#undef PPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK_ABI_VAL
#undef PPR_GGML_EXT_HIP_RDNA3_MMVQ_ABI_VAL
#undef PPR_GGML_EXT_METAL_TOP_K_ROWS_ABI_VAL

// Returns "core-0diff" when all compile-time ggml extensions are disabled, or a stable
// comma-separated identifier of active compile-time extensions.
const char * profile_name() noexcept;

struct DirectSharedProbeResult {
    bool enabled = false;
    std::array<unsigned char *, 3> role_ptrs{nullptr, nullptr, nullptr};
};

struct ColdBranchNodes {
    ggml_tensor * cold_out = nullptr;
    ggml_tensor * merged   = nullptr;
};

// Seam 1: Scheduling & graph-split bridge (common sched_mem).
struct SchedBridge {
    static constexpr bool has_conditional_skip_node() noexcept {
        return kCaps.common_sched;
    }

    static constexpr bool has_copy_abort_status() noexcept {
        return kCaps.common_sched;
    }

    static ggml_tensor * build_cold_custom_op(ggml_context * ctx,
                                              ggml_tensor * cur_2d,
                                              ggml_tensor * slots_2d,
                                              std::size_t phys_layer,
                                              ggml_custom_op_t callback,
                                              void * userdata);

    static ColdBranchNodes build_and_merge_cold_branch(ggml_context * ctx,
                                                       ggml_backend_sched_t sched,
                                                       ggml_backend_t backend_cpu,
                                                       ggml_tensor * cur_2d,
                                                       ggml_tensor * slots_2d,
                                                       ggml_tensor * experts,
                                                       std::size_t phys_layer,
                                                       ggml_custom_op_t callback,
                                                       void * userdata,
                                                       ggml_backend_t backend_owner = nullptr);

    static void set_cold_branch_skipped(ggml_backend_sched_t sched,
                                        ggml_tensor * cold_out,
                                        ggml_tensor * merge_add,
                                        bool skip) noexcept;

    static void set_node_skipped(ggml_backend_sched_t sched,
                                 const ggml_tensor * node,
                                 bool skip) noexcept;

    static void signal_copy_abort(ggml_backend_sched_t sched) noexcept;

    static void query_stats(ggml_backend_sched_t sched,
                            std::uint64_t & skipped_splits,
                            std::uint64_t & skipped_nodes) noexcept;
};

// Seam 2: Data transfer, stream synchronization, and shared-memory bridge (per-backend sched_mem).
struct TransferBridge {
    static constexpr bool has_dual_stream_async_h2d() noexcept {
        return kCaps.hip_async_h2d || kCaps.cuda_async_h2d || kCaps.vulkan_async_h2d;
    }

    static bool backend_supports_async_h2d(ggml_backend_t backend) noexcept;

    // Returns true for backends whose dedicated transfer-queue submission overhead (e.g. Vulkan
    // vkQueueSubmit + cross-queue timeline semaphore) requires per-layer dynamic routing by
    // miss_bytes / NVMe presence so small Host-RAM misses stay inline on compute_queue while
    // large misses or disk-bound NVMe waves overlap on transfer_queue.
    static bool backend_async_h2d_uses_dynamic_threshold(ggml_backend_t backend) noexcept;

    static DirectSharedProbeResult probe_metal_shared_bank(
        const std::array<ggml_tensor *, 3> & banks,
        const std::array<std::size_t, 3> & role_bytes,
        const std::array<std::size_t, 3> & buf_bytes,
        std::size_t guard_slot,
        bool is_metal_uma,
        bool env_enabled);

    // Probes a single Metal UMA tensor (e.g., KV cache tensor) for safe direct CPU RW access
    // via mach_vm_region. Returns tensor->data on verified Apple Silicon unified memory, else nullptr.
    static unsigned char * probe_metal_shared_tensor(
        ggml_tensor * tensor,
        std::size_t nbytes,
        bool is_metal_uma,
        bool env_enabled);

    static void wait_compute_for_h2d(ggml_backend_t backend,
                                     bool use_async_h2d = true) noexcept;

    // Ensures same-device D2D copies queued on compute_stream (e.g. Elastic KV L1<->L2)
    // are memory-visible to subsequent D2D copies or compute kernels.
    // No-op on HIP/CUDA (stream-ordered); GPU pipelineBarrier on Vulkan ext (or sync fallback).
    static void d2d_barrier(ggml_backend_t backend) noexcept;

    static void upload_expert_role(ggml_backend_t backend,
                                   ggml_tensor * bank,
                                   const void * src,
                                   std::size_t offset,
                                   std::size_t nbytes,
                                   bool is_metal_uma,
                                   bool already_in_direct_bank,
                                   bool use_async_h2d = true) noexcept;

    static void upload_scale_slice(ggml_backend_t backend,
                                   ggml_tensor * scale_bank,
                                   const void * src,
                                   std::size_t offset,
                                   std::size_t nbytes,
                                   bool is_metal_uma,
                                   bool use_async_h2d = true) noexcept;

    static void upload_slot_map(ggml_backend_t backend,
                                ggml_tensor * dst,
                                const void * src,
                                std::size_t nbytes,
                                bool is_metal_uma) noexcept;

    static void fetch_route_and_signal_sync(ggml_backend_t backend,
                                            const ggml_tensor * sel,
                                            void * ids_dst,
                                            std::size_t ids_bytes,
                                            const ggml_tensor * sig_tensor,
                                            void * sig_dst,
                                            std::size_t sig_bytes,
                                            bool use_compute_only_sync = false) noexcept;

    static void flush_h2d(ggml_backend_t backend,
                          bool use_async_h2d = true) noexcept;

    static void sync_transfer_to_compute(ggml_backend_t backend,
                                         bool use_async_h2d = true) noexcept;

    static void sync_backend(ggml_backend_t backend) noexcept;

    // Optional GPU device-side event timing (ABI >= 3 on HIP/CUDA; no-op returning 0 otherwise).
    static void device_event_timing_begin(ggml_backend_t backend) noexcept;
    static std::uint64_t device_event_timing_end_ns(ggml_backend_t backend) noexcept;
};

// Seam 3: Backend operator capability and per-instance kernel tuning bridge (per-backend ops).
struct OpBridge {
    static bool supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) noexcept;
    static bool supports_kv_quant_warm(ggml_backend_dev_t dev) noexcept;

    // Returns the bitmask of ppr::KernelTuningFlag bits compiled into this binary for `backend`.
    static std::uint32_t compiled_tuning_mask(ggml_backend_t backend) noexcept;

    // Freezes per-instance kernel tuning flags onto `backend` (no-op for unpatched/unrelated backends).
    // Hardware correctness fixes remain unconditionally active regardless of `tuning_flags`.
    static void bind_backend_tuning(ggml_backend_t backend, std::uint32_t tuning_flags) noexcept;

    // Reads back active per-instance kernel tuning flags directly from `backend`.
    static std::uint32_t query_backend_tuning(ggml_backend_t backend) noexcept;
};

} // namespace ppr::ggml_ext
