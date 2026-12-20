# Shared compile-time ggml extension resolver for PPR build scripts.
# Default (PPR_GGML_EXT unset/empty): 0 ggml-ext patches applied, strict 0 ggml/ diff enforced.
# Supported tokens (comma-separated, ondemand mode only):
#   common:sched    -> engine/ggml-ext/common/sched-hooks.patch       (-DPPR_GGML_EXT_COMMON_SCHED=ON)
#   hip:async_h2d    -> engine/ggml-ext/backends/hip/sched-async-h2d.patch    (-DPPR_GGML_EXT_HIP_ASYNC_H2D=ON)
#   cuda:async_h2d   -> engine/ggml-ext/backends/cuda/sched-async-h2d.patch   (-DPPR_GGML_EXT_CUDA_ASYNC_H2D=ON)
#   vulkan:async_h2d -> engine/ggml-ext/backends/vulkan/sched-async-h2d.patch (-DPPR_GGML_EXT_VULKAN_ASYNC_H2D=ON)
#   vulkan:adreno_q4k -> engine/ggml-ext/backends/vulkan/adreno-q4k.patch     (-DPPR_GGML_EXT_VULKAN_ADRENO_Q4K=ON)
#   hip:kv_quant_warm  -> engine/ggml-ext/backends/hip/kv-quant-warm.patch    (-DPPR_GGML_EXT_HIP_KV_QUANT_WARM=ON)
#   cuda:kv_quant_warm -> engine/ggml-ext/backends/cuda/kv-quant-warm.patch   (-DPPR_GGML_EXT_CUDA_KV_QUANT_WARM=ON)
#   hip:fattn_kv_rows        -> engine/ggml-ext/backends/hip/fattn-kv-rows.patch        (-DPPR_GGML_EXT_HIP_FATTN_KV_ROWS=ON)
#   hip:fattn_bias_scan_mask -> engine/ggml-ext/backends/hip/fattn-bias-scan-mask.patch (-DPPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK=ON)
#   hip:rdna3_mmvq           -> engine/ggml-ext/backends/hip/rdna3-mmvq.patch           (-DPPR_GGML_EXT_HIP_RDNA3_MMVQ=ON)
#   vulkan:inkling2_fusion   -> engine/ggml-ext/backends/vulkan/inkling2-fusion.patch   (-DPPR_GGML_EXT_VULKAN_INKLING2_FUSION=ON)
#   vulkan:kv_quant_warm     -> engine/ggml-ext/backends/vulkan/kv-quant-warm.patch     (-DPPR_GGML_EXT_VULKAN_KV_QUANT_WARM=ON)
#   vulkan:mmid_small_batch  -> engine/ggml-ext/backends/vulkan/mmid-small-batch.patch  (-DPPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH=ON)
#   metal:top_k_rows         -> engine/ggml-ext/backends/metal/top-k-rows.patch         (-DPPR_GGML_EXT_METAL_TOP_K_ROWS=ON)

ppr_resolve_ggml_ext() {
    local project=$1
    local mode=$2
    local backend=$3
    local raw=${PPR_GGML_EXT:-}

    ggml_ext_patches=()
    ggml_ext_cmake_flags=()

    local seen_common_sched=0
    local seen_hip_async=0
    local seen_cuda_async=0
    local seen_vulkan_async=0
    local seen_vulkan_adreno_q4k=0
    local seen_hip_kv_quant_warm=0
    local seen_cuda_kv_quant_warm=0
    local seen_hip_fattn_kv_rows=0
    local seen_hip_fattn_bias_scan_mask=0
    local seen_hip_rdna3_mmvq=0
    local seen_vulkan_inkling2_fusion=0
    local seen_vulkan_kv_quant_warm=0
    local seen_vulkan_mmid_small_batch=0
    local seen_metal_top_k_rows=0

    if [[ -n $raw ]]; then
        if [[ $mode != ondemand ]]; then
            echo "PPR_GGML_EXT is only supported in ondemand mode (got mode=$mode)." >&2
            exit 2
        fi

        local IFS=','
        local tok
        for tok in $raw; do
            tok=${tok//[[:space:]]/}
            [[ -z $tok ]] && continue
            case "$tok" in
                common:sched)
                    if [[ $seen_common_sched -eq 0 ]]; then
                        ggml_ext_patches+=("$project/engine/ggml-ext/common/sched-hooks.patch")
                        seen_common_sched=1
                    fi
                    ;;
                hip:async_h2d)
                    if [[ $backend != hip ]]; then
                        echo "PPR_GGML_EXT token '$tok' requires HIP backend (got backend=$backend)." >&2
                        exit 2
                    fi
                    if [[ $seen_hip_async -eq 0 ]]; then
                        ggml_ext_patches+=("$project/engine/ggml-ext/backends/hip/sched-async-h2d.patch")
                        seen_hip_async=1
                    fi
                    ;;
                cuda:async_h2d)
                    if [[ $backend != cuda ]]; then
                        echo "PPR_GGML_EXT token '$tok' requires CUDA backend (got backend=$backend)." >&2
                        exit 2
                    fi
                    if [[ $seen_cuda_async -eq 0 ]]; then
                        ggml_ext_patches+=("$project/engine/ggml-ext/backends/cuda/sched-async-h2d.patch")
                        seen_cuda_async=1
                    fi
                    ;;
                vulkan:async_h2d)
                    if [[ $backend != vulkan ]]; then
                        echo "PPR_GGML_EXT token '$tok' requires Vulkan backend (got backend=$backend)." >&2
                        exit 2
                    fi
                    if [[ $seen_vulkan_async -eq 0 ]]; then
                        ggml_ext_patches+=("$project/engine/ggml-ext/backends/vulkan/sched-async-h2d.patch")
                        seen_vulkan_async=1
                    fi
                    ;;
                vulkan:adreno_q4k)
                    if [[ $backend != vulkan ]]; then
                        echo "PPR_GGML_EXT token '$tok' requires Vulkan backend (got backend=$backend)." >&2
                        exit 2
                    fi
                    if [[ $seen_vulkan_adreno_q4k -eq 0 ]]; then
                        ggml_ext_patches+=("$project/engine/ggml-ext/backends/vulkan/adreno-q4k.patch")
                        seen_vulkan_adreno_q4k=1
                    fi
                    ;;
                hip:kv_quant_warm)
                    if [[ $backend != hip ]]; then
                        echo "PPR_GGML_EXT token '$tok' requires HIP backend (got backend=$backend)." >&2
                        exit 2
                    fi
                    if [[ $seen_hip_kv_quant_warm -eq 0 ]]; then
                        ggml_ext_patches+=("$project/engine/ggml-ext/backends/hip/kv-quant-warm.patch")
                        seen_hip_kv_quant_warm=1
                    fi
                    ;;
                cuda:kv_quant_warm)
                    if [[ $backend != cuda ]]; then
                        echo "PPR_GGML_EXT token '$tok' requires CUDA backend (got backend=$backend)." >&2
                        exit 2
                    fi
                    if [[ $seen_cuda_kv_quant_warm -eq 0 ]]; then
                        ggml_ext_patches+=("$project/engine/ggml-ext/backends/cuda/kv-quant-warm.patch")
                        seen_cuda_kv_quant_warm=1
                    fi
                    ;;
                hip:fattn_kv_rows)
                    if [[ $backend != hip ]]; then
                        echo "PPR_GGML_EXT token '$tok' requires HIP backend (got backend=$backend)." >&2
                        exit 2
                    fi
                    if [[ $seen_hip_fattn_kv_rows -eq 0 ]]; then
                        ggml_ext_patches+=("$project/engine/ggml-ext/backends/hip/fattn-kv-rows.patch")
                        seen_hip_fattn_kv_rows=1
                    fi
                    ;;
                hip:fattn_bias_scan_mask)
                    if [[ $backend != hip ]]; then
                        echo "PPR_GGML_EXT token '$tok' requires HIP backend (got backend=$backend)." >&2
                        exit 2
                    fi
                    if [[ $seen_hip_fattn_bias_scan_mask -eq 0 ]]; then
                        ggml_ext_patches+=("$project/engine/ggml-ext/backends/hip/fattn-bias-scan-mask.patch")
                        seen_hip_fattn_bias_scan_mask=1
                    fi
                    ;;
                hip:rdna3_mmvq)
                    if [[ $backend != hip ]]; then
                        echo "PPR_GGML_EXT token '$tok' requires HIP backend (got backend=$backend)." >&2
                        exit 2
                    fi
                    if [[ $seen_hip_rdna3_mmvq -eq 0 ]]; then
                        ggml_ext_patches+=("$project/engine/ggml-ext/backends/hip/rdna3-mmvq.patch")
                        seen_hip_rdna3_mmvq=1
                    fi
                    ;;
                vulkan:inkling2_fusion)
                    if [[ $backend != vulkan ]]; then
                        echo "PPR_GGML_EXT token '$tok' requires Vulkan backend (got backend=$backend)." >&2
                        exit 2
                    fi
                    if [[ $seen_vulkan_inkling2_fusion -eq 0 ]]; then
                        ggml_ext_patches+=("$project/engine/ggml-ext/backends/vulkan/inkling2-fusion.patch")
                        seen_vulkan_inkling2_fusion=1
                    fi
                    ;;
                vulkan:kv_quant_warm)
                    if [[ $backend != vulkan ]]; then
                        echo "PPR_GGML_EXT token '$tok' requires Vulkan backend (got backend=$backend)." >&2
                        exit 2
                    fi
                    if [[ $seen_vulkan_kv_quant_warm -eq 0 ]]; then
                        ggml_ext_patches+=("$project/engine/ggml-ext/backends/vulkan/kv-quant-warm.patch")
                        seen_vulkan_kv_quant_warm=1
                    fi
                    ;;
                vulkan:mmid_small_batch)
                    if [[ $backend != vulkan ]]; then
                        echo "PPR_GGML_EXT token '$tok' requires Vulkan backend (got backend=$backend)." >&2
                        exit 2
                    fi
                    if [[ $seen_vulkan_mmid_small_batch -eq 0 ]]; then
                        ggml_ext_patches+=("$project/engine/ggml-ext/backends/vulkan/mmid-small-batch.patch")
                        seen_vulkan_mmid_small_batch=1
                    fi
                    ;;
                metal:top_k_rows)
                    if [[ $backend != metal ]]; then
                        echo "PPR_GGML_EXT token '$tok' requires Metal backend (got backend=$backend)." >&2
                        exit 2
                    fi
                    if [[ $seen_metal_top_k_rows -eq 0 ]]; then
                        ggml_ext_patches+=("$project/engine/ggml-ext/backends/metal/top-k-rows.patch")
                        seen_metal_top_k_rows=1
                    fi
                    ;;
                *)
                    echo "Unsupported PPR_GGML_EXT token '$tok' (supported: common:sched, hip:async_h2d, cuda:async_h2d, vulkan:async_h2d, vulkan:adreno_q4k, vulkan:inkling2_fusion, vulkan:kv_quant_warm, vulkan:mmid_small_batch, hip:kv_quant_warm, cuda:kv_quant_warm, hip:fattn_kv_rows, hip:fattn_bias_scan_mask, hip:rdna3_mmvq, metal:top_k_rows)." >&2
                    exit 2
                    ;;
            esac
        done
    fi

    # Always emit explicit ON/OFF for every ggml-ext CMake flag so reusing an existing
    # CMakeCache.txt after dropping or changing PPR_GGML_EXT never leaks stale ON values.
    _ppr_ggml_ext_onoff() { if [[ $1 -eq 1 ]]; then echo ON; else echo OFF; fi; }
    ggml_ext_cmake_flags=(
        "-DPPR_GGML_EXT_COMMON_SCHED=$(_ppr_ggml_ext_onoff "$seen_common_sched")"
        "-DPPR_GGML_EXT_HIP_ASYNC_H2D=$(_ppr_ggml_ext_onoff "$seen_hip_async")"
        "-DPPR_GGML_EXT_CUDA_ASYNC_H2D=$(_ppr_ggml_ext_onoff "$seen_cuda_async")"
        "-DPPR_GGML_EXT_VULKAN_ASYNC_H2D=$(_ppr_ggml_ext_onoff "$seen_vulkan_async")"
        "-DPPR_GGML_EXT_VULKAN_ADRENO_Q4K=$(_ppr_ggml_ext_onoff "$seen_vulkan_adreno_q4k")"
        "-DPPR_GGML_EXT_HIP_KV_QUANT_WARM=$(_ppr_ggml_ext_onoff "$seen_hip_kv_quant_warm")"
        "-DPPR_GGML_EXT_CUDA_KV_QUANT_WARM=$(_ppr_ggml_ext_onoff "$seen_cuda_kv_quant_warm")"
        "-DPPR_GGML_EXT_HIP_FATTN_KV_ROWS=$(_ppr_ggml_ext_onoff "$seen_hip_fattn_kv_rows")"
        "-DPPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK=$(_ppr_ggml_ext_onoff "$seen_hip_fattn_bias_scan_mask")"
        "-DPPR_GGML_EXT_HIP_RDNA3_MMVQ=$(_ppr_ggml_ext_onoff "$seen_hip_rdna3_mmvq")"
        "-DPPR_GGML_EXT_VULKAN_INKLING2_FUSION=$(_ppr_ggml_ext_onoff "$seen_vulkan_inkling2_fusion")"
        "-DPPR_GGML_EXT_VULKAN_KV_QUANT_WARM=$(_ppr_ggml_ext_onoff "$seen_vulkan_kv_quant_warm")"
        "-DPPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH=$(_ppr_ggml_ext_onoff "$seen_vulkan_mmid_small_batch")"
        "-DPPR_GGML_EXT_METAL_TOP_K_ROWS=$(_ppr_ggml_ext_onoff "$seen_metal_top_k_rows")"
    )
    unset -f _ppr_ggml_ext_onoff

    local p
    for p in ${ggml_ext_patches[@]+"${ggml_ext_patches[@]}"}; do
        if [[ ! -f $p ]]; then
            echo "Missing ggml-ext patch file: $p" >&2
            exit 1
        fi
    done
}

ppr_verify_ggml_ext_tree() {
    local source_dir=$1
    local reference_tree=$2
    local tree=$3

    if [[ ${#ggml_ext_patches[@]} -eq 0 ]]; then
        if [[ "$(git -C "$source_dir" rev-parse "$reference_tree:ggml")" != "$(git -C "$source_dir" rev-parse "$tree:ggml")" ]]; then
            echo "Forbidden ggml/ modification detected in engine tree (0 ggml/ diff invariant violated)." >&2
            exit 1
        fi
    else
        # Common/backend sched_mem extensions must never modify generic ggml.h (enum ggml_op).
        if [[ "$(git -C "$source_dir" rev-parse "$reference_tree:ggml/include/ggml.h")" != "$(git -C "$source_dir" rev-parse "$tree:ggml/include/ggml.h")" ]]; then
            echo "Forbidden ggml/include/ggml.h modification detected in ggml-ext build." >&2
            exit 1
        fi
    fi
}
