# Shared compile-time ggml extension resolver, cache-consistency guard, and build manifest writer.
# Target-specific defaults are versioned in PPR_GGML_EXT_DEFAULT_TABLE_VERSION (ondemand mode only).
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
#
# Selection syntax for PPR_GGML_EXT (ondemand mode):
#   <unset>              -> expands versioned default table for the build target
#   default              -> expands versioned default table for the build target
#   none | off           -> disables all ggml-ext patches (strict 0 ggml/ diff)
#   "" (explicit empty)  -> legacy compatibility alias for 'none' (prints notice)
#   base,fix,...         -> category selector (subset of: base, fix, tuning)
#   scope:name,...       -> explicit token list replacing the default table completely
# Mixing exclusive modes (default/none/off), categories, and explicit tokens is rejected.

PPR_GGML_EXT_DEFAULT_TABLE_VERSION="1.0"

_ppr_ggml_ext_sha256_file() {
    local file=$1
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$file" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$file" | awk '{print $1}'
    else
        echo "Neither sha256sum nor shasum found." >&2
        exit 1
    fi
}

_ppr_ggml_ext_normalize_target() {
    local raw_target=$1
    case "$raw_target" in
        linux-cpu|cpu)          echo "linux-cpu" ;;
        linux-hip|hip)          echo "linux-hip" ;;
        linux-cuda|cuda)        echo "linux-cuda" ;;
        linux-vulkan|vulkan)    echo "linux-vulkan" ;;
        android-cpu)            echo "android-cpu" ;;
        android-vulkan)         echo "android-vulkan" ;;
        macos-cpu)              echo "macos-cpu" ;;
        macos-metal|metal)      echo "macos-metal" ;;
        *)
            echo "Unsupported PPR build target '$raw_target' (expected linux-cpu, linux-hip, linux-cuda, linux-vulkan, android-cpu, android-vulkan, macos-cpu, or macos-metal)." >&2
            exit 2
            ;;
    esac
}

_ppr_ggml_ext_target_backend() {
    case "$1" in
        linux-cpu|android-cpu|macos-cpu) echo "cpu" ;;
        linux-hip)                       echo "hip" ;;
        linux-cuda)                      echo "cuda" ;;
        linux-vulkan|android-vulkan)     echo "vulkan" ;;
        macos-metal)                     echo "metal" ;;
        *)                               echo "unknown" ;;
    esac
}

_ppr_ggml_ext_token_patch_rel() {
    case "$1" in
        common:sched)             echo "engine/ggml-ext/common/sched-hooks.patch" ;;
        hip:async_h2d)            echo "engine/ggml-ext/backends/hip/sched-async-h2d.patch" ;;
        cuda:async_h2d)           echo "engine/ggml-ext/backends/cuda/sched-async-h2d.patch" ;;
        vulkan:async_h2d)         echo "engine/ggml-ext/backends/vulkan/sched-async-h2d.patch" ;;
        vulkan:adreno_q4k)        echo "engine/ggml-ext/backends/vulkan/adreno-q4k.patch" ;;
        hip:kv_quant_warm)        echo "engine/ggml-ext/backends/hip/kv-quant-warm.patch" ;;
        cuda:kv_quant_warm)       echo "engine/ggml-ext/backends/cuda/kv-quant-warm.patch" ;;
        vulkan:kv_quant_warm)     echo "engine/ggml-ext/backends/vulkan/kv-quant-warm.patch" ;;
        hip:fattn_kv_rows)        echo "engine/ggml-ext/backends/hip/fattn-kv-rows.patch" ;;
        hip:fattn_bias_scan_mask) echo "engine/ggml-ext/backends/hip/fattn-bias-scan-mask.patch" ;;
        hip:rdna3_mmvq)           echo "engine/ggml-ext/backends/hip/rdna3-mmvq.patch" ;;
        vulkan:inkling2_fusion)   echo "engine/ggml-ext/backends/vulkan/inkling2-fusion.patch" ;;
        vulkan:mmid_small_batch)  echo "engine/ggml-ext/backends/vulkan/mmid-small-batch.patch" ;;
        metal:top_k_rows)         echo "engine/ggml-ext/backends/metal/top-k-rows.patch" ;;
        *)                        echo "" ;;
    esac
}

_ppr_ggml_ext_token_purpose() {
    case "$1" in
        common:sched)             echo "base" ;;
        hip:async_h2d)            echo "base" ;;
        cuda:async_h2d)           echo "base" ;;
        vulkan:async_h2d)         echo "base" ;;
        vulkan:adreno_q4k)        echo "fix" ;;
        hip:kv_quant_warm)        echo "base" ;;
        cuda:kv_quant_warm)       echo "base" ;;
        vulkan:kv_quant_warm)     echo "base" ;;
        hip:fattn_kv_rows)        echo "base" ;;
        hip:fattn_bias_scan_mask) echo "base" ;;
        hip:rdna3_mmvq)           echo "fix+tuning" ;;
        vulkan:inkling2_fusion)   echo "tuning" ;;
        vulkan:mmid_small_batch)  echo "tuning" ;;
        metal:top_k_rows)         echo "base" ;;
        *)                        echo "" ;;
    esac
}

_ppr_ggml_ext_token_backend() {
    case "$1" in
        common:*) echo "any" ;;
        hip:*)    echo "hip" ;;
        cuda:*)   echo "cuda" ;;
        vulkan:*) echo "vulkan" ;;
        metal:*)  echo "metal" ;;
        *)        echo "" ;;
    esac
}

_ppr_ggml_ext_token_abi_min() {
    case "$1" in
        common:sched)             echo "1" ;;
        hip:async_h2d)            echo "2" ;;
        cuda:async_h2d)           echo "2" ;;
        vulkan:async_h2d)         echo "2" ;;
        vulkan:adreno_q4k)        echo "2" ;;
        hip:kv_quant_warm)        echo "2" ;;
        cuda:kv_quant_warm)       echo "2" ;;
        vulkan:kv_quant_warm)     echo "1" ;;
        hip:fattn_kv_rows)        echo "1" ;;
        hip:fattn_bias_scan_mask) echo "1" ;;
        hip:rdna3_mmvq)           echo "2" ;;
        vulkan:inkling2_fusion)   echo "2" ;;
        vulkan:mmid_small_batch)  echo "2" ;;
        metal:top_k_rows)         echo "1" ;;
        *)                        echo "0" ;;
    esac
}

_ppr_ggml_ext_token_cmake_flag() {
    case "$1" in
        common:sched)             echo "PPR_GGML_EXT_COMMON_SCHED" ;;
        hip:async_h2d)            echo "PPR_GGML_EXT_HIP_ASYNC_H2D" ;;
        cuda:async_h2d)           echo "PPR_GGML_EXT_CUDA_ASYNC_H2D" ;;
        vulkan:async_h2d)         echo "PPR_GGML_EXT_VULKAN_ASYNC_H2D" ;;
        vulkan:adreno_q4k)        echo "PPR_GGML_EXT_VULKAN_ADRENO_Q4K" ;;
        hip:kv_quant_warm)        echo "PPR_GGML_EXT_HIP_KV_QUANT_WARM" ;;
        cuda:kv_quant_warm)       echo "PPR_GGML_EXT_CUDA_KV_QUANT_WARM" ;;
        vulkan:kv_quant_warm)     echo "PPR_GGML_EXT_VULKAN_KV_QUANT_WARM" ;;
        hip:fattn_kv_rows)        echo "PPR_GGML_EXT_HIP_FATTN_KV_ROWS" ;;
        hip:fattn_bias_scan_mask) echo "PPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK" ;;
        hip:rdna3_mmvq)           echo "PPR_GGML_EXT_HIP_RDNA3_MMVQ" ;;
        vulkan:inkling2_fusion)   echo "PPR_GGML_EXT_VULKAN_INKLING2_FUSION" ;;
        vulkan:mmid_small_batch)  echo "PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH" ;;
        metal:top_k_rows)         echo "PPR_GGML_EXT_METAL_TOP_K_ROWS" ;;
        *)                        echo "" ;;
    esac
}

# Target-registered catalog (applicable tokens for category expansion on each build target).
_ppr_ggml_ext_target_catalog() {
    case "$1" in
        linux-cpu|android-cpu|macos-cpu)
            echo ""
            ;;
        linux-hip)
            echo "common:sched,hip:async_h2d,hip:kv_quant_warm,hip:fattn_kv_rows,hip:fattn_bias_scan_mask,hip:rdna3_mmvq"
            ;;
        linux-cuda)
            echo "common:sched,cuda:async_h2d,cuda:kv_quant_warm"
            ;;
        linux-vulkan)
            echo "common:sched,vulkan:async_h2d,vulkan:inkling2_fusion,vulkan:kv_quant_warm,vulkan:mmid_small_batch"
            ;;
        android-vulkan)
            echo "common:sched,vulkan:adreno_q4k,vulkan:kv_quant_warm"
            ;;
        macos-metal)
            echo "metal:top_k_rows"
            ;;
        *)
            echo ""
            ;;
    esac
}

# Versioned target default table (PPR_GGML_EXT_DEFAULT_TABLE_VERSION="1.0").
# Only targets verified with clean hardware comparisons promote extensions into default;
# unverified targets retain the safe core-0diff ('none') default while still supporting
# category and explicit token selection.
_ppr_ggml_ext_target_default_tokens() {
    case "$1" in
        linux-cpu|android-cpu|macos-cpu)
            echo ""
            ;;
        linux-hip)
            echo "common:sched,hip:async_h2d,hip:kv_quant_warm,hip:fattn_kv_rows,hip:fattn_bias_scan_mask,hip:rdna3_mmvq"
            ;;
        linux-cuda)
            echo "common:sched,cuda:async_h2d,cuda:kv_quant_warm"
            ;;
        linux-vulkan)
            echo "common:sched,vulkan:async_h2d,vulkan:inkling2_fusion,vulkan:kv_quant_warm,vulkan:mmid_small_batch"
            ;;
        android-vulkan)
            echo "common:sched,vulkan:adreno_q4k,vulkan:kv_quant_warm"
            ;;
        macos-metal)
            echo "metal:top_k_rows"
            ;;
        *)
            echo ""
            ;;
    esac
}

_ppr_ggml_ext_json_escape() {
    printf '%s' "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g'
}

ppr_resolve_ggml_ext() {
    local project=$1
    local mode=$2
    local target_arg=$3

    ggml_ext_target=$(_ppr_ggml_ext_normalize_target "$target_arg")
    ggml_ext_backend=$(_ppr_ggml_ext_target_backend "$ggml_ext_target")
    ggml_ext_default_table_version=$PPR_GGML_EXT_DEFAULT_TABLE_VERSION
    ggml_ext_patches=()
    ggml_ext_cmake_flags=()
    ggml_ext_resolved_tokens="none"
    ggml_ext_resolved_purposes="none"
    ggml_ext_selection_mode="none"

    local is_env_set=0
    local raw=""
    if [[ -n ${PPR_GGML_EXT+set} ]]; then
        is_env_set=1
        raw=$PPR_GGML_EXT
    fi

    local seen_common_sched=0
    local seen_hip_async=0
    local seen_cuda_async=0
    local seen_vulkan_async=0
    local seen_vulkan_adreno_q4k=0
    local seen_hip_kv_quant_warm=0
    local seen_cuda_kv_quant_warm=0
    local seen_vulkan_kv_quant_warm=0
    local seen_hip_fattn_kv_rows=0
    local seen_hip_fattn_bias_scan_mask=0
    local seen_hip_rdna3_mmvq=0
    local seen_vulkan_inkling2_fusion=0
    local seen_vulkan_mmid_small_batch=0
    local seen_metal_top_k_rows=0

    _ppr_ggml_ext_mark_token() {
        local tok=$1
        local req_backend
        req_backend=$(_ppr_ggml_ext_token_backend "$tok")
        if [[ -z $req_backend ]]; then
            echo "Unsupported PPR_GGML_EXT token '$tok' (supported: common:sched, hip:async_h2d, cuda:async_h2d, vulkan:async_h2d, vulkan:adreno_q4k, vulkan:inkling2_fusion, vulkan:kv_quant_warm, vulkan:mmid_small_batch, hip:kv_quant_warm, cuda:kv_quant_warm, hip:fattn_kv_rows, hip:fattn_bias_scan_mask, hip:rdna3_mmvq, metal:top_k_rows)." >&2
            exit 2
        fi
        if [[ $req_backend != any && $req_backend != "$ggml_ext_backend" ]]; then
            echo "PPR_GGML_EXT token '$tok' requires '$req_backend' backend (got target=$ggml_ext_target, backend=$ggml_ext_backend)." >&2
            exit 2
        fi
        case "$tok" in
            common:sched)             seen_common_sched=1 ;;
            hip:async_h2d)            seen_hip_async=1 ;;
            cuda:async_h2d)           seen_cuda_async=1 ;;
            vulkan:async_h2d)         seen_vulkan_async=1 ;;
            vulkan:adreno_q4k)        seen_vulkan_adreno_q4k=1 ;;
            hip:kv_quant_warm)        seen_hip_kv_quant_warm=1 ;;
            cuda:kv_quant_warm)       seen_cuda_kv_quant_warm=1 ;;
            vulkan:kv_quant_warm)     seen_vulkan_kv_quant_warm=1 ;;
            hip:fattn_kv_rows)        seen_hip_fattn_kv_rows=1 ;;
            hip:fattn_bias_scan_mask) seen_hip_fattn_bias_scan_mask=1 ;;
            hip:rdna3_mmvq)           seen_hip_rdna3_mmvq=1 ;;
            vulkan:inkling2_fusion)   seen_vulkan_inkling2_fusion=1 ;;
            vulkan:mmid_small_batch)  seen_vulkan_mmid_small_batch=1 ;;
            metal:top_k_rows)         seen_metal_top_k_rows=1 ;;
        esac
    }

    local trimmed_raw
    trimmed_raw=$(printf '%s' "$raw" | tr -d '[:space:]')

    if [[ $is_env_set -eq 0 ]]; then
        ggml_ext_request="<unset>"
        if [[ $mode == reference ]]; then
            ggml_ext_selection_mode="reference_none"
        else
            ggml_ext_selection_mode="default_implicit"
            local def_csv
            def_csv=$(_ppr_ggml_ext_target_default_tokens "$ggml_ext_target")
            if [[ -n $def_csv ]]; then
                local old_ifs=$IFS
                IFS=','
                local dt
                for dt in $def_csv; do
                    _ppr_ggml_ext_mark_token "$dt"
                done
                IFS=$old_ifs
            fi
        fi
    elif [[ -z $trimmed_raw ]]; then
        ggml_ext_request=""
        ggml_ext_selection_mode="empty_compat_none"
        if [[ $mode == ondemand ]]; then
            echo "Notice: PPR_GGML_EXT is explicitly set to empty string; selecting 'none' (0 ggml-ext patches) for legacy compatibility. Prefer PPR_GGML_EXT=none." >&2
        fi
    else
        ggml_ext_request=$raw
        local saw_exclusive=0
        local exclusive_tok=""
        local saw_category=0
        local saw_explicit=0
        local want_base=0
        local want_fix=0
        local want_tuning=0
        local tok_count=0
        local explicit_tokens=()

        # Preserve empty comma-separated entries by splitting via trailing sentinel.
        local work="${raw},"
        local part tok
        while [[ -n $work ]]; do
            part=${work%%,*}
            work=${work#*,}
            tok=$(printf '%s' "$part" | tr -d '[:space:]')
            if [[ -z $tok ]]; then
                echo "Invalid empty entry in PPR_GGML_EXT='$raw'." >&2
                exit 2
            fi
            tok_count=$((tok_count + 1))
            case "$tok" in
                default|none|off)
                    saw_exclusive=$((saw_exclusive + 1))
                    exclusive_tok=$tok
                    ;;
                base)
                    saw_category=1
                    want_base=1
                    ;;
                fix)
                    saw_category=1
                    want_fix=1
                    ;;
                tuning)
                    saw_category=1
                    want_tuning=1
                    ;;
                *:*)
                    saw_explicit=1
                    explicit_tokens+=("$tok")
                    ;;
                *)
                    echo "Unsupported PPR_GGML_EXT token '$tok' (use default, none, off, categories base/fix/tuning, or explicit scope:name tokens)." >&2
                    exit 2
                    ;;
            esac
        done

        if [[ $saw_exclusive -gt 0 && $tok_count -gt 1 ]]; then
            echo "PPR_GGML_EXT='$raw' cannot combine exclusive mode '$exclusive_tok' with other entries." >&2
            exit 2
        fi
        if [[ $saw_category -eq 1 && $saw_explicit -eq 1 ]]; then
            echo "PPR_GGML_EXT='$raw' cannot mix category selectors (base/fix/tuning) with explicit extension tokens." >&2
            exit 2
        fi

        if [[ $mode != ondemand ]]; then
            if [[ $saw_exclusive -eq 1 && ( $exclusive_tok == none || $exclusive_tok == off ) ]]; then
                ggml_ext_selection_mode="reference_none"
            else
                echo "PPR_GGML_EXT='$raw' is only supported in ondemand mode (got mode=$mode)." >&2
                exit 2
            fi
        elif [[ $saw_exclusive -eq 1 ]]; then
            if [[ $exclusive_tok == none || $exclusive_tok == off ]]; then
                ggml_ext_selection_mode="explicit_none"
            else
                ggml_ext_selection_mode="default_explicit"
                local def_csv
                def_csv=$(_ppr_ggml_ext_target_default_tokens "$ggml_ext_target")
                if [[ -n $def_csv ]]; then
                    local old_ifs=$IFS
                    IFS=','
                    local dt
                    for dt in $def_csv; do
                        _ppr_ggml_ext_mark_token "$dt"
                    done
                    IFS=$old_ifs
                fi
            fi
        elif [[ $saw_category -eq 1 ]]; then
            ggml_ext_selection_mode="category"
            local cat_csv
            cat_csv=$(_ppr_ggml_ext_target_catalog "$ggml_ext_target")
            if [[ -n $cat_csv ]]; then
                local old_ifs=$IFS
                IFS=','
                local ct cpurp
                for ct in $cat_csv; do
                    cpurp=$(_ppr_ggml_ext_token_purpose "$ct")
                    case "$cpurp" in
                        base)
                            if [[ $want_base -eq 1 ]]; then
                                _ppr_ggml_ext_mark_token "$ct"
                            fi
                            ;;
                        fix)
                            if [[ $want_fix -eq 1 ]]; then
                                _ppr_ggml_ext_mark_token "$ct"
                            else
                                echo "Warning: target '$ggml_ext_target' fix extension '$ct' is excluded by PPR_GGML_EXT='$raw'; runtime guardrails remain active." >&2
                            fi
                            ;;
                        tuning)
                            if [[ $want_tuning -eq 1 ]]; then
                                _ppr_ggml_ext_mark_token "$ct"
                            fi
                            ;;
                        fix+tuning)
                            if [[ $want_fix -eq 1 && $want_tuning -eq 1 ]]; then
                                _ppr_ggml_ext_mark_token "$ct"
                            elif [[ $want_fix -eq 1 || $want_tuning -eq 1 ]]; then
                                IFS=$old_ifs
                                echo "PPR_GGML_EXT='$raw' cannot be resolved cleanly on target '$ggml_ext_target': '$ct' is a mixed fix+tuning patch that cannot be split without dropping the fix or pulling in tuning. Use PPR_GGML_EXT=base,fix,tuning, PPR_GGML_EXT=default, or an explicit token list." >&2
                                exit 2
                            else
                                echo "Warning: target '$ggml_ext_target' mixed fix+tuning extension '$ct' is excluded by PPR_GGML_EXT='$raw'; hardware fix coverage is not compiled in." >&2
                            fi
                            ;;
                    esac
                done
                IFS=$old_ifs
            fi
        else
            ggml_ext_selection_mode="explicit_tokens"
            local et
            for et in ${explicit_tokens[@]+"${explicit_tokens[@]}"}; do
                _ppr_ggml_ext_mark_token "$et"
            done
        fi
    fi

    unset -f _ppr_ggml_ext_mark_token

    # Emit patches and resolved metadata in deterministic canonical order regardless of input order.
    local canonical_tokens=(
        common:sched
        hip:async_h2d
        cuda:async_h2d
        vulkan:async_h2d
        vulkan:adreno_q4k
        vulkan:inkling2_fusion
        vulkan:kv_quant_warm
        vulkan:mmid_small_batch
        hip:kv_quant_warm
        cuda:kv_quant_warm
        hip:fattn_kv_rows
        hip:fattn_bias_scan_mask
        hip:rdna3_mmvq
        metal:top_k_rows
    )

    local resolved_list=()
    local purpose_list=()
    local ctok active patch_rel purp
    for ctok in "${canonical_tokens[@]}"; do
        active=0
        case "$ctok" in
            common:sched)             active=$seen_common_sched ;;
            hip:async_h2d)            active=$seen_hip_async ;;
            cuda:async_h2d)           active=$seen_cuda_async ;;
            vulkan:async_h2d)         active=$seen_vulkan_async ;;
            vulkan:adreno_q4k)        active=$seen_vulkan_adreno_q4k ;;
            hip:kv_quant_warm)        active=$seen_hip_kv_quant_warm ;;
            cuda:kv_quant_warm)       active=$seen_cuda_kv_quant_warm ;;
            vulkan:kv_quant_warm)     active=$seen_vulkan_kv_quant_warm ;;
            hip:fattn_kv_rows)        active=$seen_hip_fattn_kv_rows ;;
            hip:fattn_bias_scan_mask) active=$seen_hip_fattn_bias_scan_mask ;;
            hip:rdna3_mmvq)           active=$seen_hip_rdna3_mmvq ;;
            vulkan:inkling2_fusion)   active=$seen_vulkan_inkling2_fusion ;;
            vulkan:mmid_small_batch)  active=$seen_vulkan_mmid_small_batch ;;
            metal:top_k_rows)         active=$seen_metal_top_k_rows ;;
        esac
        if [[ $active -eq 1 ]]; then
            patch_rel=$(_ppr_ggml_ext_token_patch_rel "$ctok")
            purp=$(_ppr_ggml_ext_token_purpose "$ctok")
            ggml_ext_patches+=("$project/$patch_rel")
            resolved_list+=("$ctok")
            purpose_list+=("${ctok}=${purp}")
        fi
    done

    if [[ ${#resolved_list[@]} -gt 0 ]]; then
        local old_ifs=$IFS
        IFS=','
        ggml_ext_resolved_tokens="${resolved_list[*]}"
        ggml_ext_resolved_purposes="${purpose_list[*]}"
        IFS=$old_ifs
    else
        ggml_ext_resolved_tokens="none"
        ggml_ext_resolved_purposes="none"
    fi

    # Always emit explicit ON/OFF for every ggml-ext CMake flag plus build identity metadata.
    _ppr_ggml_ext_onoff() { if [[ $1 -eq 1 ]]; then echo ON; else echo OFF; fi; }
    ggml_ext_cmake_flags=(
        "-DPPR_BUILD_TARGET=$ggml_ext_target"
        "-DPPR_GGML_EXT_REQUEST=$ggml_ext_request"
        "-DPPR_GGML_EXT_DEFAULT_TABLE_VERSION=$ggml_ext_default_table_version"
        "-DPPR_GGML_EXT_RESOLVED=$ggml_ext_resolved_tokens"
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
        # Common/backend extensions must never modify generic ggml.h (enum ggml_op).
        if [[ "$(git -C "$source_dir" rev-parse "$reference_tree:ggml/include/ggml.h")" != "$(git -C "$source_dir" rev-parse "$tree:ggml/include/ggml.h")" ]]; then
            echo "Forbidden ggml/include/ggml.h modification detected in ggml-ext build." >&2
            exit 1
        fi
    fi
}

_ppr_read_cmake_cache_val() {
    local cache_file=$1
    local key=$2
    awk -F= -v k="$key" '
        /^[[:space:]]*#/ || /^[[:space:]]*\/\// || !index($0, "=") { next }
        {
            lhs = $1
            sub(/:.*/, "", lhs)
            if (lhs == k) {
                val = substr($0, index($0, "=") + 1)
                print val
                found = 1
                exit 0
            }
        }
        END { if (!found) exit 1 }
    ' "$cache_file"
}

ppr_check_build_cache_consistency() {
    local mode_dir=$1
    local binary_dir=$2
    local expected_tree=$3
    local expected_adapter_sha=$4
    local cache_file="$binary_dir/CMakeCache.txt"

    if [[ ! -f $cache_file ]]; then
        return 0
    fi

    local cached_val flag_arg key val
    if cached_val=$(_ppr_read_cmake_cache_val "$cache_file" "PPR_ENGINE_TREE" 2>/dev/null); then
        if [[ $cached_val != "$expected_tree" ]]; then
            echo "Build cache mismatch in $binary_dir: cached PPR_ENGINE_TREE=$cached_val != current $expected_tree. Use a separate build root or remove $mode_dir." >&2
            exit 1
        fi
    fi

    if cached_val=$(_ppr_read_cmake_cache_val "$cache_file" "PPR_ADAPTER_PATCH_SHA256" 2>/dev/null); then
        if [[ $cached_val != "$expected_adapter_sha" ]]; then
            echo "Build cache mismatch in $binary_dir: cached PPR_ADAPTER_PATCH_SHA256=$cached_val != current $expected_adapter_sha. Use a separate build root or remove $mode_dir." >&2
            exit 1
        fi
    fi

    if cached_val=$(_ppr_read_cmake_cache_val "$cache_file" "PPR_BUILD_TARGET" 2>/dev/null); then
        if [[ -n $cached_val && $cached_val != "$ggml_ext_target" ]]; then
            echo "Build cache mismatch in $binary_dir: cached PPR_BUILD_TARGET=$cached_val != current $ggml_ext_target. Use a separate build root or remove $mode_dir." >&2
            exit 1
        fi
    fi

    for flag_arg in ${ggml_ext_cmake_flags[@]+"${ggml_ext_cmake_flags[@]}"}; do
        case "$flag_arg" in
            -DPPR_GGML_EXT_COMMON_SCHED=*|-DPPR_GGML_EXT_HIP_*=*|-DPPR_GGML_EXT_CUDA_*=*|-DPPR_GGML_EXT_VULKAN_*=*|-DPPR_GGML_EXT_METAL_*=*)
                key=${flag_arg#-D}
                key=${key%%=*}
                val=${flag_arg#*=}
                if cached_val=$(_ppr_read_cmake_cache_val "$cache_file" "$key" 2>/dev/null); then
                    if [[ $cached_val != "$val" ]]; then
                        echo "Build cache mismatch in $binary_dir: cached $key=$cached_val != current $val (PPR_GGML_EXT='$ggml_ext_request' -> '$ggml_ext_resolved_tokens'). Use a separate build root or remove $mode_dir." >&2
                        exit 1
                    fi
                fi
                ;;
        esac
    done
}

ppr_write_build_manifest() {
    local project=$1
    local mode_dir=$2
    local binary_dir=$3
    local mode=$4
    local engine_commit=$5
    local engine_base_tree=$6
    local engine_ref_tree=$7
    local engine_final_tree=$8
    local adapter_sha=$9
    local toolchain_desc=${10:-unknown}

    local manifest_tmp="$mode_dir/build-manifest.json.tmp.$$"
    local manifest_out="$mode_dir/build-manifest.json"
    local cache_file="$binary_dir/CMakeCache.txt"

    local cxx_compiler=""
    if [[ -f $cache_file ]]; then
        cxx_compiler=$(_ppr_read_cmake_cache_val "$cache_file" "CMAKE_CXX_COMPILER" 2>/dev/null || true)
    fi

    {
        printf '{\n'
        printf '  "schema_version": "1.0",\n'
        printf '  "mode": "%s",\n' "$(_ppr_ggml_ext_json_escape "$mode")"
        printf '  "target": "%s",\n' "$(_ppr_ggml_ext_json_escape "$ggml_ext_target")"
        printf '  "backend": "%s",\n' "$(_ppr_ggml_ext_json_escape "$ggml_ext_backend")"
        printf '  "toolchain": "%s",\n' "$(_ppr_ggml_ext_json_escape "$toolchain_desc")"
        printf '  "cxx_compiler": "%s",\n' "$(_ppr_ggml_ext_json_escape "$cxx_compiler")"
        printf '  "engine_commit": "%s",\n' "$(_ppr_ggml_ext_json_escape "$engine_commit")"
        printf '  "base_tree": "%s",\n' "$(_ppr_ggml_ext_json_escape "$engine_base_tree")"
        printf '  "reference_tree": "%s",\n' "$(_ppr_ggml_ext_json_escape "$engine_ref_tree")"
        printf '  "engine_tree": "%s",\n' "$(_ppr_ggml_ext_json_escape "$engine_final_tree")"
        printf '  "adapter_patch_sha256": "%s",\n' "$(_ppr_ggml_ext_json_escape "$adapter_sha")"
        printf '  "ggml_ext": {\n'
        printf '    "request": "%s",\n' "$(_ppr_ggml_ext_json_escape "$ggml_ext_request")"
        printf '    "selection_mode": "%s",\n' "$(_ppr_ggml_ext_json_escape "$ggml_ext_selection_mode")"
        printf '    "default_table_version": "%s",\n' "$(_ppr_ggml_ext_json_escape "$ggml_ext_default_table_version")"
        printf '    "resolved": "%s",\n' "$(_ppr_ggml_ext_json_escape "$ggml_ext_resolved_tokens")"
        printf '    "purposes": "%s",\n' "$(_ppr_ggml_ext_json_escape "$ggml_ext_resolved_purposes")"
        printf '    "patches": ['

        if [[ $ggml_ext_resolved_tokens != "none" ]]; then
            local old_ifs=$IFS
            IFS=','
            local idx=0 tok patch_rel patch_abs psha purp abi_min abi_def
            for tok in $ggml_ext_resolved_tokens; do
                patch_rel=$(_ppr_ggml_ext_token_patch_rel "$tok")
                patch_abs="$project/$patch_rel"
                psha=$(_ppr_ggml_ext_sha256_file "$patch_abs")
                purp=$(_ppr_ggml_ext_token_purpose "$tok")
                abi_min=$(_ppr_ggml_ext_token_abi_min "$tok")
                abi_def=$(awk '/^\+[[:space:]]*#define[[:space:]]+GGML_PPR_EXT_[A-Z0-9_]+_ABI[[:space:]]+[0-9]+/ { print $3; exit }' "$patch_abs")
                [[ -z $abi_def ]] && abi_def=0
                if [[ $idx -gt 0 ]]; then printf ','; fi
                printf '\n      {"order": %d, "token": "%s", "purpose": "%s", "path": "%s", "sha256": "%s", "abi_defined": %s, "abi_min_required": %s}' \
                    "$idx" \
                    "$(_ppr_ggml_ext_json_escape "$tok")" \
                    "$(_ppr_ggml_ext_json_escape "$purp")" \
                    "$(_ppr_ggml_ext_json_escape "$patch_rel")" \
                    "$(_ppr_ggml_ext_json_escape "$psha")" \
                    "$abi_def" \
                    "$abi_min"
                idx=$((idx + 1))
            done
            IFS=$old_ifs
            printf '\n    ],\n'
        else
            printf '],\n'
        fi

        printf '    "cmake_flags": {'
        local first_flag=1 flag_arg fkey fval
        for flag_arg in ${ggml_ext_cmake_flags[@]+"${ggml_ext_cmake_flags[@]}"}; do
            case "$flag_arg" in
                -DPPR_GGML_EXT_COMMON_SCHED=*|-DPPR_GGML_EXT_HIP_*=*|-DPPR_GGML_EXT_CUDA_*=*|-DPPR_GGML_EXT_VULKAN_*=*|-DPPR_GGML_EXT_METAL_*=*)
                    fkey=${flag_arg#-D}
                    fkey=${fkey%%=*}
                    fval=${flag_arg#*=}
                    if [[ $first_flag -eq 0 ]]; then printf ','; fi
                    first_flag=0
                    printf '\n      "%s": "%s"' "$(_ppr_ggml_ext_json_escape "$fkey")" "$(_ppr_ggml_ext_json_escape "$fval")"
                    ;;
            esac
        done
        printf '\n    }\n'
        printf '  },\n'

        printf '  "artifacts": {'
        local first_art=1 art_rel art_path art_sha
        for art_rel in \
            bin/llama-cli \
            bin/llama-server \
            bin/libllama.so \
            bin/libllama.dylib \
            bin/libppr-core.so \
            bin/libppr-core.dylib \
            bin/libggml-base.so \
            bin/libggml-base.dylib \
            libppr-source.a \
            bin/ppr-inspect \
            bin/ppr-typec-probe \
            bin/ppr-pack-aos; do
            art_path="$binary_dir/$art_rel"
            if [[ -f $art_path ]]; then
                art_sha=$(_ppr_ggml_ext_sha256_file "$art_path")
                if [[ $first_art -eq 0 ]]; then printf ','; fi
                first_art=0
                printf '\n    "%s": "%s"' "$(_ppr_ggml_ext_json_escape "$art_rel")" "$(_ppr_ggml_ext_json_escape "$art_sha")"
            fi
        done
        printf '\n  }\n'
        printf '}\n'
    } > "$manifest_tmp"

    mv -- "$manifest_tmp" "$manifest_out"
}
