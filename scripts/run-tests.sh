#!/usr/bin/env bash
set -euo pipefail

# Single-command zero-model CTest regression runner for PPR.
# Supports normal (default) or all three sanitizer modes:
#   ./scripts/run-tests.sh [build-dir] [--all-sanitizers]

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
build_dir=""
mode="normal"
if [[ "${1:-}" == "--all-sanitizers" ]]; then
    mode="--all-sanitizers"
elif [[ -n "${1:-}" ]]; then
    build_dir=$1
    mode=${2:-normal}
fi

if [[ -z "$build_dir" ]]; then
    pinned_commit=$(bash -c 'source "$1" && printf "%s" "${commit:-}"' _ "$project/scripts/llama-pin.env")
    for cand in \
        "$project/build/ondemand/cmake" \
        "$project/build/vulkan/ondemand/cmake" \
        "$project/build/hip/ondemand/cmake" \
        "$project/build/b13362-vulkan/ondemand/cmake" \
        "$project/build/b13362-macos-metal/ondemand/cmake" \
        "$project/build/macos-metal/ondemand/cmake" \
        "$project/build/b13362-cpu-v0617-clean/ondemand/cmake"; do
        if [[ -f "$cand/CMakeCache.txt" ]]; then
            cand_commit=$(awk -F= '/^PPR_ENGINE_COMMIT:/{print $2; exit}' "$cand/CMakeCache.txt")
            if [[ -z "$pinned_commit" || "$cand_commit" == "$pinned_commit" ]]; then
                build_dir=$cand
                break
            fi
        fi
    done
fi

if [[ -z "$build_dir" || ! -f "$build_dir/CMakeCache.txt" ]]; then
    echo "Usage: $0 [configured-cmake-build-dir] [--all-sanitizers]" >&2
    echo "Hint: run scripts/build-linux-cpu or scripts/build-linux-vulkan first." >&2
    exit 2
fi

ppr_nproc() {
    if command -v nproc >/dev/null 2>&1; then
        nproc
    elif command -v sysctl >/dev/null 2>&1; then
        sysctl -n hw.ncpu
    else
        echo 4
    fi
}

cmake_bin=${CMAKE_EXECUTABLE:-}
if [[ -z "$cmake_bin" ]]; then
    for cand in "$(command -v cmake 2>/dev/null || true)" \
                /opt/homebrew/bin/cmake /usr/local/bin/cmake \
                "$HOME/tools/cmake/CMake.app/Contents/bin/cmake" \
                /Applications/CMake.app/Contents/bin/cmake; do
        if [[ -n "$cand" && -x "$cand" ]]; then
            cmake_bin=$cand
            break
        fi
    done
fi
if [[ -z "$cmake_bin" ]]; then
    echo "cmake not found; install CMake or set CMAKE_EXECUTABLE" >&2
    exit 2
fi
ctest_bin="$(dirname -- "$cmake_bin")/ctest"
if [[ ! -x "$ctest_bin" ]]; then
    ctest_bin=$(command -v ctest 2>/dev/null || true)
fi
if [[ -z "$ctest_bin" || ! -x "$ctest_bin" ]]; then
    echo "ctest not found next to $cmake_bin or in PATH" >&2
    exit 2
fi

run_ctest_normal() {
    echo "=== [normal] Configuring & running PPR CTest suite in $build_dir ==="
    "$cmake_bin" -S "$project" -B "$build_dir" -DPPR_BUILD_TESTS=ON
    "$cmake_bin" --build "$build_dir" --target \
        ppr_test_runtime_config \
        ppr_test_spec_and_batch_controls \
        ppr_test_kv_budget_and_elastic \
        ppr_test_kv_b3_and_spill \
        ppr_test_streaming_kv \
        ppr_test_aos_and_hotspot \
        --parallel "$(ppr_nproc)"
    "$ctest_bin" --test-dir "$build_dir" --output-on-failure
}

run_sanitizer_mode() {
    local tag=$1
    local flags=$2
    local out_dir="$build_dir/ppr_sanitizers/$tag"
    local src_dir
    src_dir=$(awk -F= '/^PPR_LLAMA_SOURCE:/{print $2; exit}' "$build_dir/CMakeCache.txt")
    local lib_dir="$build_dir/bin"
    local ggml_base_lib=""
    for cand in \
        "$lib_dir/libggml-base.so" \
        "$lib_dir/libggml-base.dylib" \
        "$lib_dir/libggml-base.a" \
        "$build_dir/llama/ggml/src/libggml-base.a"; do
        if [[ -f "$cand" ]]; then
            ggml_base_lib=$cand
            break
        fi
    done
    if [[ -z "$ggml_base_lib" ]]; then
        echo "Could not locate libggml-base.{so,dylib,a} in $build_dir" >&2
        exit 2
    fi
    mkdir -p "$out_dir"
    echo "=== [$tag] Compiling & running 6 PPR unit tests ($flags) ==="
    local srcs=(
        "$project/src/aos_sidecar.cpp"
        "$project/src/expert_source.cpp"
        "$project/src/expert_buffer.cpp"
        "$project/src/expert_prefetch.cpp"
        "$project/src/expert_residency.cpp"
        "$project/src/slot_pool.cpp"
        "$project/src/runtime_config.cpp"
        "$project/src/startup_capacity.cpp"
        "$project/src/execution_facts.cpp"
        "$project/src/execution_ledger.cpp"
        "$project/src/instance_dispatch.cpp"
        "$project/src/pass_registry.cpp"
        "$project/src/toml_config.cpp"
        "$project/src/rule_engine.cpp"
        "$project/src/pass_planner.cpp"
        "$project/src/pass_composition.cpp"
        "$project/src/action_contracts.cpp"
        "$project/src/pass_joint_solver.cpp"
        "$project/src/hot_switch_controller.cpp"
        "$project/src/runtime_coordinator.cpp"
        "$project/src/desktop_budget.cpp"
        "$project/src/io_uring_ring.cpp"
        "$project/src/batch_io_uring.cpp"
        "$project/src/device_backend.cpp"
        "$project/src/pinned_ring.cpp"
        "$project/src/device_slot_pool.cpp"
        "$project/src/hip_device_backend.cpp"
        "$project/src/vulkan_device_backend.cpp"
        "$project/src/cuda_device_backend.cpp"
        "$project/src/kv_budget_broker.cpp"
        "$project/src/kv_spill_arena.cpp"
        "$project/src/kv_prefix_index.cpp"
        "$project/src/kv_paged_pool.cpp"
        "$project/src/kv_page_swap.cpp"
        "$project/src/kv_b3_codec.cpp"
        "$project/src/kv_streaming_pool.cpp"
        "$project/src/elastic_kv_tail.cpp"
        "$project/src/hotspot_profile.cpp"
        "$project/src/spec_adaptive_draft.cpp"
        "$project/src/slot_microbatch_sched.cpp"
        "$project/src/sha256_port.cpp"
    )
    local inc=(-I"$project/include" -I"$src_dir/ggml/include"
               -DPPR_SOURCE_DIR="\"$project\"")
    local build_commit build_tree build_patch_sha
    build_commit=$(awk -F= '/^PPR_ENGINE_COMMIT:/{print $2; exit}' "$build_dir/CMakeCache.txt")
    build_tree=$(awk -F= '/^PPR_ENGINE_TREE:/{print $2; exit}' "$build_dir/CMakeCache.txt")
    build_patch_sha=$(awk -F= '/^PPR_ADAPTER_PATCH_SHA256:/{print $2; exit}' "$build_dir/CMakeCache.txt")
    inc+=("-DPPR_BUILD_ENGINE_COMMIT=\"$build_commit\""
          "-DPPR_BUILD_ENGINE_TREE=\"$build_tree\""
          "-DPPR_BUILD_ADAPTER_PATCH_SHA256=\"$build_patch_sha\"")
    local ext_flag ext_val
    for ext_flag in \
        PPR_GGML_EXT_COMMON_SCHED \
        PPR_GGML_EXT_HIP_ASYNC_H2D \
        PPR_GGML_EXT_CUDA_ASYNC_H2D \
        PPR_GGML_EXT_VULKAN_ASYNC_H2D \
        PPR_GGML_EXT_VULKAN_ADRENO_Q4K \
        PPR_GGML_EXT_VULKAN_INKLING2_FUSION \
        PPR_GGML_EXT_VULKAN_KV_QUANT_WARM \
        PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH \
        PPR_GGML_EXT_HIP_KV_QUANT_WARM \
        PPR_GGML_EXT_CUDA_KV_QUANT_WARM \
        PPR_GGML_EXT_HIP_FATTN_KV_ROWS \
        PPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK \
        PPR_GGML_EXT_HIP_RDNA3_MMVQ \
        PPR_GGML_EXT_METAL_TOP_K_ROWS; do
        ext_val=$(awk -F= -v k="$ext_flag" '$1 ~ ("^" k ":") {print $2; exit}' "$build_dir/CMakeCache.txt")
        if [[ "$ext_val" == "ON" || "$ext_val" == "1" || "$ext_val" == "TRUE" ]]; then
            inc+=("-D${ext_flag}=1")
        else
            inc+=("-D${ext_flag}=0")
        fi
    done
    local objs=()
    local pids=()
    for s in "${srcs[@]}"; do
        local bn
        bn=$(basename "$s" .cpp)
        local extra=()
        [[ "$bn" == "kv_b3_codec" ]] && extra=(-O3)
        c++ -std=c++17 -Wall -Wextra -Wpedantic $flags ${extra[@]+"${extra[@]}"} "${inc[@]}" -c "$s" -o "$out_dir/${bn}.o" &
        pids+=($!)
        objs+=("$out_dir/${bn}.o")
        if [[ ${#pids[@]} -ge $(ppr_nproc) ]]; then
            wait "${pids[0]}"
            pids=("${pids[@]:1}")
        fi
    done
    local pid
    for pid in ${pids[@]+"${pids[@]}"}; do
        wait "$pid"
    done
    local lib="$out_dir/libppr_san.a"
    ar rcs "$lib" "${objs[@]}"
    for t in \
        test_runtime_config.cpp \
        test_spec_and_batch_controls.cpp \
        test_kv_budget_and_elastic.cpp \
        test_kv_b3_and_spill.cpp \
        test_streaming_kv.cpp \
        test_aos_and_hotspot.cpp; do
        local bn
        bn=$(basename "$t" .cpp)
        c++ -std=c++17 -Wall -Wextra -Wpedantic $flags "${inc[@]}" \
            "$project/tests/$t" "$lib" \
            "$ggml_base_lib" -Wl,-rpath,"$lib_dir" -lpthread -ldl \
            -o "$out_dir/$bn"
        if [[ "$tag" == "asan" ]]; then
            if [[ "$(uname -s)" == "Darwin" ]]; then
                ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 "$out_dir/$bn"
            else
                ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 "$out_dir/$bn"
            fi
        else
            TSAN_OPTIONS=halt_on_error=1 "$out_dir/$bn"
        fi
    done
}

run_ctest_normal
if [[ "$mode" == "--all-sanitizers" ]]; then
    run_sanitizer_mode asan "-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer"
    run_sanitizer_mode tsan "-O1 -g -fsanitize=thread -fno-omit-frame-pointer"
    echo "ALL 18 PPR CTEST + ASAN/UBSAN/LSAN + TSAN SUITES PASSED!"
fi
