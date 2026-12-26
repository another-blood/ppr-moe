cmake_minimum_required(VERSION 3.20)
project(PPR LANGUAGES C CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_SYSTEM_NAME STREQUAL "Android" AND NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND NOT CMAKE_SYSTEM_NAME STREQUAL "Windows")
    message(FATAL_ERROR "This implementation requires Linux, Android, macOS (Darwin), or Windows")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(PPR_LLAMA_SOURCE "" CACHE PATH "Prepared pinned llama.cpp checkout")
set(PPR_ENGINE_COMMIT "" CACHE STRING "Pinned llama.cpp engine commit")
set(PPR_ENGINE_TREE "" CACHE STRING "Verified llama.cpp engine tree hash")
set(PPR_ADAPTER_PATCH_SHA256 "" CACHE STRING "Adapter patch SHA-256 digest")
set(PPR_BUILD_TARGET "" CACHE STRING "Normalized PPR build target identifier")
set(PPR_GGML_EXT_REQUEST "" CACHE STRING "Requested build-time ggml-ext selector expression")
set(PPR_GGML_EXT_DEFAULT_TABLE_VERSION "" CACHE STRING "Version of the target ggml-ext default table")
set(PPR_GGML_EXT_RESOLVED "" CACHE STRING "Canonical resolved ggml-ext token list")
option(PPR_ON_DEMAND "Enable the Qwen3 CPU on-demand adapter" OFF)
option(PPR_HIP "Enable AMD ROCm/HIP DeviceSlotBackend" OFF)
option(PPR_VULKAN "Enable Vulkan DeviceSlotBackend" OFF)
option(PPR_CUDA "Enable NVIDIA CUDA DeviceSlotBackend" OFF)

# Optional compile-time ggml extension flags (all OFF by default = strict 0 ggml/ diff mainline).
# Primary axis: common vs per-backend; secondary axis: sched_mem vs ops (common ops forbidden).
option(PPR_GGML_EXT_COMMON_SCHED "Enable optional ggml common scheduler hooks (ggml-ext/common, sched_mem)" OFF)
option(PPR_GGML_EXT_HIP_ASYNC_H2D "Enable optional HIP dual-stream async H2D (ggml-ext/backends/hip, sched_mem)" OFF)
option(PPR_GGML_EXT_CUDA_ASYNC_H2D "Enable optional CUDA dual-stream async H2D (ggml-ext/backends/cuda, sched_mem)" OFF)
option(PPR_GGML_EXT_VULKAN_ASYNC_H2D "Enable optional Vulkan transfer-queue async H2D (ggml-ext/backends/vulkan, sched_mem)" OFF)
option(PPR_GGML_EXT_VULKAN_ADRENO_Q4K "Enable optional Vulkan Adreno Q4_K workaround (ggml-ext/backends/vulkan, ops)" OFF)
option(PPR_GGML_EXT_HIP_KV_QUANT_WARM "Enable optional HIP quantized warm KV gather kernel (ggml-ext/backends/hip, ops)" OFF)
option(PPR_GGML_EXT_CUDA_KV_QUANT_WARM "Enable optional CUDA quantized warm KV gather kernel (ggml-ext/backends/cuda, ops)" OFF)
option(PPR_GGML_EXT_HIP_FATTN_KV_ROWS "Enable optional HIP FlashAttention kv_rows indirection kernel (ggml-ext/backends/hip, ops)" OFF)
option(PPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK "Enable optional HIP FlashAttention bias_indexed multi-stream scan_mask (ggml-ext/backends/hip, ops)" OFF)
option(PPR_GGML_EXT_HIP_RDNA3_MMVQ "Enable optional HIP RDNA3/RDNA3.5 MMVQ multi-token tuning & Q4_K/Q5_K 32-bit scales fix (ggml-ext/backends/hip, ops)" OFF)
option(PPR_GGML_EXT_VULKAN_INKLING2_FUSION "Enable optional Vulkan Inkling-2 fused compute shaders (ggml-ext/backends/vulkan, ops)" OFF)
option(PPR_GGML_EXT_VULKAN_KV_QUANT_WARM "Enable optional Vulkan quantized warm KV gather kernel (ggml-ext/backends/vulkan, ops)" OFF)
option(PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH "Enable optional Vulkan MUL_MAT_ID small-batch coalesced dispatch & mul fusion (ggml-ext/backends/vulkan, ops)" OFF)
option(PPR_GGML_EXT_METAL_TOP_K_ROWS "Enable optional Metal native ggml_internal_top_k_rows sparse attention row-list kernel (ggml-ext/backends/metal, ops)" OFF)

if((PPR_GGML_EXT_COMMON_SCHED OR PPR_GGML_EXT_HIP_ASYNC_H2D OR PPR_GGML_EXT_CUDA_ASYNC_H2D OR
    PPR_GGML_EXT_VULKAN_ASYNC_H2D OR PPR_GGML_EXT_VULKAN_ADRENO_Q4K OR PPR_GGML_EXT_VULKAN_INKLING2_FUSION OR
    PPR_GGML_EXT_VULKAN_KV_QUANT_WARM OR PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH OR
    PPR_GGML_EXT_HIP_KV_QUANT_WARM OR PPR_GGML_EXT_CUDA_KV_QUANT_WARM OR
    PPR_GGML_EXT_HIP_FATTN_KV_ROWS OR PPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK OR PPR_GGML_EXT_HIP_RDNA3_MMVQ OR
    PPR_GGML_EXT_METAL_TOP_K_ROWS) AND NOT PPR_ON_DEMAND)
    message(FATAL_ERROR "Enabling any PPR_GGML_EXT_* flag requires PPR_ON_DEMAND=ON")
endif()
if(PPR_GGML_EXT_HIP_ASYNC_H2D AND NOT PPR_HIP)
    message(FATAL_ERROR "PPR_GGML_EXT_HIP_ASYNC_H2D=ON requires PPR_HIP=ON")
endif()
if(PPR_GGML_EXT_CUDA_ASYNC_H2D AND NOT PPR_CUDA)
    message(FATAL_ERROR "PPR_GGML_EXT_CUDA_ASYNC_H2D=ON requires PPR_CUDA=ON")
endif()
if(PPR_GGML_EXT_VULKAN_ASYNC_H2D AND NOT PPR_VULKAN)
    message(FATAL_ERROR "PPR_GGML_EXT_VULKAN_ASYNC_H2D=ON requires PPR_VULKAN=ON")
endif()
if(PPR_GGML_EXT_METAL_TOP_K_ROWS AND NOT APPLE)
    message(FATAL_ERROR "PPR_GGML_EXT_METAL_TOP_K_ROWS=ON requires macOS/Apple Silicon (APPLE)")
endif()
if(PPR_GGML_EXT_VULKAN_ADRENO_Q4K AND NOT PPR_VULKAN)
    message(FATAL_ERROR "PPR_GGML_EXT_VULKAN_ADRENO_Q4K=ON requires PPR_VULKAN=ON")
endif()
if(PPR_GGML_EXT_VULKAN_INKLING2_FUSION AND NOT PPR_VULKAN)
    message(FATAL_ERROR "PPR_GGML_EXT_VULKAN_INKLING2_FUSION=ON requires PPR_VULKAN=ON")
endif()
if(PPR_GGML_EXT_VULKAN_KV_QUANT_WARM AND NOT PPR_VULKAN)
    message(FATAL_ERROR "PPR_GGML_EXT_VULKAN_KV_QUANT_WARM=ON requires PPR_VULKAN=ON")
endif()
if(PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH AND NOT PPR_VULKAN)
    message(FATAL_ERROR "PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH=ON requires PPR_VULKAN=ON")
endif()
if(PPR_GGML_EXT_HIP_KV_QUANT_WARM AND NOT PPR_HIP)
    message(FATAL_ERROR "PPR_GGML_EXT_HIP_KV_QUANT_WARM=ON requires PPR_HIP=ON")
endif()
if(PPR_GGML_EXT_CUDA_KV_QUANT_WARM AND NOT PPR_CUDA)
    message(FATAL_ERROR "PPR_GGML_EXT_CUDA_KV_QUANT_WARM=ON requires PPR_CUDA=ON")
endif()
if(PPR_GGML_EXT_HIP_FATTN_KV_ROWS AND NOT PPR_HIP)
    message(FATAL_ERROR "PPR_GGML_EXT_HIP_FATTN_KV_ROWS=ON requires PPR_HIP=ON")
endif()
if(PPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK AND NOT PPR_HIP)
    message(FATAL_ERROR "PPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK=ON requires PPR_HIP=ON")
endif()
if(PPR_GGML_EXT_HIP_RDNA3_MMVQ AND NOT PPR_HIP)
    message(FATAL_ERROR "PPR_GGML_EXT_HIP_RDNA3_MMVQ=ON requires PPR_HIP=ON")
endif()

if(NOT EXISTS "${PPR_LLAMA_SOURCE}/src/ppr-trace.cpp" OR NOT PPR_ENGINE_COMMIT OR NOT PPR_ENGINE_TREE)
    message(FATAL_ERROR "Use scripts/build-linux-*, scripts/build-macos, or scripts/build-android to prepare the engine and configure the build")
endif()

add_subdirectory("${PPR_LLAMA_SOURCE}" llama)

if(PPR_GGML_EXT_METAL_TOP_K_ROWS AND NOT GGML_METAL)
    message(FATAL_ERROR "PPR_GGML_EXT_METAL_TOP_K_ROWS=ON requires GGML_METAL=ON")
endif()

find_package(Threads REQUIRED)
add_library(ppr-source-iface INTERFACE)
target_include_directories(ppr-source-iface INTERFACE include)
target_compile_definitions(ppr-source-iface INTERFACE
    PPR_GGML_EXT_COMMON_SCHED=$<BOOL:${PPR_GGML_EXT_COMMON_SCHED}>
    PPR_GGML_EXT_HIP_ASYNC_H2D=$<BOOL:${PPR_GGML_EXT_HIP_ASYNC_H2D}>
    PPR_GGML_EXT_CUDA_ASYNC_H2D=$<BOOL:${PPR_GGML_EXT_CUDA_ASYNC_H2D}>
    PPR_GGML_EXT_VULKAN_ASYNC_H2D=$<BOOL:${PPR_GGML_EXT_VULKAN_ASYNC_H2D}>
    PPR_GGML_EXT_VULKAN_ADRENO_Q4K=$<BOOL:${PPR_GGML_EXT_VULKAN_ADRENO_Q4K}>
    PPR_GGML_EXT_VULKAN_INKLING2_FUSION=$<BOOL:${PPR_GGML_EXT_VULKAN_INKLING2_FUSION}>
    PPR_GGML_EXT_VULKAN_KV_QUANT_WARM=$<BOOL:${PPR_GGML_EXT_VULKAN_KV_QUANT_WARM}>
    PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH=$<BOOL:${PPR_GGML_EXT_VULKAN_MMID_SMALL_BATCH}>
    PPR_GGML_EXT_HIP_KV_QUANT_WARM=$<BOOL:${PPR_GGML_EXT_HIP_KV_QUANT_WARM}>
    PPR_GGML_EXT_CUDA_KV_QUANT_WARM=$<BOOL:${PPR_GGML_EXT_CUDA_KV_QUANT_WARM}>
    PPR_GGML_EXT_HIP_FATTN_KV_ROWS=$<BOOL:${PPR_GGML_EXT_HIP_FATTN_KV_ROWS}>
    PPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK=$<BOOL:${PPR_GGML_EXT_HIP_FATTN_BIAS_SCAN_MASK}>
    PPR_GGML_EXT_HIP_RDNA3_MMVQ=$<BOOL:${PPR_GGML_EXT_HIP_RDNA3_MMVQ}>
    PPR_GGML_EXT_METAL_TOP_K_ROWS=$<BOOL:${PPR_GGML_EXT_METAL_TOP_K_ROWS}>
    PPR_BUILD_ENGINE_COMMIT="${PPR_ENGINE_COMMIT}"
    PPR_BUILD_ENGINE_TREE="${PPR_ENGINE_TREE}"
    PPR_BUILD_ADAPTER_PATCH_SHA256="${PPR_ADAPTER_PATCH_SHA256}"
    PPR_BUILD_TARGET="${PPR_BUILD_TARGET}"
    PPR_BUILD_EXT_REQUEST="${PPR_GGML_EXT_REQUEST}"
    PPR_BUILD_EXT_DEFAULT_TABLE_VERSION="${PPR_GGML_EXT_DEFAULT_TABLE_VERSION}")
target_link_libraries(ppr-source-iface INTERFACE ggml-base Threads::Threads)
if(WIN32)
    target_link_libraries(ppr-source-iface INTERFACE advapi32 dxgi)
endif()

add_library(ppr-source-obj OBJECT src/aos_sidecar.cpp src/expert_source.cpp src/expert_buffer.cpp src/expert_prefetch.cpp
    src/expert_residency.cpp src/slot_pool.cpp src/runtime_config.cpp src/startup_capacity.cpp
    src/execution_facts.cpp src/execution_ledger.cpp src/instance_dispatch.cpp src/pass_registry.cpp src/toml_config.cpp src/rule_engine.cpp src/pass_planner.cpp src/pass_composition.cpp src/action_contracts.cpp src/pass_joint_solver.cpp src/hot_switch_controller.cpp src/runtime_coordinator.cpp src/desktop_budget.cpp
    src/io_uring_ring.cpp src/batch_io_uring.cpp
    src/device_backend.cpp src/pinned_ring.cpp src/device_slot_pool.cpp
    src/hip_device_backend.cpp src/vulkan_device_backend.cpp src/cuda_device_backend.cpp
    src/kv_budget_broker.cpp src/kv_spill_arena.cpp src/kv_prefix_index.cpp src/kv_paged_pool.cpp src/kv_page_swap.cpp src/kv_b3_codec.cpp src/kv_streaming_pool.cpp src/elastic_kv_tail.cpp src/hotspot_profile.cpp src/spec_adaptive_draft.cpp src/slot_microbatch_sched.cpp src/sha256_port.cpp)
set_target_properties(ppr-source-obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(ppr-source-obj PRIVATE -Wall -Wextra -Wpedantic)
# Route 1: Single portable binary — NEVER pass -mavx2/-mf16c at compile time (prevents SIGILL on
# Ivy Bridge & restricted KVM/cloud VMs). Hot SIMD kernels in kv_b3_codec.cpp use per-function
# __attribute__((target(...))) + std::call_once runtime dispatch via __builtin_cpu_supports().
set_source_files_properties(src/kv_b3_codec.cpp PROPERTIES COMPILE_OPTIONS "-O3")
target_link_libraries(ppr-source-obj PRIVATE ppr-source-iface)

if(PPR_HIP)
    find_package(hip CONFIG QUIET PATHS /opt/rocm/lib/cmake/hip /opt/rocm)
    if(hip_FOUND)
        target_link_libraries(ppr-source-iface INTERFACE hip::host)
    else()
        find_path(PPR_HIP_INCLUDE_DIR hip/hip_runtime_api.h PATHS /opt/rocm/include /usr/include)
        find_library(PPR_HIP_LIBRARY amdhip64 PATHS /opt/rocm/lib /usr/lib /usr/lib/x86_64-linux-gnu)
        if(NOT PPR_HIP_INCLUDE_DIR OR NOT PPR_HIP_LIBRARY)
            message(FATAL_ERROR "PPR_HIP=ON requested, but ROCm/HIP headers or libamdhip64 were not found")
        endif()
        target_include_directories(ppr-source-obj PRIVATE "${PPR_HIP_INCLUDE_DIR}")
        target_link_libraries(ppr-source-iface INTERFACE "${PPR_HIP_LIBRARY}")
    endif()
    target_compile_definitions(ppr-source-obj PRIVATE PPR_HIP_ENABLED=1 __HIP_PLATFORM_AMD__=1)
endif()

if(PPR_VULKAN)
    find_package(Vulkan REQUIRED)
    target_link_libraries(ppr-source-iface INTERFACE Vulkan::Vulkan)
    target_compile_definitions(ppr-source-obj PRIVATE PPR_VULKAN_ENABLED=1)
endif()

if(PPR_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(ppr-source-iface INTERFACE CUDA::cudart)
    target_compile_definitions(ppr-source-obj PRIVATE PPR_CUDA_ENABLED=1)
endif()

add_library(ppr-source STATIC $<TARGET_OBJECTS:ppr-source-obj>)
target_link_libraries(ppr-source PUBLIC ppr-source-iface)

if(BUILD_SHARED_LIBS)
    add_library(ppr-core SHARED $<TARGET_OBJECTS:ppr-source-obj>)
    set_target_properties(ppr-core PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
    target_link_libraries(ppr-core PUBLIC ppr-source-iface)
    set(PPR_RUNTIME_LIB ppr-core)
else()
    set(PPR_RUNTIME_LIB ppr-source)
endif()

if(PPR_ON_DEMAND)
    target_sources(llama PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/ggml_ext_bridge.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/llama_ondemand.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/llama_hetero.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/llama_hetero_dispatch.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/llama_hetero_io.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/llama_hetero_cold_cpu.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/llama_hetero_elastic.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/llama_hetero_stats.cpp")
    target_link_libraries(llama PRIVATE ${PPR_RUNTIME_LIB} ggml-cpu ${CMAKE_DL_LIBS})
    if(TARGET server-context)
        target_link_libraries(server-context PRIVATE ${PPR_RUNTIME_LIB})
        target_compile_definitions(server-context PRIVATE PPR_ON_DEMAND=1)
    endif()
    if(TARGET llama-server-impl)
        target_link_libraries(llama-server-impl PRIVATE ${PPR_RUNTIME_LIB})
        target_compile_definitions(llama-server-impl PRIVATE PPR_ON_DEMAND=1)
    endif()
    if(TARGET llama-cli-impl)
        target_link_libraries(llama-cli-impl PRIVATE ${PPR_RUNTIME_LIB})
        target_compile_definitions(llama-cli-impl PRIVATE PPR_ON_DEMAND=1)
    endif()
endif()

add_executable(ppr-inspect src/inspect.cpp)
target_link_libraries(ppr-inspect PRIVATE ppr-source)
target_compile_options(ppr-inspect PRIVATE -Wall -Wextra -Wpedantic)

add_executable(ppr-typec-probe src/typec_probe.cpp)
target_link_libraries(ppr-typec-probe PRIVATE ppr-source)
target_compile_options(ppr-typec-probe PRIVATE -Wall -Wextra -Wpedantic)

add_executable(ppr-pack-aos src/pack_aos.cpp)
target_link_libraries(ppr-pack-aos PRIVATE ppr-source)
target_compile_options(ppr-pack-aos PRIVATE -Wall -Wextra -Wpedantic)

option(PPR_BUILD_TESTS "Build PPR zero-model CTest regression suite" OFF)
if(PPR_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
