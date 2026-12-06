cmake_minimum_required(VERSION 3.20)
project(PPR LANGUAGES C CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_SYSTEM_NAME STREQUAL "Android" AND NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    message(FATAL_ERROR "This implementation requires Linux, Android, or macOS (Darwin)")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(PPR_LLAMA_SOURCE "" CACHE PATH "Prepared pinned llama.cpp checkout")
option(PPR_ON_DEMAND "Enable the Qwen3 CPU on-demand adapter" OFF)
option(PPR_HIP "Enable AMD ROCm/HIP DeviceSlotBackend" OFF)
option(PPR_VULKAN "Enable Vulkan DeviceSlotBackend" OFF)
option(PPR_CUDA "Enable NVIDIA CUDA DeviceSlotBackend" OFF)
option(PPR_PORTABLE_DEPS "Use portable SHA-256 and SQLite amalgamation instead of system OpenSSL/SQLite3" ${ANDROID})
set(PPR_SQLITE_DIR "" CACHE PATH "Directory containing sqlite3.c and sqlite3.h when PPR_PORTABLE_DEPS=ON")

if(NOT EXISTS "${PPR_LLAMA_SOURCE}/src/ppr-trace.cpp" OR NOT PPR_ENGINE_COMMIT OR NOT PPR_ENGINE_TREE)
    message(FATAL_ERROR "Use scripts/build-linux-*, scripts/build-macos, or scripts/build-android to prepare the engine and configure the build")
endif()

add_subdirectory("${PPR_LLAMA_SOURCE}" llama)

find_package(Threads REQUIRED)
add_library(ppr-source STATIC src/expert_source.cpp src/expert_buffer.cpp src/expert_prefetch.cpp
    src/expert_residency.cpp src/slot_pool.cpp src/runtime_config.cpp src/startup_capacity.cpp
    src/router_signal.cpp src/linear_predictor.cpp src/ss_prefetch.cpp
    src/io_uring_ring.cpp src/batch_io_uring.cpp
    src/device_backend.cpp src/pinned_ring.cpp src/device_slot_pool.cpp
    src/hip_device_backend.cpp src/vulkan_device_backend.cpp src/cuda_device_backend.cpp)
set_target_properties(ppr-source PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(ppr-source PUBLIC include)
target_compile_options(ppr-source PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(ppr-source PUBLIC ggml-base Threads::Threads)

if(PPR_HIP)
    find_package(hip CONFIG QUIET PATHS /opt/rocm/lib/cmake/hip /opt/rocm)
    if(hip_FOUND)
        target_link_libraries(ppr-source PUBLIC hip::host)
    else()
        find_path(PPR_HIP_INCLUDE_DIR hip/hip_runtime_api.h PATHS /opt/rocm/include /usr/include)
        find_library(PPR_HIP_LIBRARY amdhip64 PATHS /opt/rocm/lib /usr/lib /usr/lib/x86_64-linux-gnu)
        if(NOT PPR_HIP_INCLUDE_DIR OR NOT PPR_HIP_LIBRARY)
            message(FATAL_ERROR "PPR_HIP=ON requested, but ROCm/HIP headers or libamdhip64 were not found")
        endif()
        target_include_directories(ppr-source PRIVATE "${PPR_HIP_INCLUDE_DIR}")
        target_link_libraries(ppr-source PUBLIC "${PPR_HIP_LIBRARY}")
    endif()
    target_compile_definitions(ppr-source PRIVATE PPR_HIP_ENABLED=1 __HIP_PLATFORM_AMD__=1)
endif()

if(PPR_VULKAN)
    find_package(Vulkan REQUIRED)
    target_link_libraries(ppr-source PUBLIC Vulkan::Vulkan)
    target_compile_definitions(ppr-source PRIVATE PPR_VULKAN_ENABLED=1)
endif()

if(PPR_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(ppr-source PUBLIC CUDA::cudart)
    target_compile_definitions(ppr-source PRIVATE PPR_CUDA_ENABLED=1)
endif()

if(PPR_ON_DEMAND)
    target_sources(llama PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/llama_ondemand.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/llama_hetero.cpp")
    target_link_libraries(llama PRIVATE ppr-source ggml-cpu ${CMAKE_DL_LIBS})
endif()

add_executable(ppr-inspect src/inspect.cpp)
target_link_libraries(ppr-inspect PRIVATE ppr-source)
target_compile_options(ppr-inspect PRIVATE -Wall -Wextra -Wpedantic)

add_executable(ppr-typec-probe src/typec_probe.cpp)
target_link_libraries(ppr-typec-probe PRIVATE ppr-source)
target_compile_options(ppr-typec-probe PRIVATE -Wall -Wextra -Wpedantic)

if(PPR_PORTABLE_DEPS)
    set(_ppr_sqlite_dir "${PPR_SQLITE_DIR}")
    if(NOT _ppr_sqlite_dir AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/sqlite/sqlite3.c")
        set(_ppr_sqlite_dir "${CMAKE_CURRENT_SOURCE_DIR}/third_party/sqlite")
    endif()
    if(NOT EXISTS "${_ppr_sqlite_dir}/sqlite3.c" OR NOT EXISTS "${_ppr_sqlite_dir}/sqlite3.h")
        message(FATAL_ERROR "PPR_PORTABLE_DEPS=ON requires sqlite3.c and sqlite3.h in PPR_SQLITE_DIR (use scripts/build-android)")
    endif()
    add_library(ppr-sqlite STATIC "${_ppr_sqlite_dir}/sqlite3.c")
    set_target_properties(ppr-sqlite PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(ppr-sqlite PUBLIC "${_ppr_sqlite_dir}")
    target_compile_definitions(ppr-sqlite PRIVATE SQLITE_THREADSAFE=1 SQLITE_OMIT_LOAD_EXTENSION=1
        SQLITE_OMIT_DEPRECATED=1 SQLITE_DEFAULT_SYNCHRONOUS=3)
    target_compile_options(ppr-sqlite PRIVATE -w)
    set(PPR_RUNTIME_LIBS ppr-sqlite)
    set(_ppr_use_portable_sha256 ON)
elseif(APPLE)
    find_package(SQLite3 REQUIRED)
    set(PPR_RUNTIME_LIBS SQLite::SQLite3)
    set(_ppr_use_portable_sha256 ON)
else()
    find_package(OpenSSL QUIET COMPONENTS Crypto)
    find_package(SQLite3 REQUIRED)
    if(OpenSSL_FOUND)
        set(PPR_RUNTIME_LIBS OpenSSL::Crypto SQLite::SQLite3)
        set(_ppr_use_portable_sha256 OFF)
    else()
        message(STATUS "OpenSSL Crypto not found; using built-in portable SHA-256")
        set(PPR_RUNTIME_LIBS SQLite::SQLite3)
        set(_ppr_use_portable_sha256 ON)
    endif()
endif()
add_library(ppr-runtime STATIC src/recovery.cpp src/route_history.cpp src/prediction.cpp src/tiny_gru.cpp src/gru_artifact.cpp src/route_predictor.cpp
    src/training.cpp src/training_control.cpp src/training_files.cpp)
set_target_properties(ppr-runtime PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(ppr-runtime PUBLIC include)
if(_ppr_use_portable_sha256)
    target_sources(ppr-runtime PRIVATE src/sha256_port.cpp)
    target_compile_definitions(ppr-runtime PUBLIC PPR_PORTABLE_SHA256=1)
endif()
target_link_libraries(ppr-runtime PUBLIC ppr-source ${PPR_RUNTIME_LIBS})
target_compile_options(ppr-runtime PRIVATE -Wall -Wextra -Wpedantic)

add_executable(ppr-replay src/replay.cpp)
if(PPR_ON_DEMAND)
    target_sources(ppr-replay PRIVATE src/replay_candidates.cpp)
    target_link_libraries(ppr-replay PRIVATE ggml-cpu)
endif()
target_link_libraries(ppr-replay PRIVATE ppr-source ppr-runtime llama ${CMAKE_DL_LIBS})
target_compile_options(ppr-replay PRIVATE -Wall -Wextra -Wpedantic)
target_compile_definitions(ppr-replay PRIVATE
    PPR_ENGINE_COMMIT="${PPR_ENGINE_COMMIT}"
    PPR_ENGINE_TREE="${PPR_ENGINE_TREE}"
    PPR_ADAPTER_PATCH_SHA256="${PPR_ADAPTER_PATCH_SHA256}"
    PPR_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    PPR_ON_DEMAND=$<BOOL:${PPR_ON_DEMAND}>)

add_executable(ppr-train src/train_cli.cpp)
target_link_libraries(ppr-train PRIVATE ppr-source ppr-runtime)
target_compile_options(ppr-train PRIVATE -Wall -Wextra -Wpedantic)
