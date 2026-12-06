#pragma once

#include "ppr/device_backend.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ppr {

struct CudaDeviceConfig {
    // Explicit CUDA device index (default 0).
    std::int32_t device_index = 0;
    // Hard per-chunk VRAM allocation cap (<= 4 GiB matches HIP/Vulkan).
    std::uint64_t max_chunk_bytes = kDefaultMaxDeviceChunkBytes;
    // Controls desktop/Wayland VRAM avoidance (auto = probe CLI vs GUI at startup).
    DesktopVramGuardMode desktop_guard = DesktopVramGuardMode::auto_detect;
    // Live free-VRAM guard checked BEFORE every cudaMalloc (0 = auto from desktop_guard:
    // 512 MiB on desktop, 128 MiB in headless CLI).
    std::uint64_t min_free_vram_guard_bytes = 0;
    // Pre-allocated cudaEventDisableTiming ring size (power of two, 0 per-token event allocs).
    std::size_t event_ring_size = 256;
    // Integrated/low-SM iGPUs (e.g. <= 4 SMs) are rejected unless explicitly enabled.
    bool allow_integrated_gpu = false;
};

struct CudaDeviceSummary {
    DeviceInfo info;
    int compute_major = 0;
    int compute_minor = 0;
    double approx_mem_bandwidth_gbps = 0.0;
};

// Returns true if this PPR build includes compiled NVIDIA CUDA backend support (PPR_CUDA=ON).
bool cuda_device_backend_available() noexcept;

// Returns the number of visible CUDA devices (0 if unavailable).
int cuda_device_count() noexcept;

// Enumerates all visible CUDA devices with topology, compute capability, and memory bandwidth.
std::vector<CudaDeviceSummary> enumerate_cuda_devices();

// Probes CUDA P2P capability between two device indices (returns false if unavailable or unsupported).
bool cuda_can_access_peer(int src_device, int dst_device) noexcept;

// Creates a DeviceSlotBackend backed by NVIDIA CUDA Runtime on the explicitly selected device.
// Throws Error(Failure::unsupported) if PPR was built without PPR_CUDA=ON or if the target
// device is a weak integrated GPU and allow_integrated_gpu == false.
std::shared_ptr<DeviceSlotBackend> create_cuda_device_backend(const CudaDeviceConfig & config = {});

} // namespace ppr
