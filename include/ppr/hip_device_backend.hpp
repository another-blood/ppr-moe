#pragma once

#include "ppr/device_backend.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace ppr {

struct HipDeviceConfig {
    // Explicit HIP device index (default 0). Implicit multi-GPU selection is forbidden.
    std::int32_t device_index = 0;
    // Hard per-chunk VRAM allocation cap (<= 4 GiB prevents GTT spill and matches Vulkan).
    std::uint64_t max_chunk_bytes = kDefaultMaxDeviceChunkBytes;
    // Controls desktop/Wayland VRAM avoidance (auto = probe CLI vs GUI at startup).
    DesktopVramGuardMode desktop_guard = DesktopVramGuardMode::auto_detect;
    // Live free-VRAM guard checked BEFORE every hipMalloc (0 = auto from desktop_guard:
    // 512 MiB on desktop, 128 MiB in headless CLI).
    std::uint64_t min_free_vram_guard_bytes = 0;
    // Pre-allocated hipEventDisableTiming ring size (power of two, 0 per-token event allocs).
    std::size_t event_ring_size = 256;
    // Integrated/low-CU iGPUs (e.g. 2 CU Raphael gfx1036) are rejected unless explicitly enabled.
    bool allow_integrated_gpu = false;
};

// Returns true if this PPR build includes compiled AMD ROCm/HIP backend support (PPR_HIP=ON).
bool hip_device_backend_available() noexcept;

// Creates a DeviceSlotBackend backed by AMD ROCm/HIP on the explicitly selected device.
// Throws Error(Failure::unsupported) if PPR was built without PPR_HIP=ON or if the target
// device is an integrated GPU and allow_integrated_gpu == false.
std::shared_ptr<DeviceSlotBackend> create_hip_device_backend(const HipDeviceConfig & config = {});

} // namespace ppr
