#pragma once

#include "ppr/device_backend.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>

namespace ppr {

struct VulkanDeviceConfig {
    // Explicit Vulkan physical device index (>= 0), or -1 to auto-select the best
    // eligible GPU (prefers discrete_gpu, then strong_uma_gpu; rejects CPU/llvmpipe
    // and weak_igpu).
    std::int32_t device_index = -1;
    // Hard per-chunk allocation cap (clamped to min(maxMemoryAllocationSize, 4 GiB - 4)).
    std::uint64_t max_chunk_bytes = kDefaultMaxDeviceChunkBytes;
    // Controls desktop/Wayland VRAM avoidance (auto = probe CLI vs GUI at startup).
    DesktopVramGuardMode desktop_guard = DesktopVramGuardMode::auto_detect;
    // Live free-memory guard checked BEFORE every vkAllocateMemory (0 = auto from desktop_guard).
    std::uint64_t min_free_vram_guard_bytes = 0;
    // Weak display-only iGPUs (e.g. 2 CU Raphael) and CPU/software devices (llvmpipe)
    // are rejected fail-closed unless explicitly allowed.
    bool allow_weak_igpu = false;
};

// Returns true if this PPR build includes compiled Vulkan backend support (PPR_VULKAN=ON).
bool vulkan_device_backend_available() noexcept;

// Queries the safe maximum single-tensor storage buffer size for the target Vulkan device
// (min of maxStorageBufferRange, maxMemoryAllocationSize, and 4 GiB - 4). Matches by PCI bus ID
// or device description when provided, falling back to the conservative minimum across eligible
// Vulkan GPUs when device order is ambiguous (e.g. under GGML_VK_VISIBLE_DEVICES). Returns 0 if unavailable.
std::uint64_t vulkan_device_max_storage_buffer_range(std::int32_t device_index = 0,
                                                     std::string_view device_desc = {},
                                                     std::string_view pci_bus_id = {}) noexcept;

// Creates a DeviceSlotBackend backed by Vulkan 1.2 (timeline semaphores,
// VK_EXT_memory_budget live headroom guard, <= 4 GiB - 4 chunked DEVICE_LOCAL buffers,
// and HOST_CACHED pinned staging).
std::shared_ptr<DeviceSlotBackend> create_vulkan_device_backend(const VulkanDeviceConfig & config = {});

} // namespace ppr
