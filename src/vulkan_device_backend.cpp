#include "ppr/vulkan_device_backend.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef PPR_VULKAN_ENABLED
#include <vulkan/vulkan.h>
#endif

namespace ppr {

#ifndef PPR_VULKAN_ENABLED

bool vulkan_device_backend_available() noexcept {
    return false;
}

std::uint64_t vulkan_device_max_storage_buffer_range(std::int32_t,
                                                     std::string_view,
                                                     std::string_view) noexcept {
    return 0;
}

std::shared_ptr<DeviceSlotBackend> create_vulkan_device_backend(const VulkanDeviceConfig &) {
    throw Error(Failure::unsupported,
                "Vulkan backend is not compiled into this PPR build (reconfigure with -DPPR_VULKAN=ON)");
}

#else

namespace {

constexpr std::uint64_t kVulkanMaxChunkHardCap = 0xfffffffcULL; // 4 GiB - 4 (Vulkan 32-bit range safe)
constexpr std::uint64_t kStrongUmaMinHeapBytes = 4ULL * 1024 * 1024 * 1024;

std::string to_lower_copy(std::string_view s) {
    std::string out(s.size(), '\0');
    for (std::size_t i = 0; i < s.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    return out;
}

bool is_known_weak_igpu_name(std::string_view name) {
    const auto lower = to_lower_copy(name);
    // Known 2-CU desktop display iGPUs (e.g. Ryzen 7000/9000 Raphael / Granite Ridge)
    // and software rasterizers that should never be selected as compute accelerators.
    return lower.find("raphael") != std::string::npos ||
           lower.find("mendocino") != std::string::npos ||
           lower.find("llvmpipe") != std::string::npos ||
           lower.find("lavapipe") != std::string::npos ||
           lower.find("swiftshader") != std::string::npos;
}

std::string vk_result_name(VkResult r) {
    switch (r) {
        case VK_SUCCESS: return "VK_SUCCESS";
        case VK_NOT_READY: return "VK_NOT_READY";
        case VK_TIMEOUT: return "VK_TIMEOUT";
        case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
        case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
        case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
        case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
        case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
        case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
        case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
        default: return "VkResult(" + std::to_string(static_cast<int>(r)) + ")";
    }
}

void vk_check(VkResult r, const char * op, Failure fail = Failure::io) {
    if (r != VK_SUCCESS) {
        throw Error(fail, std::string("Vulkan ") + op + " failed: " + vk_result_name(r));
    }
}

struct PhysicalCandidate {
    std::int32_t index = -1;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mem_props{};
    bool has_memory_budget = false;
    bool has_pci_bus_info = false;
    bool has_timeline_semaphore = false;
    std::string pci_bus_id;
    std::uint64_t device_local_total = 0;
    std::uint64_t device_local_free = 0;
    std::uint64_t max_alloc_size = kVulkanMaxChunkHardCap;
    std::uint32_t queue_family_index = UINT32_MAX;
    DeviceTopologyClass topology = DeviceTopologyClass::unknown;
};

bool has_extension(const std::vector<VkExtensionProperties> & exts, const char * name) {
    for (const auto & e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) {
            return true;
        }
    }
    return false;
}

std::uint64_t query_device_local_free(VkPhysicalDevice phys,
                                      const VkPhysicalDeviceMemoryProperties & mem_props,
                                      bool has_budget,
                                      bool is_discrete_gpu,
                                      const std::string & pci_bus_id,
                                      std::uint64_t expected_total) noexcept {
    std::uint64_t api_free = 0;
    if (has_budget) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
        budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceMemoryProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        props2.pNext = &budget;
        vkGetPhysicalDeviceMemoryProperties2(phys, &props2);
        for (std::uint32_t h = 0; h < props2.memoryProperties.memoryHeapCount; ++h) {
            if (props2.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                const std::uint64_t b = budget.heapBudget[h];
                const std::uint64_t u = budget.heapUsage[h];
                if (b > u) {
                    api_free += (b - u);
                }
            }
        }
    } else {
        for (std::uint32_t h = 0; h < mem_props.memoryHeapCount; ++h) {
            if (mem_props.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                api_free += mem_props.memoryHeaps[h].size;
            }
        }
    }

    // Cross-check Linux DRM sysfs ONLY on discrete GPUs (on UMA/iGPUs, DRM mem_info_vram_total
    // reports the small BIOS carveout rather than the unified memory heap).
    if (is_discrete_gpu) {
        const auto sysfs = query_linux_drm_vram_info(pci_bus_id, expected_total);
        if (sysfs.available && sysfs.free_vram_bytes > 0) {
            return api_free > 0 ? std::min(api_free, sysfs.free_vram_bytes) : sysfs.free_vram_bytes;
        }
    }
    return api_free;
}

PhysicalCandidate inspect_candidate(VkPhysicalDevice phys, std::int32_t idx) {
    PhysicalCandidate c;
    c.index = idx;
    c.phys = phys;
    vkGetPhysicalDeviceProperties(phys, &c.props);
    vkGetPhysicalDeviceMemoryProperties(phys, &c.mem_props);

    std::uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> exts(ext_count);
    if (ext_count > 0) {
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, exts.data());
    }
    c.has_memory_budget = has_extension(exts, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    c.has_pci_bus_info = has_extension(exts, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME);

    // Vulkan 1.2 core provides timeline semaphores and maintenance3 maxMemoryAllocationSize.
    VkPhysicalDeviceMaintenance3Properties maint3{};
    maint3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
    VkPhysicalDevicePCIBusInfoPropertiesEXT pci{};
    pci.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &maint3;
    if (c.has_pci_bus_info) {
        maint3.pNext = &pci;
    }
    vkGetPhysicalDeviceProperties2(phys, &props2);

    if (maint3.maxMemoryAllocationSize > 0) {
        c.max_alloc_size = std::min<std::uint64_t>(maint3.maxMemoryAllocationSize, kVulkanMaxChunkHardCap);
    }
    if (c.props.limits.maxStorageBufferRange > 0) {
        c.max_alloc_size = std::min<std::uint64_t>(c.max_alloc_size, c.props.limits.maxStorageBufferRange);
    }
    if (c.has_pci_bus_info) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%x",
                      pci.pciDomain, pci.pciBus, pci.pciDevice, pci.pciFunction);
        c.pci_bus_id = buf;
    }

    // Check Vulkan 1.2 timeline semaphore support.
    VkPhysicalDeviceTimelineSemaphoreFeatures ts_feat{};
    ts_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
    VkPhysicalDeviceFeatures2 feat2{};
    feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feat2.pNext = &ts_feat;
    vkGetPhysicalDeviceFeatures2(phys, &feat2);
    c.has_timeline_semaphore =
        (c.props.apiVersion >= VK_API_VERSION_1_2) && (ts_feat.timelineSemaphore == VK_TRUE);

    for (std::uint32_t h = 0; h < c.mem_props.memoryHeapCount; ++h) {
        if (c.mem_props.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            c.device_local_total += c.mem_props.memoryHeaps[h].size;
        }
    }
    c.device_local_free = query_device_local_free(
        phys, c.mem_props, c.has_memory_budget,
        c.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
        c.pci_bus_id, c.device_local_total);

    // Find a compute+transfer queue family.
    std::uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qfs.data());
    for (std::uint32_t q = 0; q < qf_count; ++q) {
        if ((qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT) && (qfs[q].queueFlags & VK_QUEUE_TRANSFER_BIT)) {
            c.queue_family_index = q;
            break;
        }
    }
    if (c.queue_family_index == UINT32_MAX) {
        for (std::uint32_t q = 0; q < qf_count; ++q) {
            if (qfs[q].queueFlags & VK_QUEUE_TRANSFER_BIT) {
                c.queue_family_index = q;
                break;
            }
        }
    }

    // Classify topology: discrete_gpu vs strong_uma_gpu vs weak_igpu.
    if (c.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
        c.topology = DeviceTopologyClass::discrete_gpu;
    } else if (c.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
        if (!is_known_weak_igpu_name(c.props.deviceName) &&
            c.device_local_total >= kStrongUmaMinHeapBytes) {
            c.topology = DeviceTopologyClass::strong_uma_gpu;
        } else {
            c.topology = DeviceTopologyClass::weak_igpu;
        }
    } else {
        // CPU (llvmpipe/lavapipe) or virtual GPU: treat as weak_igpu (rejected fail-closed).
        c.topology = DeviceTopologyClass::weak_igpu;
    }

    return c;
}

std::uint32_t find_memory_type(const VkPhysicalDeviceMemoryProperties & mem_props,
                               std::uint32_t type_bits,
                               VkMemoryPropertyFlags required,
                               VkMemoryPropertyFlags preferred = 0) {
    // First pass: required + preferred.
    if (preferred != 0) {
        const VkMemoryPropertyFlags want = required | preferred;
        for (std::uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((type_bits & (1U << i)) &&
                (mem_props.memoryTypes[i].propertyFlags & want) == want) {
                return i;
            }
        }
    }
    // Second pass: required only.
    for (std::uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1U << i)) &&
            (mem_props.memoryTypes[i].propertyFlags & required) == required) {
            return i;
        }
    }
    return UINT32_MAX;
}

class VulkanDeviceSlotBackend final : public DeviceSlotBackend {
public:
    explicit VulkanDeviceSlotBackend(const VulkanDeviceConfig & config) : config_(config) {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "ppr-vulkan";
        app.applicationVersion = VK_MAKE_VERSION(1, 3, 0);
        app.pEngineName = "PPR";
        app.engineVersion = VK_MAKE_VERSION(1, 3, 0);
        app.apiVersion = VK_API_VERSION_1_2;

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        vk_check(vkCreateInstance(&ici, nullptr, &instance_), "vkCreateInstance", Failure::unsupported);

        try {
            init_device();
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~VulkanDeviceSlotBackend() override {
        cleanup();
    }

    VulkanDeviceSlotBackend(const VulkanDeviceSlotBackend &) = delete;
    VulkanDeviceSlotBackend & operator=(const VulkanDeviceSlotBackend &) = delete;

    DeviceInfo query_device_info() const override {
        DeviceInfo info = info_;
        info.free_vram_bytes = query_free_vram_bytes();
        return info;
    }

    std::uint64_t query_free_vram_bytes() const override {
        return query_device_local_free(
            phys_, mem_props_, has_memory_budget_, info_.discrete_gpu,
            info_.pci_bus_id, info_.total_vram_bytes);
    }

    DeviceChunk alloc_device_chunk(std::size_t bytes) override {
        if (bytes == 0) {
            throw Error(Failure::invalid_group, "cannot allocate zero-byte Vulkan device chunk");
        }
        if (bytes > info_.max_chunk_bytes) {
            throw Error(Failure::insufficient_budget,
                        "Vulkan device chunk (" + std::to_string(bytes) +
                            " B) exceeds max_chunk_bytes (" + std::to_string(info_.max_chunk_bytes) + " B)");
        }
        const std::uint64_t live_free = query_free_vram_bytes();
        if (live_free < bytes + min_free_guard_bytes_) {
            throw Error(Failure::insufficient_budget,
                        "Vulkan live free-memory guard rejected chunk allocation (" +
                            std::to_string(bytes / (1024 * 1024)) + " MiB requested, " +
                            std::to_string(live_free / (1024 * 1024)) + " MiB free, guard=" +
                            std::to_string(min_free_guard_bytes_ / (1024 * 1024)) + " MiB)");
        }

        auto rec = std::make_unique<ChunkRecord>();
        rec->bytes = bytes;

        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = bytes;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vk_check(vkCreateBuffer(device_, &bci, nullptr, &rec->buffer), "vkCreateBuffer(device)",
                 Failure::allocation);

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, rec->buffer, &req);

        const std::uint32_t mem_type = find_memory_type(
            mem_props_, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mem_type == UINT32_MAX) {
            vkDestroyBuffer(device_, rec->buffer, nullptr);
            throw Error(Failure::allocation, "no Vulkan DEVICE_LOCAL memory type for buffer");
        }

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mem_type;
        const VkResult ar = vkAllocateMemory(device_, &mai, nullptr, &rec->memory);
        if (ar != VK_SUCCESS) {
            vkDestroyBuffer(device_, rec->buffer, nullptr);
            throw Error(Failure::allocation, "Vulkan vkAllocateMemory(device) failed: " + vk_result_name(ar));
        }

        const VkResult br = vkBindBufferMemory(device_, rec->buffer, rec->memory, 0);
        if (br != VK_SUCCESS) {
            vkFreeMemory(device_, rec->memory, nullptr);
            vkDestroyBuffer(device_, rec->buffer, nullptr);
            throw Error(Failure::allocation, "Vulkan vkBindBufferMemory(device) failed: " + vk_result_name(br));
        }

        ChunkRecord * raw = rec.get();
        {
            std::lock_guard lock(mutex_);
            chunks_.emplace(raw, std::move(rec));
        }

        DeviceChunk out;
        out.base_ptr = raw;
        out.bytes = bytes;
        out.backend_handle = reinterpret_cast<std::uint64_t>(raw->buffer);
        return out;
    }

    void free_device_chunk(DeviceChunk & chunk) noexcept override {
        if (!chunk.base_ptr) {
            chunk = {};
            return;
        }
        std::unique_ptr<ChunkRecord> rec;
        {
            std::lock_guard lock(mutex_);
            auto it = chunks_.find(chunk.base_ptr);
            if (it != chunks_.end()) {
                rec = std::move(it->second);
                chunks_.erase(it);
            }
        }
        if (rec) {
            if (device_ != VK_NULL_HANDLE) {
                vkDeviceWaitIdle(device_);
                if (rec->buffer != VK_NULL_HANDLE) {
                    vkDestroyBuffer(device_, rec->buffer, nullptr);
                }
                if (rec->memory != VK_NULL_HANDLE) {
                    vkFreeMemory(device_, rec->memory, nullptr);
                }
            }
        }
        chunk = {};
    }

    PinnedHostBuffer alloc_pinned_host(std::size_t bytes, std::size_t /*alignment*/) override {
        if (bytes == 0) {
            throw Error(Failure::invalid_group, "cannot allocate zero-byte Vulkan pinned host buffer");
        }
        auto rec = std::make_unique<PinnedRecord>();
        rec->bytes = bytes;

        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = bytes;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vk_check(vkCreateBuffer(device_, &bci, nullptr, &rec->buffer), "vkCreateBuffer(pinned)",
                 Failure::allocation);

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, rec->buffer, &req);

        // Prefer HOST_CACHED so D2H readbacks run at full DRAM speed instead of uncached WC (~0.01 GiB/s).
        const std::uint32_t mem_type = find_memory_type(
            mem_props_, req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (mem_type == UINT32_MAX) {
            vkDestroyBuffer(device_, rec->buffer, nullptr);
            throw Error(Failure::allocation, "no Vulkan HOST_VISIBLE|HOST_COHERENT memory type for pinned host");
        }
        rec->cached = (mem_props_.memoryTypes[mem_type].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mem_type;
        const VkResult ar = vkAllocateMemory(device_, &mai, nullptr, &rec->memory);
        if (ar != VK_SUCCESS) {
            vkDestroyBuffer(device_, rec->buffer, nullptr);
            throw Error(Failure::allocation, "Vulkan vkAllocateMemory(pinned) failed: " + vk_result_name(ar));
        }

        const VkResult br = vkBindBufferMemory(device_, rec->buffer, rec->memory, 0);
        if (br != VK_SUCCESS) {
            vkFreeMemory(device_, rec->memory, nullptr);
            vkDestroyBuffer(device_, rec->buffer, nullptr);
            throw Error(Failure::allocation, "Vulkan vkBindBufferMemory(pinned) failed: " + vk_result_name(br));
        }

        const VkResult mr = vkMapMemory(device_, rec->memory, 0, bytes, 0, &rec->mapped);
        if (mr != VK_SUCCESS || !rec->mapped) {
            vkFreeMemory(device_, rec->memory, nullptr);
            vkDestroyBuffer(device_, rec->buffer, nullptr);
            throw Error(Failure::allocation, "Vulkan vkMapMemory(pinned) failed: " + vk_result_name(mr));
        }

        PinnedHostBuffer out;
        out.host_ptr = rec->mapped;
        out.bytes = bytes;
        out.backend_handle = reinterpret_cast<std::uint64_t>(rec->buffer);

        {
            std::lock_guard lock(mutex_);
            pinned_.push_back(std::move(rec));
        }
        return out;
    }

    void free_pinned_host(PinnedHostBuffer & buf) noexcept override {
        if (!buf.host_ptr) {
            buf = {};
            return;
        }
        std::unique_ptr<PinnedRecord> rec;
        {
            std::lock_guard lock(mutex_);
            for (auto it = pinned_.begin(); it != pinned_.end(); ++it) {
                if ((*it)->mapped == buf.host_ptr) {
                    rec = std::move(*it);
                    pinned_.erase(it);
                    break;
                }
            }
        }
        if (rec && device_ != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device_);
            if (rec->mapped) {
                vkUnmapMemory(device_, rec->memory);
            }
            if (rec->buffer != VK_NULL_HANDLE) {
                vkDestroyBuffer(device_, rec->buffer, nullptr);
            }
            if (rec->memory != VK_NULL_HANDLE) {
                vkFreeMemory(device_, rec->memory, nullptr);
            }
        }
        buf = {};
    }

    void copy_h2d_async(const DeviceChunk & dst_chunk, std::size_t dst_offset,
                        const void * src_host, std::size_t bytes,
                        DeviceStreamKind /*stream*/) override {
        if (bytes == 0) {
            return;
        }
        if (!dst_chunk.valid() || !src_host || dst_offset + bytes > dst_chunk.bytes) {
            throw Error(Failure::out_of_range, "Vulkan copy_h2d_async out of chunk bounds");
        }
        std::lock_guard lock(mutex_);
        auto it = chunks_.find(dst_chunk.base_ptr);
        if (it == chunks_.end()) {
            throw Error(Failure::invalid_group, "Vulkan copy_h2d_async unknown device chunk");
        }
        VkBuffer dst_buf = it->second->buffer;

        VkBuffer src_buf = VK_NULL_HANDLE;
        std::size_t src_off = 0;
        if (find_pinned_locked(src_host, bytes, src_buf, src_off)) {
            pending_copies_.push_back({src_buf, src_off, dst_buf, dst_offset, bytes, nullptr});
            return;
        }

        // Unpinned host pointer fallback: copy through reusable internal staging buffer and flush.
        ensure_staging_locked(bytes);
        flush_pending_locked(/*wait_idle=*/true);
        std::memcpy(staging_->mapped, src_host, bytes);
        pending_copies_.push_back({staging_->buffer, 0, dst_buf, dst_offset, bytes, nullptr});
        flush_pending_locked(/*wait_idle=*/true);
    }

    void copy_d2h_async(void * dst_host, const DeviceChunk & src_chunk,
                        std::size_t src_offset, std::size_t bytes,
                        DeviceStreamKind /*stream*/) override {
        if (bytes == 0) {
            return;
        }
        if (!src_chunk.valid() || !dst_host || src_offset + bytes > src_chunk.bytes) {
            throw Error(Failure::out_of_range, "Vulkan copy_d2h_async out of chunk bounds");
        }
        std::lock_guard lock(mutex_);
        auto it = chunks_.find(src_chunk.base_ptr);
        if (it == chunks_.end()) {
            throw Error(Failure::invalid_group, "Vulkan copy_d2h_async unknown device chunk");
        }
        VkBuffer src_buf = it->second->buffer;

        VkBuffer dst_buf = VK_NULL_HANDLE;
        std::size_t dst_off = 0;
        if (find_pinned_locked(dst_host, bytes, dst_buf, dst_off)) {
            pending_copies_.push_back({src_buf, src_offset, dst_buf, dst_off, bytes, nullptr});
            return;
        }

        // Unpinned host destination: copy device -> internal HOST_CACHED staging, wait, memcpy out.
        ensure_staging_locked(bytes);
        flush_pending_locked(/*wait_idle=*/true);
        pending_copies_.push_back({src_buf, src_offset, staging_->buffer, 0, bytes, dst_host});
        flush_pending_locked(/*wait_idle=*/true);
    }

    std::uint64_t record_fence(DeviceStreamKind /*stream*/) override {
        std::lock_guard lock(mutex_);
        return submit_locked();
    }

    bool query_fence(std::uint64_t fence) const override {
        if (fence == 0) {
            return true;
        }
        std::uint64_t current = 0;
        const VkResult r = vkGetSemaphoreCounterValue(device_, timeline_sem_, &current);
        return (r == VK_SUCCESS) && (current >= fence);
    }

    bool wait_fence_host(std::uint64_t fence, std::uint64_t timeout_ns) override {
        if (fence == 0) {
            return true;
        }
        VkSemaphoreWaitInfo wi{};
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1;
        wi.pSemaphores = &timeline_sem_;
        wi.pValues = &fence;
        const std::uint64_t timeout = (timeout_ns == 0) ? UINT64_MAX : timeout_ns;
        const VkResult r = vkWaitSemaphores(device_, &wi, timeout);
        if (r == VK_SUCCESS) {
            return true;
        }
        if (r == VK_TIMEOUT) {
            return false;
        }
        throw Error(Failure::io, "Vulkan vkWaitSemaphores failed: " + vk_result_name(r));
    }

    bool wait_fence_stream(DeviceStreamKind /*waiting_stream*/, std::uint64_t fence) override {
        if (fence == 0) {
            return true;
        }
        // All submissions currently share one FIFO Vulkan queue with timeline semaphore ordering.
        std::lock_guard lock(mutex_);
        pending_wait_fence_ = std::max(pending_wait_fence_, fence);
        return true;
    }

    void synchronize_stream(DeviceStreamKind /*stream*/) override {
        std::lock_guard lock(mutex_);
        flush_pending_locked(/*wait_idle=*/true);
    }

private:
    struct ChunkRecord {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        std::size_t bytes = 0;
    };

    struct PinnedRecord {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        void * mapped = nullptr;
        std::size_t bytes = 0;
        bool cached = false;
    };

    struct PendingCopy {
        VkBuffer src = VK_NULL_HANDLE;
        std::size_t src_off = 0;
        VkBuffer dst = VK_NULL_HANDLE;
        std::size_t dst_off = 0;
        std::size_t bytes = 0;
        void * d2h_out_ptr = nullptr;
    };

    void init_device() {
        std::uint32_t dev_count = 0;
        vk_check(vkEnumeratePhysicalDevices(instance_, &dev_count, nullptr),
                 "vkEnumeratePhysicalDevices", Failure::unsupported);
        if (dev_count == 0) {
            throw Error(Failure::unsupported, "no Vulkan physical devices found");
        }
        std::vector<VkPhysicalDevice> phys_list(dev_count);
        vk_check(vkEnumeratePhysicalDevices(instance_, &dev_count, phys_list.data()),
                 "vkEnumeratePhysicalDevices(list)", Failure::unsupported);

        std::vector<PhysicalCandidate> candidates;
        candidates.reserve(dev_count);
        for (std::uint32_t i = 0; i < dev_count; ++i) {
            candidates.push_back(inspect_candidate(phys_list[i], static_cast<std::int32_t>(i)));
        }

        PhysicalCandidate chosen;
        if (config_.device_index >= 0) {
            if (static_cast<std::size_t>(config_.device_index) >= candidates.size()) {
                throw Error(Failure::out_of_range,
                            "requested Vulkan device index " + std::to_string(config_.device_index) +
                                " out of range (found " + std::to_string(candidates.size()) + ")");
            }
            chosen = candidates[static_cast<std::size_t>(config_.device_index)];
            if (chosen.topology == DeviceTopologyClass::weak_igpu && !config_.allow_weak_igpu) {
                throw Error(Failure::unsupported,
                            "Vulkan device " + std::to_string(chosen.index) + " (" +
                                chosen.props.deviceName + ") classified as weak_igpu/CPU; rejected fail-closed");
            }
        } else {
            // Auto-select: prefer discrete_gpu, then strong_uma_gpu (largest DEVICE_LOCAL heap).
            bool found = false;
            auto rank = [](DeviceTopologyClass t) -> int {
                switch (t) {
                    case DeviceTopologyClass::discrete_gpu: return 3;
                    case DeviceTopologyClass::strong_uma_gpu: return 2;
                    default: return 0;
                }
            };
            for (const auto & cand : candidates) {
                if (!cand.has_timeline_semaphore || cand.queue_family_index == UINT32_MAX) {
                    continue;
                }
                const int r = rank(cand.topology);
                if (r == 0 && !config_.allow_weak_igpu) {
                    continue;
                }
                if (!found || r > rank(chosen.topology) ||
                    (r == rank(chosen.topology) && cand.device_local_total > chosen.device_local_total)) {
                    chosen = cand;
                    found = true;
                }
            }
            if (!found) {
                throw Error(Failure::unsupported,
                            "no eligible Vulkan discrete_gpu or strong_uma_gpu device with timeline semaphores found");
            }
        }

        if (!chosen.has_timeline_semaphore) {
            throw Error(Failure::unsupported,
                        "selected Vulkan device does not support Vulkan 1.2 timeline semaphores");
        }
        if (chosen.queue_family_index == UINT32_MAX) {
            throw Error(Failure::unsupported, "selected Vulkan device has no transfer/compute queue family");
        }

        phys_ = chosen.phys;
        mem_props_ = chosen.mem_props;
        has_memory_budget_ = chosen.has_memory_budget;
        queue_family_index_ = chosen.queue_family_index;

        const float queue_prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family_index_;
        qci.queueCount = 1;
        qci.pQueuePriorities = &queue_prio;

        VkPhysicalDeviceTimelineSemaphoreFeatures ts_feat{};
        ts_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
        ts_feat.timelineSemaphore = VK_TRUE;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &ts_feat;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        vk_check(vkCreateDevice(phys_, &dci, nullptr, &device_), "vkCreateDevice", Failure::unsupported);
        vkGetDeviceQueue(device_, queue_family_index_, 0, &queue_);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = queue_family_index_;
        vk_check(vkCreateCommandPool(device_, &cpci, nullptr, &cmd_pool_), "vkCreateCommandPool");

        cmd_ring_.resize(kCmdRingSize, VK_NULL_HANDLE);
        cmd_fences_.assign(kCmdRingSize, 0);
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool_;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = static_cast<std::uint32_t>(kCmdRingSize);
        vk_check(vkAllocateCommandBuffers(device_, &cbai, cmd_ring_.data()), "vkAllocateCommandBuffers");

        VkSemaphoreTypeCreateInfo stci{};
        stci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        stci.initialValue = 0;
        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sci.pNext = &stci;
        vk_check(vkCreateSemaphore(device_, &sci, nullptr, &timeline_sem_), "vkCreateSemaphore(timeline)");

        const auto env_probe = probe_desktop_environment();
        const auto guard = resolve_desktop_vram_guard(config_.desktop_guard, env_probe);
        min_free_guard_bytes_ = config_.min_free_vram_guard_bytes > 0
            ? config_.min_free_vram_guard_bytes
            : guard.min_free_vram_guard_bytes;

        info_.backend_name = "vulkan";
        info_.device_name = chosen.props.deviceName;
        info_.arch_name = "vk_" + std::to_string(VK_API_VERSION_MAJOR(chosen.props.apiVersion)) + "." +
                          std::to_string(VK_API_VERSION_MINOR(chosen.props.apiVersion));
        info_.pci_bus_id = chosen.pci_bus_id;
        info_.device_index = chosen.index;
        info_.total_vram_bytes = chosen.device_local_total;
        info_.free_vram_bytes = chosen.device_local_free;
        info_.max_chunk_bytes = std::min<std::uint64_t>(config_.max_chunk_bytes, chosen.max_alloc_size);
        info_.discrete_gpu = (chosen.topology == DeviceTopologyClass::discrete_gpu);
        info_.supports_timeline_fence = true;
        info_.supports_host_cached_d2h =
            find_memory_type(mem_props_, ~0U,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                 VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != UINT32_MAX;
        info_.topology = chosen.topology;
    }

    bool find_pinned_locked(const void * host_ptr, std::size_t bytes,
                            VkBuffer & out_buf, std::size_t & out_off) const {
        const auto addr = reinterpret_cast<std::uintptr_t>(host_ptr);
        for (const auto & p : pinned_) {
            const auto base = reinterpret_cast<std::uintptr_t>(p->mapped);
            if (addr >= base && (addr - base) + bytes <= p->bytes) {
                out_buf = p->buffer;
                out_off = static_cast<std::size_t>(addr - base);
                return true;
            }
        }
        return false;
    }

    void ensure_staging_locked(std::size_t bytes) {
        if (staging_ && staging_->bytes >= bytes) {
            return;
        }
        if (staging_) {
            flush_pending_locked(/*wait_idle=*/true);
            vkUnmapMemory(device_, staging_->memory);
            vkDestroyBuffer(device_, staging_->buffer, nullptr);
            vkFreeMemory(device_, staging_->memory, nullptr);
            staging_.reset();
        }
        const std::size_t alloc_bytes = std::max<std::size_t>(bytes, 16ULL * 1024 * 1024);
        auto rec = std::make_unique<PinnedRecord>();
        rec->bytes = alloc_bytes;
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = alloc_bytes;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vk_check(vkCreateBuffer(device_, &bci, nullptr, &rec->buffer), "vkCreateBuffer(staging)",
                 Failure::allocation);
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, rec->buffer, &req);
        const std::uint32_t mem_type = find_memory_type(
            mem_props_, req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (mem_type == UINT32_MAX) {
            vkDestroyBuffer(device_, rec->buffer, nullptr);
            throw Error(Failure::allocation, "no Vulkan staging memory type");
        }
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mem_type;
        vk_check(vkAllocateMemory(device_, &mai, nullptr, &rec->memory), "vkAllocateMemory(staging)",
                 Failure::allocation);
        vk_check(vkBindBufferMemory(device_, rec->buffer, rec->memory, 0), "vkBindBufferMemory(staging)",
                 Failure::allocation);
        vk_check(vkMapMemory(device_, rec->memory, 0, alloc_bytes, 0, &rec->mapped), "vkMapMemory(staging)",
                 Failure::allocation);
        staging_ = std::move(rec);
    }

    std::uint64_t submit_locked() {
        const std::size_t slot = next_cmd_slot_ % kCmdRingSize;
        ++next_cmd_slot_;
        if (cmd_fences_[slot] > 0) {
            VkSemaphoreWaitInfo wi{};
            wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            wi.semaphoreCount = 1;
            wi.pSemaphores = &timeline_sem_;
            wi.pValues = &cmd_fences_[slot];
            vk_check(vkWaitSemaphores(device_, &wi, UINT64_MAX), "vkWaitSemaphores(ring)");
        }

        VkCommandBuffer cmd = cmd_ring_[slot];
        vk_check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");

        for (const auto & cp : pending_copies_) {
            VkBufferCopy region{};
            region.srcOffset = cp.src_off;
            region.dstOffset = cp.dst_off;
            region.size = cp.bytes;
            vkCmdCopyBuffer(cmd, cp.src, cp.dst, 1, &region);
        }
        vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");

        const std::uint64_t signal_val = ++fence_seq_;
        VkTimelineSemaphoreSubmitInfo tssi{};
        tssi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        tssi.signalSemaphoreValueCount = 1;
        tssi.pSignalSemaphoreValues = &signal_val;

        VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.pNext = &tssi;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &timeline_sem_;
        if (pending_wait_fence_ > 0) {
            tssi.waitSemaphoreValueCount = 1;
            tssi.pWaitSemaphoreValues = &pending_wait_fence_;
            si.waitSemaphoreCount = 1;
            si.pWaitSemaphores = &timeline_sem_;
            si.pWaitDstStageMask = &wait_stage;
        }
        vk_check(vkQueueSubmit(queue_, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
        cmd_fences_[slot] = signal_val;
        pending_wait_fence_ = 0;

        // If any unpinned D2H copy used staging, finish and copy out immediately.
        bool has_staging_d2h = false;
        for (const auto & cp : pending_copies_) {
            if (cp.d2h_out_ptr != nullptr) {
                has_staging_d2h = true;
                break;
            }
        }
        if (has_staging_d2h) {
            VkSemaphoreWaitInfo wi{};
            wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            wi.semaphoreCount = 1;
            wi.pSemaphores = &timeline_sem_;
            wi.pValues = &signal_val;
            vk_check(vkWaitSemaphores(device_, &wi, UINT64_MAX), "vkWaitSemaphores(d2h)");
            for (const auto & cp : pending_copies_) {
                if (cp.d2h_out_ptr != nullptr && staging_) {
                    std::memcpy(cp.d2h_out_ptr, staging_->mapped, cp.bytes);
                }
            }
        }
        pending_copies_.clear();
        return signal_val;
    }

    void flush_pending_locked(bool wait_idle) {
        if (!pending_copies_.empty()) {
            const std::uint64_t f = submit_locked();
            if (wait_idle) {
                VkSemaphoreWaitInfo wi{};
                wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
                wi.semaphoreCount = 1;
                wi.pSemaphores = &timeline_sem_;
                wi.pValues = &f;
                vk_check(vkWaitSemaphores(device_, &wi, UINT64_MAX), "vkWaitSemaphores(flush)");
            }
        } else if (wait_idle && fence_seq_ > 0) {
            VkSemaphoreWaitInfo wi{};
            wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            wi.semaphoreCount = 1;
            wi.pSemaphores = &timeline_sem_;
            wi.pValues = &fence_seq_;
            vk_check(vkWaitSemaphores(device_, &wi, UINT64_MAX), "vkWaitSemaphores(sync)");
        }
    }

    void cleanup() noexcept {
        if (device_ != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device_);
            for (auto & kv : chunks_) {
                if (kv.second->buffer != VK_NULL_HANDLE) {
                    vkDestroyBuffer(device_, kv.second->buffer, nullptr);
                }
                if (kv.second->memory != VK_NULL_HANDLE) {
                    vkFreeMemory(device_, kv.second->memory, nullptr);
                }
            }
            chunks_.clear();
            for (auto & p : pinned_) {
                if (p->mapped) {
                    vkUnmapMemory(device_, p->memory);
                }
                if (p->buffer != VK_NULL_HANDLE) {
                    vkDestroyBuffer(device_, p->buffer, nullptr);
                }
                if (p->memory != VK_NULL_HANDLE) {
                    vkFreeMemory(device_, p->memory, nullptr);
                }
            }
            pinned_.clear();
            if (staging_) {
                if (staging_->mapped) {
                    vkUnmapMemory(device_, staging_->memory);
                }
                if (staging_->buffer != VK_NULL_HANDLE) {
                    vkDestroyBuffer(device_, staging_->buffer, nullptr);
                }
                if (staging_->memory != VK_NULL_HANDLE) {
                    vkFreeMemory(device_, staging_->memory, nullptr);
                }
                staging_.reset();
            }
            if (timeline_sem_ != VK_NULL_HANDLE) {
                vkDestroySemaphore(device_, timeline_sem_, nullptr);
                timeline_sem_ = VK_NULL_HANDLE;
            }
            if (cmd_pool_ != VK_NULL_HANDLE) {
                vkDestroyCommandPool(device_, cmd_pool_, nullptr);
                cmd_pool_ = VK_NULL_HANDLE;
            }
            vkDestroyDevice(device_, nullptr);
            device_ = VK_NULL_HANDLE;
        }
        if (instance_ != VK_NULL_HANDLE) {
            vkDestroyInstance(instance_, nullptr);
            instance_ = VK_NULL_HANDLE;
        }
    }

    static constexpr std::size_t kCmdRingSize = 64;

    VulkanDeviceConfig config_;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props_{};
    bool has_memory_budget_ = false;
    std::uint32_t queue_family_index_ = 0;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> cmd_ring_;
    std::vector<std::uint64_t> cmd_fences_;
    std::size_t next_cmd_slot_ = 0;
    VkSemaphore timeline_sem_ = VK_NULL_HANDLE;
    std::uint64_t fence_seq_ = 0;
    std::uint64_t pending_wait_fence_ = 0;
    std::uint64_t min_free_guard_bytes_ = kDesktopMinFreeVramGuardBytes;
    DeviceInfo info_{};

    mutable std::mutex mutex_;
    std::unordered_map<void *, std::unique_ptr<ChunkRecord>> chunks_;
    std::vector<std::unique_ptr<PinnedRecord>> pinned_;
    std::unique_ptr<PinnedRecord> staging_;
    std::vector<PendingCopy> pending_copies_;
};

} // namespace

bool vulkan_device_backend_available() noexcept {
    return true;
}

std::uint64_t vulkan_device_max_storage_buffer_range(std::int32_t device_index,
                                                     std::string_view device_desc,
                                                     std::string_view pci_bus_id) noexcept {
    try {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "ppr";
        app.apiVersion = VK_API_VERSION_1_2;

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;

        VkInstance inst = VK_NULL_HANDLE;
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS || inst == VK_NULL_HANDLE) {
            return 0;
        }
        std::uint64_t out = 0;
        std::uint32_t count = 0;
        if (vkEnumeratePhysicalDevices(inst, &count, nullptr) == VK_SUCCESS && count > 0) {
            std::vector<VkPhysicalDevice> phys(count);
            if (vkEnumeratePhysicalDevices(inst, &count, phys.data()) == VK_SUCCESS) {
                std::vector<PhysicalCandidate> cands;
                cands.reserve(count);
                for (std::uint32_t i = 0; i < count; ++i) {
                    cands.push_back(inspect_candidate(phys[i], static_cast<std::int32_t>(i)));
                }
                const std::string want_pci = to_lower_copy(pci_bus_id);
                const std::string want_desc = to_lower_copy(device_desc);
                std::uint64_t matched_min = 0;
                std::size_t matched_count = 0;
                if (!want_pci.empty()) {
                    for (const auto & c : cands) {
                        if (c.has_pci_bus_info && to_lower_copy(c.pci_bus_id) == want_pci && c.max_alloc_size > 0) {
                            matched_min = matched_count == 0 ? c.max_alloc_size : std::min(matched_min, c.max_alloc_size);
                            ++matched_count;
                        }
                    }
                }
                if (matched_count == 0 && !want_desc.empty()) {
                    for (const auto & c : cands) {
                        const std::string cname = to_lower_copy(c.props.deviceName);
                        if (!cname.empty() &&
                            (want_desc == cname ||
                             want_desc.find(cname) != std::string::npos ||
                             cname.find(want_desc) != std::string::npos) &&
                            c.max_alloc_size > 0) {
                            matched_min = matched_count == 0 ? c.max_alloc_size : std::min(matched_min, c.max_alloc_size);
                            ++matched_count;
                        }
                    }
                }
                if (matched_count > 0) {
                    out = matched_min;
                } else {
                    // Fallback when GGML_VK_VISIBLE_DEVICES or index remapping hides identity:
                    // take the conservative minimum across eligible non-CPU Vulkan GPUs.
                    std::uint64_t min_gpu = 0;
                    for (const auto & c : cands) {
                        if (c.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
                            continue;
                        }
                        if (c.max_alloc_size > 0) {
                            min_gpu = (min_gpu == 0) ? c.max_alloc_size : std::min(min_gpu, c.max_alloc_size);
                        }
                    }
                    if (min_gpu > 0) {
                        out = min_gpu;
                    } else if (device_index >= 0 && static_cast<std::size_t>(device_index) < cands.size()) {
                        out = cands[static_cast<std::size_t>(device_index)].max_alloc_size;
                    } else if (!cands.empty()) {
                        out = cands[0].max_alloc_size;
                    }
                }
            }
        }
        vkDestroyInstance(inst, nullptr);
        return out;
    } catch (...) {
        return 0;
    }
}

std::shared_ptr<DeviceSlotBackend> create_vulkan_device_backend(const VulkanDeviceConfig & config) {
    return std::make_shared<VulkanDeviceSlotBackend>(config);
}

#endif

} // namespace ppr
