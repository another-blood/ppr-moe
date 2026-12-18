#include "ppr/hip_device_backend.hpp"
#include "ppr/startup_capacity.hpp"

#if defined(PPR_HIP_ENABLED) && PPR_HIP_ENABLED

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ppr {
namespace {

void check_hip(hipError_t err, Failure kind, const char * context) {
    if (err != hipSuccess) {
        const char * err_str = hipGetErrorString(err);
        throw Error(kind, std::string(context) + ": " + (err_str ? err_str : "unknown hipError"));
    }
}

std::size_t round_up_pow2_sz(std::size_t v) {
    std::size_t n = 16;
    const std::size_t target = std::clamp<std::size_t>(v, 16, 4096);
    while (n < target) {
        n <<= 1;
    }
    return n;
}

class HipDeviceSlotBackend final : public DeviceSlotBackend {
public:
    explicit HipDeviceSlotBackend(const HipDeviceConfig & config)
        : config_(config),
          ring_size_(round_up_pow2_sz(config.event_ring_size)),
          ring_mask_(ring_size_ - 1) {
        if (config_.device_index < 0) {
            throw Error(Failure::invalid_group, "HipDeviceConfig::device_index must be >= 0");
        }
        if (config_.max_chunk_bytes == 0 || config_.max_chunk_bytes > kDefaultMaxDeviceChunkBytes) {
            throw Error(Failure::invalid_group,
                        "HipDeviceConfig::max_chunk_bytes must be in (0, 4 GiB]");
        }

        const auto desktop_probe = probe_desktop_environment();
        const auto resolved_guard = resolve_desktop_vram_guard(config_.desktop_guard, desktop_probe, 0);
        if (config_.min_free_vram_guard_bytes == 0) {
            config_.min_free_vram_guard_bytes = resolved_guard.min_free_vram_guard_bytes;
        }
        if (resolved_guard.unsafe_override_warning) {
            std::fprintf(stderr,
                         "[ppr-hip] WARNING: desktop-vram-guard=off while desktop environment is active (%s); "
                         "VRAM exhaustion may crash Wayland/X11 compositor\n",
                         desktop_probe.reason.c_str());
        }

        int device_count = 0;
        check_hip(hipGetDeviceCount(&device_count), Failure::unsupported, "hipGetDeviceCount");
        if (device_count <= 0 || config_.device_index >= device_count) {
            throw Error(Failure::out_of_range,
                        "requested HIP device " + std::to_string(config_.device_index) +
                        " out of range (visible devices: " + std::to_string(device_count) + ")");
        }

        hipDeviceProp_t prop{};
        check_hip(hipGetDeviceProperties(&prop, config_.device_index),
                  Failure::unsupported, "hipGetDeviceProperties");

        check_hip(hipSetDevice(config_.device_index), Failure::compute, "hipSetDevice");
        int active_dev = -1;
        check_hip(hipGetDevice(&active_dev), Failure::compute, "hipGetDevice");
        if (active_dev != config_.device_index) {
            throw Error(Failure::compute, "active HIP device does not match requested device_index");
        }

        char bus_id[64] = {};
        if (hipDeviceGetPCIBusId(bus_id, static_cast<int>(sizeof(bus_id)), config_.device_index) != hipSuccess) {
            std::snprintf(bus_id, sizeof(bus_id), "%04x:%02x:%02x.0",
                          prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
        }

        std::size_t free_b = 0;
        std::size_t total_b = 0;
        check_hip(hipMemGetInfo(&free_b, &total_b), Failure::compute, "hipMemGetInfo");

        std::uint64_t effective_total_b = static_cast<std::uint64_t>(total_b);
        std::uint64_t effective_free_b = static_cast<std::uint64_t>(free_b);
        if (prop.integrated != 0) {
            // Strong AMD UMA (e.g. Strix Halo / gfx1151): hipMemGetInfo() can report a small BIOS
            // carveout (512 MiB - 2 GiB) while ROCm allocates from the unified GTT pool, OR exceed
            // live OS available RAM. When carveout < host_avail, use unified host_avail; otherwise
            // clamp by host_avail so unified allocations never starve the OS or desktop compositor.
            const HostMemory host_mem = inspect_host_memory();
            const std::uint64_t host_avail = host_mem.effective().value_or(0);
            if (host_avail > 0) {
                if (effective_total_b < host_avail) {
                    effective_total_b = host_avail;
                    effective_free_b = host_avail;
                } else {
                    effective_free_b = std::min<std::uint64_t>(effective_free_b, host_avail);
                }
            }
        }

        // Classify topology: discrete_gpu vs strong_uma_gpu (>= 8 CUs & >= 4 GiB) vs weak_igpu (fail-closed).
        is_integrated_ = (prop.integrated != 0);
        const auto cu_count = prop.multiProcessorCount > 0
            ? static_cast<std::uint32_t>(prop.multiProcessorCount)
            : 0u;
        const DeviceTopologyClass topo = classify_device_topology(
            is_integrated_, cu_count, effective_total_b);
        if (topo == DeviceTopologyClass::weak_igpu && !config_.allow_integrated_gpu) {
            throw Error(Failure::unsupported,
                        std::string("refusing weak/low-CU integrated HIP device '") + prop.name +
                        "' (" + prop.gcnArchName + ", CUs/WGPs=" +
                        std::to_string(prop.multiProcessorCount) +
                        "); set HIP_VISIBLE_DEVICES=0 or select discrete/strong-UMA GPU explicitly");
        }

        info_.backend_name = "hip";
        info_.device_name = prop.name;
        info_.arch_name = prop.gcnArchName;
        info_.pci_bus_id = bus_id;
        info_.device_index = config_.device_index;
        info_.compute_units = cu_count;
        info_.total_vram_bytes = effective_total_b;
        info_.free_vram_bytes = effective_free_b;
        info_.max_chunk_bytes = config_.max_chunk_bytes;
        info_.discrete_gpu = (topo == DeviceTopologyClass::discrete_gpu);
        info_.supports_timeline_fence = true;
        info_.supports_host_cached_d2h = true;
        info_.topology = topo;

        try {
            for (std::size_t i = 0; i < 3; ++i) {
                check_hip(hipStreamCreateWithFlags(&streams_[i], hipStreamNonBlocking),
                          Failure::allocation, "hipStreamCreateWithFlags");
            }
            events_.resize(ring_size_);
            for (auto & slot : events_) {
                check_hip(hipEventCreateWithFlags(&slot.event, hipEventDisableTiming),
                          Failure::allocation, "hipEventCreateWithFlags");
            }
        } catch (...) {
            cleanup_resources();
            throw;
        }
    }

    ~HipDeviceSlotBackend() override {
        cleanup_resources();
    }

    DeviceInfo query_device_info() const override {
        DeviceInfo out = info_;
        out.free_vram_bytes = query_free_vram_bytes();
        return out;
    }

    std::uint64_t query_free_vram_bytes() const override {
        check_hip(hipSetDevice(config_.device_index), Failure::compute, "hipSetDevice");
        std::size_t free_b = 0;
        std::size_t total_b = 0;
        check_hip(hipMemGetInfo(&free_b, &total_b), Failure::compute, "hipMemGetInfo");
        std::uint64_t eff = static_cast<std::uint64_t>(free_b);
        if (!is_integrated_) {
            const SysfsVramInfo sysfs = query_linux_drm_vram_info(info_.pci_bus_id,
                                                                  static_cast<std::uint64_t>(total_b));
            if (sysfs.available) {
                eff = std::min(eff, sysfs.free_vram_bytes);
            }
        } else {
            // On AMD UMA (e.g. Strix Halo gfx1151), hipMemGetInfo() may report only a small BIOS
            // carveout while HIP allocates from unified GTT. When total_b < host_avail, reflect
            // unified host_avail; otherwise clamp by live OS available RAM.
            const std::uint64_t host_avail = inspect_host_memory().effective().value_or(0);
            if (host_avail > 0) {
                if (static_cast<std::uint64_t>(total_b) < host_avail) {
                    eff = host_avail;
                } else {
                    eff = std::min(eff, host_avail);
                }
            }
        }
        return eff;
    }

    DeviceChunk alloc_device_chunk(std::size_t bytes) override {
        if (bytes == 0) {
            throw Error(Failure::invalid_group, "cannot allocate zero-byte HIP chunk");
        }
        if (bytes > config_.max_chunk_bytes) {
            throw Error(Failure::insufficient_budget,
                        "requested HIP chunk (" + std::to_string(bytes) +
                        " B) exceeds max_chunk_bytes (" +
                        std::to_string(config_.max_chunk_bytes) + " B)");
        }
        check_hip(hipSetDevice(config_.device_index), Failure::compute, "hipSetDevice");

        // Pre-check live system-wide free VRAM (min of hipMemGetInfo and Linux DRM sysfs)
        // BEFORE hipMalloc to guarantee zero GTT spill / Wayland OOM.
        const std::uint64_t free_b = query_free_vram_bytes();
        if (static_cast<std::uint64_t>(bytes) > free_b ||
            free_b - static_cast<std::uint64_t>(bytes) < config_.min_free_vram_guard_bytes) {
            throw Error(Failure::insufficient_budget,
                        "refusing HIP chunk allocation (" + std::to_string(bytes) +
                        " B) to protect free VRAM guard (free=" + std::to_string(free_b) +
                        " B, guard=" + std::to_string(config_.min_free_vram_guard_bytes) + " B)");
        }

        void * ptr = nullptr;
        const hipError_t rc = hipMalloc(&ptr, bytes);
        if (rc != hipSuccess || !ptr) {
            throw Error(Failure::allocation,
                        std::string("hipMalloc failed for ") + std::to_string(bytes) + " B: " +
                        hipGetErrorString(rc));
        }
        return DeviceChunk{ptr, bytes, reinterpret_cast<std::uint64_t>(ptr)};
    }

    void free_device_chunk(DeviceChunk & chunk) noexcept override {
        if (chunk.valid()) {
            (void) hipSetDevice(config_.device_index);
            (void) hipFree(chunk.base_ptr);
        }
        chunk = {};
    }

    PinnedHostBuffer alloc_pinned_host(std::size_t bytes, std::size_t /*alignment*/) override {
        if (bytes == 0) {
            throw Error(Failure::invalid_group, "cannot allocate zero-byte HIP pinned host buffer");
        }
        check_hip(hipSetDevice(config_.device_index), Failure::compute, "hipSetDevice");
        void * ptr = nullptr;
        const hipError_t rc = hipHostMalloc(&ptr, bytes, hipHostMallocDefault);
        if (rc != hipSuccess || !ptr) {
            throw Error(Failure::allocation,
                        std::string("hipHostMalloc failed for ") + std::to_string(bytes) + " B: " +
                        hipGetErrorString(rc));
        }
        return PinnedHostBuffer{ptr, bytes, reinterpret_cast<std::uint64_t>(ptr)};
    }

    void free_pinned_host(PinnedHostBuffer & buf) noexcept override {
        if (buf.valid()) {
            (void) hipSetDevice(config_.device_index);
            (void) hipHostFree(buf.host_ptr);
        }
        buf = {};
    }

    void copy_h2d_async(const DeviceChunk & dst_chunk, std::size_t dst_offset,
                        const void * src_host, std::size_t bytes,
                        DeviceStreamKind stream) override {
        validate_bounds(dst_chunk, dst_offset, bytes);
        if (bytes == 0) {
            return;
        }
        if (!src_host) {
            throw Error(Failure::invalid_group, "null host source for HIP H2D copy");
        }
        check_hip(hipSetDevice(config_.device_index), Failure::compute, "hipSetDevice");
        auto * dst = static_cast<unsigned char *>(dst_chunk.base_ptr) + dst_offset;
        check_hip(hipMemcpyAsync(dst, src_host, bytes, hipMemcpyHostToDevice, stream_for(stream)),
                  Failure::io, "hipMemcpyAsync(H2D)");
    }

    void copy_d2h_async(void * dst_host, const DeviceChunk & src_chunk,
                        std::size_t src_offset, std::size_t bytes,
                        DeviceStreamKind stream) override {
        validate_bounds(src_chunk, src_offset, bytes);
        if (bytes == 0) {
            return;
        }
        if (!dst_host) {
            throw Error(Failure::invalid_group, "null host destination for HIP D2H copy");
        }
        check_hip(hipSetDevice(config_.device_index), Failure::compute, "hipSetDevice");
        const auto * src = static_cast<const unsigned char *>(src_chunk.base_ptr) + src_offset;
        check_hip(hipMemcpyAsync(dst_host, src, bytes, hipMemcpyDeviceToHost, stream_for(stream)),
                  Failure::io, "hipMemcpyAsync(D2H)");
    }

    std::uint64_t record_fence(DeviceStreamKind stream) override {
        std::lock_guard<std::mutex> lock(event_mutex_);
        check_hip(hipSetDevice(config_.device_index), Failure::compute, "hipSetDevice");

        const std::uint64_t fence = next_fence_++;
        auto & slot = events_[static_cast<std::size_t>(fence & ring_mask_)];
        if (slot.fence_id != 0) {
            // Ensure previous generation on this ring slot has finished before reusing hipEvent_t.
            const hipError_t q = hipEventQuery(slot.event);
            if (q == hipErrorNotReady) {
                check_hip(hipEventSynchronize(slot.event), Failure::compute,
                          "hipEventSynchronize(ring_reuse)");
            } else if (q != hipSuccess) {
                check_hip(q, Failure::compute, "hipEventQuery(ring_reuse)");
            }
            if (slot.fence_id > retired_fence_) {
                retired_fence_ = slot.fence_id;
            }
        }
        check_hip(hipEventRecord(slot.event, stream_for(stream)), Failure::compute, "hipEventRecord");
        slot.fence_id = fence;
        return fence;
    }

    bool query_fence(std::uint64_t fence) const override {
        if (fence == 0) {
            return true;
        }
        std::lock_guard<std::mutex> lock(event_mutex_);
        if (fence <= retired_fence_) {
            return true;
        }
        const auto & slot = events_[static_cast<std::size_t>(fence & ring_mask_)];
        if (slot.fence_id > fence) {
            return true; // Slot was synchronized and recycled for a newer fence.
        }
        if (slot.fence_id < fence) {
            return false; // Unknown future fence.
        }
        const hipError_t q = hipEventQuery(slot.event);
        if (q == hipSuccess) {
            return true;
        }
        if (q == hipErrorNotReady) {
            return false;
        }
        check_hip(q, Failure::compute, "hipEventQuery");
        return false;
    }

    bool wait_fence_host(std::uint64_t fence, std::uint64_t timeout_ns) override {
        if (fence == 0) {
            return true;
        }
        hipEvent_t ev = nullptr;
        {
            std::lock_guard<std::mutex> lock(event_mutex_);
            if (fence <= retired_fence_) {
                return true;
            }
            const auto & slot = events_[static_cast<std::size_t>(fence & ring_mask_)];
            if (slot.fence_id > fence) {
                return true;
            }
            if (slot.fence_id < fence) {
                return false;
            }
            ev = slot.event;
        }

        if (timeout_ns == 0) {
            return hipEventSynchronize(ev) == hipSuccess;
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::nanoseconds(timeout_ns);
        while (true) {
            const hipError_t q = hipEventQuery(ev);
            if (q == hipSuccess) {
                return true;
            }
            if (q != hipErrorNotReady) {
                return false;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                return false;
            }
            std::this_thread::yield();
        }
    }

    bool wait_fence_stream(DeviceStreamKind waiting_stream, std::uint64_t fence) override {
        if (fence == 0) {
            return true;
        }
        std::lock_guard<std::mutex> lock(event_mutex_);
        if (fence <= retired_fence_) {
            return true;
        }
        const auto & slot = events_[static_cast<std::size_t>(fence & ring_mask_)];
        if (slot.fence_id > fence) {
            return true;
        }
        if (slot.fence_id < fence) {
            return false;
        }
        if (hipSetDevice(config_.device_index) != hipSuccess) {
            return false;
        }
        return hipStreamWaitEvent(stream_for(waiting_stream), slot.event, 0) == hipSuccess;
    }

    void synchronize_stream(DeviceStreamKind stream) override {
        check_hip(hipSetDevice(config_.device_index), Failure::compute, "hipSetDevice");
        check_hip(hipStreamSynchronize(stream_for(stream)), Failure::compute, "hipStreamSynchronize");
    }

    void * native_stream(DeviceStreamKind stream) noexcept override {
        return static_cast<void *>(stream_for(stream));
    }

private:
    struct EventSlot {
        hipEvent_t event = nullptr;
        std::uint64_t fence_id = 0;
    };

    hipStream_t stream_for(DeviceStreamKind stream) const noexcept {
        const auto idx = static_cast<std::size_t>(stream);
        return streams_[idx < 3 ? idx : 0];
    }

    void validate_bounds(const DeviceChunk & chunk, std::size_t offset, std::size_t bytes) const {
        if (!chunk.valid()) {
            throw Error(Failure::invalid_group, "invalid HIP device chunk");
        }
        if (offset > chunk.bytes || bytes > chunk.bytes - offset) {
            throw Error(Failure::out_of_range, "HIP copy extent exceeds chunk bounds");
        }
    }

    void cleanup_resources() noexcept {
        (void) hipSetDevice(config_.device_index);
        for (auto & s : streams_) {
            if (s) {
                (void) hipStreamSynchronize(s);
            }
        }
        for (auto & slot : events_) {
            if (slot.event) {
                (void) hipEventDestroy(slot.event);
                slot.event = nullptr;
            }
        }
        events_.clear();
        for (auto & s : streams_) {
            if (s) {
                (void) hipStreamDestroy(s);
                s = nullptr;
            }
        }
    }

    HipDeviceConfig config_{};
    DeviceInfo info_{};
    bool is_integrated_ = false;
    std::size_t ring_size_ = 256;
    std::size_t ring_mask_ = 255;
    hipStream_t streams_[3] = {nullptr, nullptr, nullptr};
    mutable std::mutex event_mutex_;
    std::vector<EventSlot> events_;
    std::uint64_t next_fence_ = 1;
    std::uint64_t retired_fence_ = 0;
};

} // namespace

bool hip_device_backend_available() noexcept {
    return true;
}

std::shared_ptr<DeviceSlotBackend> create_hip_device_backend(const HipDeviceConfig & config) {
    return std::make_shared<HipDeviceSlotBackend>(config);
}

} // namespace ppr

#else

namespace ppr {

bool hip_device_backend_available() noexcept {
    return false;
}

std::shared_ptr<DeviceSlotBackend> create_hip_device_backend(const HipDeviceConfig &) {
    throw Error(Failure::unsupported,
                "HIP DeviceSlotBackend is unavailable (rebuild PPR with -DPPR_HIP=ON)");
}

} // namespace ppr

#endif
