#include "ppr/cuda_device_backend.hpp"

#if defined(PPR_CUDA_ENABLED) && PPR_CUDA_ENABLED

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ppr {
namespace {

void check_cuda(cudaError_t err, Failure kind, const char * context) {
    if (err != cudaSuccess) {
        const char * err_str = cudaGetErrorString(err);
        throw Error(kind, std::string(context) + ": " + (err_str ? err_str : "unknown cudaError"));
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

double query_cuda_bandwidth_gbps(int device_index) noexcept {
    int mem_clock_khz = 0;
    int bus_width_bits = 0;
    if (cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, device_index) != cudaSuccess ||
        cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, device_index) != cudaSuccess) {
        return 0.0;
    }
    if (mem_clock_khz <= 0 || bus_width_bits <= 0) {
        return 0.0;
    }
    // DDR effective transfer rate: 2 * clock_kHz * (bus_bits / 8) / 1e6 GB/s
    return 2.0 * static_cast<double>(mem_clock_khz) * (static_cast<double>(bus_width_bits) / 8.0) / 1.0e6;
}

class CudaDeviceSlotBackend final : public DeviceSlotBackend {
public:
    explicit CudaDeviceSlotBackend(const CudaDeviceConfig & config)
        : config_(config),
          ring_size_(round_up_pow2_sz(config.event_ring_size)),
          ring_mask_(ring_size_ - 1) {
        if (config_.device_index < 0) {
            throw Error(Failure::invalid_group, "CudaDeviceConfig::device_index must be >= 0");
        }
        if (config_.max_chunk_bytes == 0 || config_.max_chunk_bytes > kDefaultMaxDeviceChunkBytes) {
            throw Error(Failure::invalid_group,
                        "CudaDeviceConfig::max_chunk_bytes must be in (0, 4 GiB]");
        }

        const auto desktop_probe = probe_desktop_environment();
        const auto resolved_guard = resolve_desktop_vram_guard(config_.desktop_guard, desktop_probe, 0);
        if (config_.min_free_vram_guard_bytes == 0) {
            config_.min_free_vram_guard_bytes = resolved_guard.min_free_vram_guard_bytes;
        }
        if (resolved_guard.unsafe_override_warning) {
            std::fprintf(stderr,
                         "[ppr-cuda] WARNING: desktop-vram-guard=off while desktop environment is active (%s); "
                         "VRAM exhaustion may crash Wayland/X11 compositor\n",
                         desktop_probe.reason.c_str());
        }

        int device_count = 0;
        check_cuda(cudaGetDeviceCount(&device_count), Failure::unsupported, "cudaGetDeviceCount");
        if (device_count <= 0 || config_.device_index >= device_count) {
            throw Error(Failure::out_of_range,
                        "requested CUDA device " + std::to_string(config_.device_index) +
                        " out of range (visible devices: " + std::to_string(device_count) + ")");
        }

        cudaDeviceProp prop{};
        check_cuda(cudaGetDeviceProperties(&prop, config_.device_index),
                   Failure::unsupported, "cudaGetDeviceProperties");

        const auto sm_count = static_cast<std::uint32_t>(prop.multiProcessorCount);
        const bool is_weak_or_integrated = (prop.integrated != 0 && sm_count < 8) || (sm_count <= 4);
        if (is_weak_or_integrated && !config_.allow_integrated_gpu) {
            throw Error(Failure::unsupported,
                        std::string("refusing integrated/low-SM CUDA device '") + prop.name +
                        "' (sm_" + std::to_string(prop.major) + std::to_string(prop.minor) +
                        ", SMs=" + std::to_string(prop.multiProcessorCount) + ")");
        }

        check_cuda(cudaSetDevice(config_.device_index), Failure::compute, "cudaSetDevice");
        int active_dev = -1;
        check_cuda(cudaGetDevice(&active_dev), Failure::compute, "cudaGetDevice");
        if (active_dev != config_.device_index) {
            throw Error(Failure::compute, "active CUDA device does not match requested device_index");
        }

        char bus_id[64] = {};
        if (cudaDeviceGetPCIBusId(bus_id, static_cast<int>(sizeof(bus_id)), config_.device_index) != cudaSuccess) {
            std::snprintf(bus_id, sizeof(bus_id), "%04x:%02x:%02x.0",
                          prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
        }

        std::size_t free_b = 0;
        std::size_t total_b = 0;
        check_cuda(cudaMemGetInfo(&free_b, &total_b), Failure::compute, "cudaMemGetInfo");

        const DeviceTopologyClass topo = classify_device_topology(
            prop.integrated != 0, sm_count, static_cast<std::uint64_t>(total_b));
        if (topo == DeviceTopologyClass::weak_igpu && !config_.allow_integrated_gpu) {
            throw Error(Failure::unsupported,
                        std::string("refusing weak CUDA device '") + prop.name + "'");
        }

        info_.backend_name = "cuda";
        info_.device_name = prop.name;
        info_.arch_name = "sm_" + std::to_string(prop.major) + std::to_string(prop.minor);
        info_.pci_bus_id = bus_id;
        info_.device_index = config_.device_index;
        info_.compute_units = sm_count;
        info_.total_vram_bytes = static_cast<std::uint64_t>(total_b);
        info_.free_vram_bytes = static_cast<std::uint64_t>(free_b);
        info_.max_chunk_bytes = config_.max_chunk_bytes;
        info_.discrete_gpu = (topo == DeviceTopologyClass::discrete_gpu);
        info_.supports_timeline_fence = true;
        info_.supports_host_cached_d2h = true;
        info_.topology = topo;

        try {
            for (std::size_t i = 0; i < 3; ++i) {
                check_cuda(cudaStreamCreateWithFlags(&streams_[i], cudaStreamNonBlocking),
                           Failure::allocation, "cudaStreamCreateWithFlags");
            }
            events_.resize(ring_size_);
            for (auto & slot : events_) {
                check_cuda(cudaEventCreateWithFlags(&slot.event, cudaEventDisableTiming),
                           Failure::allocation, "cudaEventCreateWithFlags");
            }
        } catch (...) {
            cleanup_resources();
            throw;
        }
    }

    ~CudaDeviceSlotBackend() override {
        cleanup_resources();
    }

    DeviceInfo query_device_info() const override {
        DeviceInfo out = info_;
        out.free_vram_bytes = query_free_vram_bytes();
        return out;
    }

    std::uint64_t query_free_vram_bytes() const override {
        check_cuda(cudaSetDevice(config_.device_index), Failure::compute, "cudaSetDevice");
        std::size_t free_b = 0;
        std::size_t total_b = 0;
        check_cuda(cudaMemGetInfo(&free_b, &total_b), Failure::compute, "cudaMemGetInfo");
        return static_cast<std::uint64_t>(free_b);
    }

    DeviceChunk alloc_device_chunk(std::size_t bytes) override {
        if (bytes == 0) {
            throw Error(Failure::invalid_group, "cannot allocate zero-byte CUDA chunk");
        }
        if (bytes > config_.max_chunk_bytes) {
            throw Error(Failure::insufficient_budget,
                        "requested CUDA chunk (" + std::to_string(bytes) +
                        " B) exceeds max_chunk_bytes (" +
                        std::to_string(config_.max_chunk_bytes) + " B)");
        }
        check_cuda(cudaSetDevice(config_.device_index), Failure::compute, "cudaSetDevice");

        const std::uint64_t free_b = query_free_vram_bytes();
        if (static_cast<std::uint64_t>(bytes) > free_b ||
            free_b - static_cast<std::uint64_t>(bytes) < config_.min_free_vram_guard_bytes) {
            throw Error(Failure::insufficient_budget,
                        "refusing CUDA chunk allocation (" + std::to_string(bytes) +
                        " B) to protect free VRAM guard (free=" + std::to_string(free_b) +
                        " B, guard=" + std::to_string(config_.min_free_vram_guard_bytes) + " B)");
        }

        void * ptr = nullptr;
        const cudaError_t rc = cudaMalloc(&ptr, bytes);
        if (rc != cudaSuccess || !ptr) {
            throw Error(Failure::allocation,
                        std::string("cudaMalloc failed for ") + std::to_string(bytes) + " B: " +
                        cudaGetErrorString(rc));
        }
        return DeviceChunk{ptr, bytes, reinterpret_cast<std::uint64_t>(ptr)};
    }

    void free_device_chunk(DeviceChunk & chunk) noexcept override {
        if (chunk.valid()) {
            (void) cudaSetDevice(config_.device_index);
            (void) cudaFree(chunk.base_ptr);
        }
        chunk = {};
    }

    PinnedHostBuffer alloc_pinned_host(std::size_t bytes, std::size_t /*alignment*/) override {
        if (bytes == 0) {
            throw Error(Failure::invalid_group, "cannot allocate zero-byte CUDA pinned host buffer");
        }
        check_cuda(cudaSetDevice(config_.device_index), Failure::compute, "cudaSetDevice");
        void * ptr = nullptr;
        const cudaError_t rc = cudaHostAlloc(&ptr, bytes, cudaHostAllocPortable);
        if (rc != cudaSuccess || !ptr) {
            throw Error(Failure::allocation,
                        std::string("cudaHostAlloc failed for ") + std::to_string(bytes) + " B: " +
                        cudaGetErrorString(rc));
        }
        return PinnedHostBuffer{ptr, bytes, reinterpret_cast<std::uint64_t>(ptr)};
    }

    void free_pinned_host(PinnedHostBuffer & buf) noexcept override {
        if (buf.valid()) {
            (void) cudaSetDevice(config_.device_index);
            (void) cudaFreeHost(buf.host_ptr);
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
            throw Error(Failure::invalid_group, "null host source for CUDA H2D copy");
        }
        check_cuda(cudaSetDevice(config_.device_index), Failure::compute, "cudaSetDevice");
        auto * dst = static_cast<unsigned char *>(dst_chunk.base_ptr) + dst_offset;
        check_cuda(cudaMemcpyAsync(dst, src_host, bytes, cudaMemcpyHostToDevice, stream_for(stream)),
                   Failure::io, "cudaMemcpyAsync(H2D)");
    }

    void copy_d2h_async(void * dst_host, const DeviceChunk & src_chunk,
                        std::size_t src_offset, std::size_t bytes,
                        DeviceStreamKind stream) override {
        validate_bounds(src_chunk, src_offset, bytes);
        if (bytes == 0) {
            return;
        }
        if (!dst_host) {
            throw Error(Failure::invalid_group, "null host destination for CUDA D2H copy");
        }
        check_cuda(cudaSetDevice(config_.device_index), Failure::compute, "cudaSetDevice");
        const auto * src = static_cast<const unsigned char *>(src_chunk.base_ptr) + src_offset;
        check_cuda(cudaMemcpyAsync(dst_host, src, bytes, cudaMemcpyDeviceToHost, stream_for(stream)),
                   Failure::io, "cudaMemcpyAsync(D2H)");
    }

    std::uint64_t record_fence(DeviceStreamKind stream) override {
        std::lock_guard<std::mutex> lock(event_mutex_);
        check_cuda(cudaSetDevice(config_.device_index), Failure::compute, "cudaSetDevice");

        const std::uint64_t fence = next_fence_++;
        auto & slot = events_[static_cast<std::size_t>(fence & ring_mask_)];
        if (slot.fence_id != 0) {
            const cudaError_t q = cudaEventQuery(slot.event);
            if (q == cudaErrorNotReady) {
                check_cuda(cudaEventSynchronize(slot.event), Failure::compute,
                           "cudaEventSynchronize(ring_reuse)");
            } else if (q != cudaSuccess) {
                check_cuda(q, Failure::compute, "cudaEventQuery(ring_reuse)");
            }
            if (slot.fence_id > retired_fence_) {
                retired_fence_ = slot.fence_id;
            }
        }
        check_cuda(cudaEventRecord(slot.event, stream_for(stream)), Failure::compute, "cudaEventRecord");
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
            return true;
        }
        if (slot.fence_id < fence) {
            return false;
        }
        const cudaError_t q = cudaEventQuery(slot.event);
        if (q == cudaSuccess) {
            return true;
        }
        if (q == cudaErrorNotReady) {
            return false;
        }
        check_cuda(q, Failure::compute, "cudaEventQuery");
        return false;
    }

    bool wait_fence_host(std::uint64_t fence, std::uint64_t timeout_ns) override {
        if (fence == 0) {
            return true;
        }
        cudaEvent_t ev = nullptr;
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
            return cudaEventSynchronize(ev) == cudaSuccess;
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::nanoseconds(timeout_ns);
        while (true) {
            const cudaError_t q = cudaEventQuery(ev);
            if (q == cudaSuccess) {
                return true;
            }
            if (q != cudaErrorNotReady) {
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
        if (cudaSetDevice(config_.device_index) != cudaSuccess) {
            return false;
        }
        return cudaStreamWaitEvent(stream_for(waiting_stream), slot.event, 0) == cudaSuccess;
    }

    void synchronize_stream(DeviceStreamKind stream) override {
        check_cuda(cudaSetDevice(config_.device_index), Failure::compute, "cudaSetDevice");
        check_cuda(cudaStreamSynchronize(stream_for(stream)), Failure::compute, "cudaStreamSynchronize");
    }

    void * native_stream(DeviceStreamKind stream) noexcept override {
        return static_cast<void *>(stream_for(stream));
    }

private:
    struct EventSlot {
        cudaEvent_t event = nullptr;
        std::uint64_t fence_id = 0;
    };

    cudaStream_t stream_for(DeviceStreamKind stream) const noexcept {
        const auto idx = static_cast<std::size_t>(stream);
        return streams_[idx < 3 ? idx : 0];
    }

    void validate_bounds(const DeviceChunk & chunk, std::size_t offset, std::size_t bytes) const {
        if (!chunk.valid()) {
            throw Error(Failure::invalid_group, "invalid CUDA device chunk");
        }
        if (offset > chunk.bytes || bytes > chunk.bytes - offset) {
            throw Error(Failure::out_of_range, "CUDA copy extent exceeds chunk bounds");
        }
    }

    void cleanup_resources() noexcept {
        (void) cudaSetDevice(config_.device_index);
        for (auto & s : streams_) {
            if (s) {
                (void) cudaStreamSynchronize(s);
            }
        }
        for (auto & slot : events_) {
            if (slot.event) {
                (void) cudaEventDestroy(slot.event);
                slot.event = nullptr;
            }
        }
        events_.clear();
        for (auto & s : streams_) {
            if (s) {
                (void) cudaStreamDestroy(s);
                s = nullptr;
            }
        }
    }

    CudaDeviceConfig config_{};
    DeviceInfo info_{};
    std::size_t ring_size_ = 256;
    std::size_t ring_mask_ = 255;
    cudaStream_t streams_[3] = {nullptr, nullptr, nullptr};
    mutable std::mutex event_mutex_;
    std::vector<EventSlot> events_;
    std::uint64_t next_fence_ = 1;
    std::uint64_t retired_fence_ = 0;
};

} // namespace

bool cuda_device_backend_available() noexcept {
    return true;
}

int cuda_device_count() noexcept {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 0) {
        return 0;
    }
    return count;
}

std::vector<CudaDeviceSummary> enumerate_cuda_devices() {
    std::vector<CudaDeviceSummary> out;
    const int count = cuda_device_count();
    int saved_dev = -1;
    const bool had_saved = (cudaGetDevice(&saved_dev) == cudaSuccess);
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) {
            continue;
        }
        std::size_t free_b = 0;
        std::size_t total_b = prop.totalGlobalMem;
        if (cudaSetDevice(i) == cudaSuccess) {
            (void) cudaMemGetInfo(&free_b, &total_b);
        }
        char bus_id[64] = {};
        if (cudaDeviceGetPCIBusId(bus_id, static_cast<int>(sizeof(bus_id)), i) != cudaSuccess) {
            std::snprintf(bus_id, sizeof(bus_id), "%04x:%02x:%02x.0",
                          prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
        }
        const auto sm_count = static_cast<std::uint32_t>(prop.multiProcessorCount);
        const DeviceTopologyClass topo = classify_device_topology(
            prop.integrated != 0, sm_count, static_cast<std::uint64_t>(total_b));
        CudaDeviceSummary s;
        s.info.backend_name = "cuda";
        s.info.device_name = prop.name;
        s.info.arch_name = "sm_" + std::to_string(prop.major) + std::to_string(prop.minor);
        s.info.pci_bus_id = bus_id;
        s.info.device_index = i;
        s.info.compute_units = sm_count;
        s.info.total_vram_bytes = static_cast<std::uint64_t>(total_b);
        s.info.free_vram_bytes = static_cast<std::uint64_t>(free_b);
        s.info.max_chunk_bytes = kDefaultMaxDeviceChunkBytes;
        s.info.discrete_gpu = (topo == DeviceTopologyClass::discrete_gpu);
        s.info.supports_timeline_fence = true;
        s.info.supports_host_cached_d2h = true;
        s.info.topology = topo;
        s.compute_major = prop.major;
        s.compute_minor = prop.minor;
        s.approx_mem_bandwidth_gbps = query_cuda_bandwidth_gbps(i);
        out.push_back(std::move(s));
    }
    if (had_saved && saved_dev >= 0) {
        (void) cudaSetDevice(saved_dev);
    }
    return out;
}

bool cuda_can_access_peer(int src_device, int dst_device) noexcept {
    if (src_device < 0 || dst_device < 0 || src_device == dst_device) {
        return false;
    }
    int can_access = 0;
    if (cudaDeviceCanAccessPeer(&can_access, src_device, dst_device) != cudaSuccess) {
        return false;
    }
    return can_access != 0;
}

std::shared_ptr<DeviceSlotBackend> create_cuda_device_backend(const CudaDeviceConfig & config) {
    return std::make_shared<CudaDeviceSlotBackend>(config);
}

} // namespace ppr

#else

namespace ppr {

bool cuda_device_backend_available() noexcept {
    return false;
}

int cuda_device_count() noexcept {
    return 0;
}

std::vector<CudaDeviceSummary> enumerate_cuda_devices() {
    return {};
}

bool cuda_can_access_peer(int, int) noexcept {
    return false;
}

std::shared_ptr<DeviceSlotBackend> create_cuda_device_backend(const CudaDeviceConfig &) {
    throw Error(Failure::unsupported,
                "CUDA DeviceSlotBackend is unavailable (rebuild PPR with -DPPR_CUDA=ON)");
}

} // namespace ppr

#endif
