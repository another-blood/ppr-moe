#pragma once

#include "ppr/device_backend.hpp"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace ppr {

struct PinnedRingStats {
    std::size_t slot_count = 0;
    std::size_t slot_bytes = 0;
    std::size_t total_bytes = 0;
    std::uint64_t acquisitions = 0;
    std::uint64_t slot_waits = 0;
    std::uint64_t fence_waits = 0;
    std::uint64_t bytes_staged = 0;
};

// Startup-allocated pinned host staging ring shared between P0 demand misses and
// P2 asynchronous prefetch for NVMe/Host -> Device H2D DMA transfers.
// Zero per-token hipHostMalloc/cudaHostAlloc calls; slots are recycled only after
// their attached GPU H2D fence completes.
class PinnedRing {
public:
    class SlotLease {
    public:
        SlotLease() = default;
        ~SlotLease() noexcept;
        SlotLease(SlotLease && other) noexcept;
        SlotLease & operator=(SlotLease && other) noexcept;
        SlotLease(const SlotLease &) = delete;
        SlotLease & operator=(const SlotLease &) = delete;

        bool valid() const noexcept { return owner_ != nullptr && data_ != nullptr; }
        std::size_t slot_index() const noexcept { return slot_index_; }
        unsigned char * data() const noexcept { return data_; }
        std::size_t capacity() const noexcept { return capacity_; }

        // Returns the slot to the ring. If `pending_fence != 0`, the ring guarantees
        // this slot's memory will not be handed out again until `pending_fence` finishes.
        void release(std::uint64_t pending_fence = 0, std::size_t staged_bytes = 0) noexcept;

    private:
        friend class PinnedRing;
        PinnedRing * owner_ = nullptr;
        std::size_t slot_index_ = 0;
        unsigned char * data_ = nullptr;
        std::size_t capacity_ = 0;
    };

    PinnedRing(std::shared_ptr<DeviceSlotBackend> backend,
               std::size_t slot_count,
               std::size_t slot_bytes,
               std::size_t alignment = 4096);
    ~PinnedRing();

    PinnedRing(const PinnedRing &) = delete;
    PinnedRing & operator=(const PinnedRing &) = delete;

    // Acquires a free, fence-completed pinned staging slot (blocks if all slots are checked out).
    // If timeout_ns > 0 and no slot becomes free in time, returns an invalid SlotLease.
    SlotLease acquire(std::uint64_t timeout_ns = 0);

    std::size_t slot_count() const noexcept { return slots_.size(); }
    std::size_t slot_bytes() const noexcept { return slot_stride_; }
    std::size_t total_bytes() const noexcept { return buffer_.bytes; }
    PinnedRingStats stats() const;

private:
    struct Slot {
        bool in_use = false;
        std::uint64_t pending_fence = 0;
    };

    void release_slot(std::size_t idx, std::uint64_t pending_fence, std::size_t staged_bytes) noexcept;

    std::shared_ptr<DeviceSlotBackend> backend_;
    PinnedHostBuffer buffer_{};
    std::size_t slot_stride_ = 0;
    std::size_t alignment_ = 4096;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<Slot> slots_;
    std::size_t cursor_ = 0;
    std::uint64_t acquisitions_ = 0;
    std::uint64_t slot_waits_ = 0;
    std::uint64_t fence_waits_ = 0;
    std::uint64_t bytes_staged_ = 0;
};

} // namespace ppr
