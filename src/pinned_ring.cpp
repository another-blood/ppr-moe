#include "ppr/pinned_ring.hpp"
#include "ppr/startup_capacity.hpp"

#include <chrono>
#include <utility>

namespace ppr {
namespace {

std::size_t align_up_ring(std::size_t value, std::size_t alignment) {
    const std::size_t rem = value % alignment;
    return rem == 0 ? value : capacity_add(value, alignment - rem);
}

} // namespace

PinnedRing::SlotLease::~SlotLease() noexcept {
    release(0, 0);
}

PinnedRing::SlotLease::SlotLease(SlotLease && other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      slot_index_(other.slot_index_),
      data_(std::exchange(other.data_, nullptr)),
      capacity_(std::exchange(other.capacity_, 0)) {}

PinnedRing::SlotLease & PinnedRing::SlotLease::operator=(SlotLease && other) noexcept {
    if (this != &other) {
        release(0, 0);
        owner_ = std::exchange(other.owner_, nullptr);
        slot_index_ = other.slot_index_;
        data_ = std::exchange(other.data_, nullptr);
        capacity_ = std::exchange(other.capacity_, 0);
    }
    return *this;
}

void PinnedRing::SlotLease::release(std::uint64_t pending_fence, std::size_t staged_bytes) noexcept {
    if (owner_) {
        auto * owner = std::exchange(owner_, nullptr);
        data_ = nullptr;
        capacity_ = 0;
        owner->release_slot(slot_index_, pending_fence, staged_bytes);
    }
}

PinnedRing::PinnedRing(std::shared_ptr<DeviceSlotBackend> backend,
                       std::size_t slot_count,
                       std::size_t slot_bytes,
                       std::size_t alignment)
    : backend_(std::move(backend)), alignment_(alignment) {
    if (!backend_ || slot_count == 0 || slot_count > 64 || slot_bytes == 0) {
        throw Error(Failure::invalid_group, "invalid PinnedRing configuration");
    }
    if (alignment_ < sizeof(void *) || (alignment_ & (alignment_ - 1)) != 0) {
        throw Error(Failure::invalid_group, "PinnedRing alignment must be a power of two >= sizeof(void*)");
    }
    slot_stride_ = align_up_ring(slot_bytes, alignment_);
    const std::size_t total = capacity_mul(slot_count, slot_stride_);
    buffer_ = backend_->alloc_pinned_host(total, alignment_);
    slots_.resize(slot_count);
}

PinnedRing::~PinnedRing() {
    // Wait for any outstanding DMA fences before releasing pinned host memory.
    if (backend_ && buffer_.valid()) {
        std::vector<std::uint64_t> fences;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (const auto & s : slots_) {
                if (s.pending_fence != 0) {
                    fences.push_back(s.pending_fence);
                }
            }
        }
        for (const auto f : fences) {
            (void) backend_->wait_fence_host(f, 0);
        }
        backend_->free_pinned_host(buffer_);
    }
}

PinnedRing::SlotLease PinnedRing::acquire(std::uint64_t timeout_ns) {
    std::size_t chosen = SIZE_MAX;
    std::uint64_t wait_fence = 0;

    {
        std::unique_lock<std::mutex> lock(mutex_);
        auto pick_free_slot = [&]() -> bool {
            const std::size_t n = slots_.size();
            // Prefer a free slot whose DMA fence has already completed to avoid blocking.
            for (std::size_t step = 0; step < n; ++step) {
                const std::size_t idx = (cursor_ + step) % n;
                if (!slots_[idx].in_use &&
                    (slots_[idx].pending_fence == 0 || backend_->query_fence(slots_[idx].pending_fence))) {
                    slots_[idx].in_use = true;
                    slots_[idx].pending_fence = 0;
                    chosen = idx;
                    cursor_ = (idx + 1) % n;
                    return true;
                }
            }
            // Otherwise take the next free slot and wait on its pending fence outside the lock.
            for (std::size_t step = 0; step < n; ++step) {
                const std::size_t idx = (cursor_ + step) % n;
                if (!slots_[idx].in_use) {
                    slots_[idx].in_use = true;
                    wait_fence = slots_[idx].pending_fence;
                    slots_[idx].pending_fence = 0;
                    chosen = idx;
                    cursor_ = (idx + 1) % n;
                    return true;
                }
            }
            return false;
        };

        if (!pick_free_slot()) {
            ++slot_waits_;
            if (timeout_ns == 0) {
                cv_.wait(lock, pick_free_slot);
            } else {
                const bool ok = cv_.wait_for(lock, std::chrono::nanoseconds(timeout_ns), pick_free_slot);
                if (!ok) {
                    return SlotLease{};
                }
            }
        }
        ++acquisitions_;
    }

    if (wait_fence != 0) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ++fence_waits_;
        }
        if (!backend_->wait_fence_host(wait_fence, timeout_ns)) {
            release_slot(chosen, wait_fence, 0);
            if (timeout_ns > 0) {
                return SlotLease{};
            }
            throw Error(Failure::compute, "PinnedRing failed waiting on H2D fence before slot reuse");
        }
    }

    SlotLease lease;
    lease.owner_ = this;
    lease.slot_index_ = chosen;
    lease.data_ = static_cast<unsigned char *>(buffer_.host_ptr) + chosen * slot_stride_;
    lease.capacity_ = slot_stride_;
    return lease;
}

void PinnedRing::release_slot(std::size_t idx, std::uint64_t pending_fence,
                              std::size_t staged_bytes) noexcept {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (idx < slots_.size()) {
            slots_[idx].in_use = false;
            slots_[idx].pending_fence = pending_fence;
        }
        bytes_staged_ += staged_bytes;
    }
    cv_.notify_one();
}

PinnedRingStats PinnedRing::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    PinnedRingStats s;
    s.slot_count = slots_.size();
    s.slot_bytes = slot_stride_;
    s.total_bytes = buffer_.bytes;
    s.acquisitions = acquisitions_;
    s.slot_waits = slot_waits_;
    s.fence_waits = fence_waits_;
    s.bytes_staged = bytes_staged_;
    return s;
}

} // namespace ppr
