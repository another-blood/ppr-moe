#pragma once

#include "ppr/expert_buffer.hpp"

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <thread>

namespace ppr {

class SlotPool;

// Explicit priority levels for managed async expert I/O:
// P0 (current-layer real demand) runs outside ExpertPrefetch and preempts P2.
// P1 is reserved for future deterministic future reads (e.g., Engram lookup): it
// bypasses the P2 demand-pause/cancel gate, while sharing the single FIFO request
// cursor_ in v0.2 (callers that need P1 ahead of P2 should order P1 first in replace()).
// P2 is speculative cross-layer/cross-token prefetch.
enum class PrefetchPriority : std::uint8_t {
    p1_deterministic = 1,
    p2_speculative = 2,
};

struct ExpertRequest {
    std::size_t layer;
    std::int32_t expert;
    std::uint64_t target;
    PrefetchPriority priority = PrefetchPriority::p2_speculative;
};

struct PrefetchStats {
    std::uint64_t admitted = 0;
    std::uint64_t ready = 0;
    std::uint64_t failed = 0;
    std::uint64_t expired = 0;
    std::uint64_t hit_blocks = 0;
    std::uint64_t bytes_read = 0;
    std::uint64_t bytes_copied = 0;
    std::uint64_t p0_demand_pause_events = 0;
    std::uint64_t p2_yielded_for_p0 = 0;
    std::uint64_t p2_cancelled_roles = 0;
    std::uint64_t p2_cancelled_bytes_saved = 0;
    std::uint64_t p0_role_ready_hits = 0;
    std::uint64_t direct_reads = 0;
};

class ExpertPrefetch {
public:
    class DemandIoGuard {
    public:
        DemandIoGuard() = default;
        explicit DemandIoGuard(ExpertPrefetch * owner);
        ~DemandIoGuard();
        DemandIoGuard(DemandIoGuard && other) noexcept;
        DemandIoGuard & operator=(DemandIoGuard && other) noexcept;
        DemandIoGuard(const DemandIoGuard &) = delete;
        DemandIoGuard & operator=(const DemandIoGuard &) = delete;
        void release() noexcept;

    private:
        ExpertPrefetch * owner_ = nullptr;
    };

    static std::size_t slots_for_budget(const ExpertSource & source, std::size_t bytes, std::size_t maximum);
    static std::size_t allocation_size(const ExpertSource & source, std::size_t slots);
    static std::size_t direct_slot_pool_allocation_size(const ExpertSource & source);
    ExpertPrefetch(std::shared_ptr<const ExpertSource> source, std::shared_ptr<AllocationLedger> ledger,
                   std::size_t slots);
    // B2-lite zero-HS-pool constructor: prefetches directly into SlotPool probation slots
    // with zero dedicated HS staging payload (only the optional O_DIRECT bounce buffer).
    // Caller must ensure `direct_slot_pool` outlives this ExpertPrefetch instance.
    ExpertPrefetch(std::shared_ptr<const ExpertSource> source, std::shared_ptr<AllocationLedger> ledger,
                   SlotPool * direct_slot_pool, std::size_t max_pending_requests = 64);
    ~ExpertPrefetch();

    bool uses_direct_slot_pool() const noexcept { return direct_slot_pool_ != nullptr; }
    bool direct_io_enabled() const noexcept { return direct_mode_; }

    // Replaces pending soft demand and expires older generations. The worker
    // owns each reserved slot until pread and validation have both returned.
    bool replace(std::uint64_t revision, std::vector<ExpertRequest> requests);
    bool copy(std::uint64_t first, std::uint64_t end, std::size_t layer, std::int32_t expert, Role role,
              void * destination, std::size_t bytes);
    // Non-blocking inspection helpers for multi-round ready/in-flight classification.
    bool has_ready_expert(std::uint64_t first, std::uint64_t end, std::size_t layer, std::int32_t expert) const;
    bool is_inflight_expert(std::uint64_t first, std::uint64_t end, std::size_t layer, std::int32_t expert) const;
    void begin_demand(std::uint64_t first, std::uint64_t end, std::size_t layer, const bool * needed, std::size_t count);
    void end_demand();
    void pause_for_demand();
    void resume_after_demand() noexcept;
    PrefetchStats stats() const;
    std::size_t slots() const { return direct_slot_pool_ ? max_pending_requests_ : entries_.size(); }

private:
    enum class State { free, reading, ready };
    struct Entry {
        ExpertRequest request{};
        std::uint64_t revision = 0;
        State state = State::free;
        bool retired = false;
        bool demanded = false;
        std::uint8_t ready_roles_mask = 0;
    };

    void work();
    void work_direct_slot_pool();
    bool wanted(const ExpertRequest & request) const;
    bool expired(const ExpertRequest & request) const;
    bool entry_matches_locked(const Entry & entry, std::uint64_t first, std::uint64_t end,
                              std::size_t layer, std::int32_t expert) const;

    std::shared_ptr<const ExpertSource> source_;
    SlotPool * direct_slot_pool_ = nullptr;
    std::size_t max_pending_requests_ = 0;
    std::size_t stride_ = 0;
    AllocationLedger::Allocation payload_;
    AllocationLedger::Allocation direct_bounce_;
    unsigned char * direct_bounce_aligned_ = nullptr;
    std::size_t direct_bounce_usable_ = 0;
    bool direct_mode_ = false;
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::vector<Entry> entries_;
    std::vector<ExpertRequest> requests_;
    std::uint64_t revision_ = 0;
    std::size_t cursor_ = 0;
    bool closing_ = false;
    bool pause_p2_ = false;
    bool cancel_roles_ = false;
    bool role_ready_ = false;
    std::size_t p0_active_count_ = 0;
    bool progress_valid_ = false;
    std::uint64_t progress_first_ = 0;
    std::uint64_t progress_end_ = 0;
    std::size_t progress_layer_ = 0;
    PrefetchStats stats_;
    std::thread worker_;
};

} // namespace ppr
