#pragma once

#include "ppr/batch_io.hpp"
#include "ppr/expert_source.hpp"

#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>

namespace ppr {

struct AllocationStats {
    std::size_t budget = 0;
    std::size_t allocated = 0;
    std::size_t peak = 0;
};

class AllocationLedger : public std::enable_shared_from_this<AllocationLedger> {
public:
    class Allocation {
    public:
        Allocation() = default;
        ~Allocation();
        Allocation(Allocation && other) noexcept;
        Allocation & operator=(Allocation && other) noexcept;
        Allocation(const Allocation &) = delete;
        Allocation & operator=(const Allocation &) = delete;

        void * data() const { return data_; }
        std::size_t size() const { return size_; }

    private:
        friend class AllocationLedger;
        Allocation(std::shared_ptr<AllocationLedger> ledger, void * data, std::size_t size);
        void reset() noexcept;
        std::shared_ptr<AllocationLedger> ledger_;
        void * data_ = nullptr;
        std::size_t size_ = 0;
    };

    static std::shared_ptr<AllocationLedger> create(std::size_t budget);
    Allocation allocate(std::size_t bytes);
    Allocation allocate_aligned(std::size_t bytes, std::size_t alignment);
    AllocationStats stats() const;

private:
    explicit AllocationLedger(std::size_t budget);
    mutable std::mutex mutex_;
    AllocationStats stats_;
};

struct BufferStats {
    std::uint64_t groups_ready = 0;
    std::uint64_t groups_failed = 0;
    std::uint64_t groups_released = 0;
    std::uint64_t blocks_read = 0;
    std::uint64_t bytes_read = 0;
    std::uint64_t cached_blocks = 0;
    std::size_t bank_bytes = 0;
    std::size_t slots = 0;
    std::size_t peak_used_bytes = 0;
};

enum class GroupState { idle, preparing, ready, failed };

// Optional 7.3 & phase-selective O_DIRECT behavior. All fields default to audited baseline.
struct PrepareOptions {
    bool coalesce_contiguous = false;
    bool group_identity_check = false;
    bool allow_direct_io = true;
};

struct GroupStatus {
    GroupState state = GroupState::idle;
    std::uint64_t generation = 0;
    std::size_t layer = 0;
    std::optional<Failure> failure;
    std::size_t failed_expert = 0;
    Role failed_role = Role::gate;
    std::size_t failed_bytes_read = 0;
    int system_error = 0;
    std::uint64_t file_offset = 0;
};

class ExpertBuffer {
    struct Storage;

public:
    class Lease {
    public:
        ~Lease();
        Lease(Lease && other) noexcept;
        Lease & operator=(Lease &&) = delete;
        Lease(const Lease &) = delete;
        Lease & operator=(const Lease &) = delete;

        const void * data(Role role) const;
        std::size_t slots() const { return slots_; }
        std::uint64_t generation() const { return generation_; }

    private:
        friend class ExpertBuffer;
        Lease(std::shared_ptr<Storage> storage, std::size_t slots, std::uint64_t generation);
        std::shared_ptr<Storage> storage_;
        std::size_t slots_;
        std::uint64_t generation_;
    };

    // AsyncGroup supports concurrent P0 reads into disjoint Bank slices and
    // dynamic multi-round ready/coalesce execution without extra Bank memory.
    class AsyncGroup {
    public:
        ~AsyncGroup();
        AsyncGroup(AsyncGroup && other) noexcept;
        AsyncGroup & operator=(AsyncGroup &&) = delete;
        AsyncGroup(const AsyncGroup &) = delete;
        AsyncGroup & operator=(const AsyncGroup &) = delete;

        const void * data(Role role) const;
        std::size_t slots() const { return slots_; }
        std::size_t missing_task_count() const { return missing_tasks_; }
        // Number of expert-role blocks covered by the queued tasks (>= task count).
        std::size_t missing_block_count() const { return missing_blocks_; }
        std::uint64_t disk_blocks_read() const;
        void set_disk_blocks_sink(std::uint64_t * sink) noexcept { disk_blocks_sink_ = sink; }
        bool all_ready() const;
        bool has_error() const;
        bool is_slot_ready(std::size_t slot) const;
        std::size_t ready_uncomputed(const bool * computed) const;
        // Wait until ready_uncomputed(computed) >= target_count, all_ready, abort,
        // or timeout_us expires (timeout_us == 0 means unbounded wait).
        void wait_for_batch(const bool * computed, std::size_t target_count, std::uint64_t timeout_us);
        // Wait for all in-flight P0 worker tasks to complete, commit BufferStats,
        // and rethrow any worker exception. Idempotent once finalized.
        void wait_all_and_finalize();

    private:
        friend class ExpertBuffer;
        AsyncGroup(std::shared_ptr<Storage> storage, std::size_t slots, std::size_t missing_tasks,
                   std::size_t missing_blocks);
        std::shared_ptr<Storage> storage_;
        std::size_t slots_ = 0;
        std::size_t missing_tasks_ = 0;
        std::size_t missing_blocks_ = 0;
        bool finalized_ = false;
        std::uint64_t * disk_blocks_sink_ = nullptr;
    };

    ExpertBuffer(std::shared_ptr<const ExpertSource> source,
                 std::shared_ptr<AllocationLedger> ledger, std::size_t slots,
                 std::size_t p0_io_threads = 1,
                 IoEngineConfig io_config = {});
    static std::size_t allocation_size(const ExpertSource & source, std::size_t slots,
                                       IoEngineConfig io_config = {});
    ExpertBuffer(const ExpertBuffer &) = delete;
    ExpertBuffer & operator=(const ExpertBuffer &) = delete;

    // Each role is packed using its native expert stride for this layer.
    // The caller keeps the returned lease until the synchronous consumer is done.
    using CachedBlock = std::function<bool(std::int32_t, Role, void *, std::size_t)>;
    Lease prepare(std::size_t layer, const std::int32_t * expert_ids, std::size_t count,
                  const CachedBlock & copy_cached = {},
                  const PrepareOptions & options = {});
    // Starts an async concurrent P0 preparation group:
    //   - copy_immediate fills already-resident blocks synchronously (zero disk wait)
    //   - copy_deferred (optional) is invoked by P0 worker threads before source_->read()
    //     for blocks not immediately resident (e.g., in-flight HS prefetch).
    // With coalesce_contiguous, contiguous missing experts of one role are read with
    // one pread only when copy_deferred is empty; with group_identity_check the file
    // identity is verified once before the group and once before publishing ready.
    AsyncGroup prepare_async(std::size_t layer, const std::int32_t * expert_ids, std::size_t count,
                             const CachedBlock & copy_immediate,
                             const CachedBlock & copy_deferred = {},
                             const PrepareOptions & options = {});
    // Zero-copy external destination preparation (used by Stage-B1 BankClass SlotPool):
    // reads missing experts directly into caller-owned physical slots (`dest_ptrs[slot][role]`),
    // skipping any slot marked `already_ready[slot] == true` with zero copies, while reusing
    // this bank's BatchIoBackend (O_DIRECT bounce pool / io_uring ring) and P0 worker pool.
    void prepare_external(std::size_t layer, const std::int32_t * expert_ids, std::size_t count,
                          const std::array<unsigned char *, 3> * dest_ptrs,
                          const std::uint8_t * already_ready,
                          const CachedBlock & copy_cached = {},
                          const PrepareOptions & options = {});
    AsyncGroup prepare_external_async(std::size_t layer, const std::int32_t * expert_ids,
                                      std::size_t count,
                                      const std::array<unsigned char *, 3> * dest_ptrs,
                                      const std::uint8_t * already_ready,
                                      const CachedBlock & copy_deferred = {},
                                      const PrepareOptions & options = {});
    std::size_t p0_io_threads() const;
    BufferStats stats() const;
    GroupStatus status() const;

private:
    std::shared_ptr<Storage> storage_;
};

} // namespace ppr
