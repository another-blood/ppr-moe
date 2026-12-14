#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct io_uring_sqe;
struct io_uring_cqe;

namespace ppr {

struct IoUringCompletion {
    std::uint64_t user_data = 0;
    std::int32_t res = 0;
};

// Minimal, zero-dependency Linux io_uring wrapper using <linux/io_uring.h> syscalls.
// Supports fixed-file registration (multiple shard fds: buffered + O_DIRECT) and fixed-buffer
// registration (IORING_OP_READ_FIXED) with automatic fallback to IORING_OP_READ.
// Strictly single-issuer when single_issuer == true.
class IoUringRing {
public:
    explicit IoUringRing(std::uint32_t entries, int fixed_fd0 = -1,
                         bool single_issuer = false, int fixed_fd1 = -1);
    IoUringRing(std::uint32_t entries, const std::vector<int> & fixed_fds,
                bool single_issuer = false);
    ~IoUringRing();

    IoUringRing(const IoUringRing &) = delete;
    IoUringRing & operator=(const IoUringRing &) = delete;

    std::uint32_t capacity() const { return sq_entries_; }
    std::uint32_t pending_sqes() const { return pending_sqes_; }
    std::uint64_t total_queued_sqes() const { return total_queued_sqes_; }
    std::uint64_t total_async_sqes() const { return total_async_sqes_; }
    bool fixed_file_registered() const { return !registered_fds_.empty(); }
    bool fixed_buffer_registered() const { return fixed_buf_registered_; }

    // Best-effort IORING_REGISTER_BUFFERS for one contiguous buffer (e.g. O_DIRECT bounce).
    // Returns false silently if kernel/RLIMIT_MEMLOCK refuses registration; callers fall back
    // seamlessly to IORING_OP_READ.
    bool register_buffer(void * ptr, std::size_t bytes);

    // Queues one IORING_OP_READ (or IORING_OP_READ_FIXED when destination lies strictly inside
    // the registered buffer) without entering the kernel yet. Returns false if SQ ring is full.
    // When force_async == true, sets IOSQE_ASYNC so buffered reads do not block the caller thread
    // inside io_uring_enter(to_submit, 0) on page-cache copy_to_user / folio setup.
    bool try_queue_read(int fd, std::uint64_t user_data, std::uint64_t offset,
                        void * destination, std::size_t bytes,
                        bool * used_fixed_buf = nullptr,
                        std::uint16_t ioprio = 0,
                        bool force_async = false);

    // Publishes all queued SQEs and calls io_uring_enter(). When min_complete > 0,
    // waits until at least min_complete CQEs are available. Retries EINTR.
    std::uint32_t submit_and_wait(std::uint32_t min_complete);

    // Pops one completion from the CQ ring if available.
    bool pop_cqe(IoUringCompletion & out);

private:
    void cleanup() noexcept;

    int ring_fd_ = -1;
    std::vector<int> registered_fds_;
    bool fixed_buf_registered_ = false;
    std::uintptr_t fixed_buf_base_ = 0;
    std::size_t fixed_buf_size_ = 0;
    bool single_mmap_ = false;

    void * sq_ring_ptr_ = nullptr;
    std::size_t sq_ring_size_ = 0;
    void * cq_ring_ptr_ = nullptr;
    std::size_t cq_ring_size_ = 0;
    io_uring_sqe * sqes_ = nullptr;
    std::size_t sqes_size_ = 0;

    std::uint32_t * sq_head_ = nullptr;
    std::uint32_t * sq_tail_ = nullptr;
    std::uint32_t * sq_ring_mask_ = nullptr;
    std::uint32_t * sq_array_ = nullptr;
    std::uint32_t sq_entries_ = 0;
    std::uint32_t sq_tail_local_ = 0;
    std::uint32_t sq_head_cached_ = 0;
    std::uint32_t pending_sqes_ = 0;
    std::uint64_t total_queued_sqes_ = 0;
    std::uint64_t total_async_sqes_ = 0;

    std::uint32_t * cq_head_ = nullptr;
    std::uint32_t * cq_tail_ = nullptr;
    std::uint32_t * cq_ring_mask_ = nullptr;
    io_uring_cqe * cqes_ = nullptr;
    std::uint32_t cq_head_local_ = 0;
};

} // namespace ppr
