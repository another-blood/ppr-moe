#include "ppr/io_uring_ring.hpp"
#include "ppr/expert_source.hpp"

#ifdef __linux__
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <linux/io_uring.h>
#include <string>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

namespace ppr {
namespace {

std::uint32_t round_up_pow2(std::uint32_t value) {
    std::uint32_t n = 8;
    const std::uint32_t target = std::clamp<std::uint32_t>(value, 8u, 256u);
    while (n < target) {
        n <<= 1;
    }
    return n;
}

int sys_io_uring_setup(std::uint32_t entries, io_uring_params * params) {
    return static_cast<int>(::syscall(__NR_io_uring_setup, entries, params));
}

int sys_io_uring_enter(int fd, std::uint32_t to_submit, std::uint32_t min_complete,
                       std::uint32_t flags) {
    return static_cast<int>(::syscall(__NR_io_uring_enter, fd, to_submit, min_complete,
                                      flags, nullptr, static_cast<std::size_t>(0)));
}

int sys_io_uring_register(int fd, std::uint32_t opcode, const void * arg, std::uint32_t nr_args) {
    return static_cast<int>(::syscall(__NR_io_uring_register, fd, opcode, arg, nr_args));
}

} // namespace

IoUringRing::IoUringRing(std::uint32_t entries, int fixed_fd0, bool single_issuer, int fixed_fd1)
    : IoUringRing(entries,
                  [&]() {
                      std::vector<int> fds;
                      if (fixed_fd0 >= 0) {
                          fds.push_back(fixed_fd0);
                      }
                      if (fixed_fd1 >= 0 && fixed_fd1 != fixed_fd0) {
                          fds.push_back(fixed_fd1);
                      }
                      return fds;
                  }(),
                  single_issuer) {}

IoUringRing::IoUringRing(std::uint32_t entries, const std::vector<int> & fixed_fds, bool single_issuer) {
    const std::uint32_t ring_entries = round_up_pow2(entries);
    io_uring_params params{};
#if defined(IORING_SETUP_COOP_TASKRUN)
    params.flags |= IORING_SETUP_COOP_TASKRUN;
#endif
#if defined(IORING_SETUP_SINGLE_ISSUER)
    if (single_issuer) {
        params.flags |= IORING_SETUP_SINGLE_ISSUER;
    }
#else
    (void) single_issuer;
#endif
    ring_fd_ = sys_io_uring_setup(ring_entries, &params);
    if (ring_fd_ < 0 && errno == EINVAL && params.flags != 0) {
        params = {};
        ring_fd_ = sys_io_uring_setup(ring_entries, &params);
    }
    if (ring_fd_ < 0) {
        const int code = errno;
        const Failure kind =
            (code == ENOSYS || code == EPERM || code == EACCES) ? Failure::unsupported : Failure::io;
        throw Error(kind, "io_uring_setup failed", 0, code);
    }

    try {
        sq_ring_size_ = params.sq_off.array + params.sq_entries * sizeof(std::uint32_t);
        cq_ring_size_ = params.cq_off.cqes + params.cq_entries * sizeof(io_uring_cqe);
        single_mmap_ = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (single_mmap_) {
            if (cq_ring_size_ > sq_ring_size_) {
                sq_ring_size_ = cq_ring_size_;
            }
            cq_ring_size_ = sq_ring_size_;
        }

        sq_ring_ptr_ = ::mmap(nullptr, sq_ring_size_, PROT_READ | PROT_WRITE,
                              MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQ_RING);
        if (sq_ring_ptr_ == MAP_FAILED) {
            sq_ring_ptr_ = nullptr;
            throw Error(Failure::io, "mmap io_uring SQ ring failed", 0, errno);
        }

        if (single_mmap_) {
            cq_ring_ptr_ = sq_ring_ptr_;
        } else {
            cq_ring_ptr_ = ::mmap(nullptr, cq_ring_size_, PROT_READ | PROT_WRITE,
                                  MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_CQ_RING);
            if (cq_ring_ptr_ == MAP_FAILED) {
                cq_ring_ptr_ = nullptr;
                throw Error(Failure::io, "mmap io_uring CQ ring failed", 0, errno);
            }
        }

        sqes_size_ = params.sq_entries * sizeof(io_uring_sqe);
        void * sqes_mem = ::mmap(nullptr, sqes_size_, PROT_READ | PROT_WRITE,
                                 MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQES);
        if (sqes_mem == MAP_FAILED) {
            throw Error(Failure::io, "mmap io_uring SQEs failed", 0, errno);
        }
        sqes_ = static_cast<io_uring_sqe *>(sqes_mem);

        auto * sq_base = static_cast<unsigned char *>(sq_ring_ptr_);
        auto * cq_base = static_cast<unsigned char *>(cq_ring_ptr_);
        sq_head_ = reinterpret_cast<std::uint32_t *>(sq_base + params.sq_off.head);
        sq_tail_ = reinterpret_cast<std::uint32_t *>(sq_base + params.sq_off.tail);
        sq_ring_mask_ = reinterpret_cast<std::uint32_t *>(sq_base + params.sq_off.ring_mask);
        sq_array_ = reinterpret_cast<std::uint32_t *>(sq_base + params.sq_off.array);
        sq_entries_ = params.sq_entries;
        sq_tail_local_ = __atomic_load_n(sq_tail_, __ATOMIC_ACQUIRE);
        sq_head_cached_ = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);

        cq_head_ = reinterpret_cast<std::uint32_t *>(cq_base + params.cq_off.head);
        cq_tail_ = reinterpret_cast<std::uint32_t *>(cq_base + params.cq_off.tail);
        cq_ring_mask_ = reinterpret_cast<std::uint32_t *>(cq_base + params.cq_off.ring_mask);
        cqes_ = reinterpret_cast<io_uring_cqe *>(cq_base + params.cq_off.cqes);
        cq_head_local_ = __atomic_load_n(cq_head_, __ATOMIC_ACQUIRE);

        std::vector<int> fds;
        fds.reserve(std::min<std::size_t>(fixed_fds.size(), 64));
        for (int candidate : fixed_fds) {
            if (candidate < 0 || fds.size() >= 64) {
                continue;
            }
            if (std::find(fds.begin(), fds.end(), candidate) == fds.end()) {
                fds.push_back(candidate);
            }
        }
        if (!fds.empty() &&
            sys_io_uring_register(ring_fd_, IORING_REGISTER_FILES, fds.data(),
                                  static_cast<std::uint32_t>(fds.size())) == 0) {
            registered_fds_ = std::move(fds);
        }
    } catch (...) {
        cleanup();
        throw;
    }
}

IoUringRing::~IoUringRing() {
    cleanup();
}

bool IoUringRing::register_buffer(void * ptr, std::size_t bytes) {
    if (ring_fd_ < 0 || !ptr || bytes == 0 || fixed_buf_registered_) {
        return fixed_buf_registered_;
    }
    struct iovec iov{};
    iov.iov_base = ptr;
    iov.iov_len = bytes;
    if (sys_io_uring_register(ring_fd_, IORING_REGISTER_BUFFERS, &iov, 1) == 0) {
        fixed_buf_registered_ = true;
        fixed_buf_base_ = reinterpret_cast<std::uintptr_t>(ptr);
        fixed_buf_size_ = bytes;
        return true;
    }
    return false;
}

void IoUringRing::cleanup() noexcept {
    if (ring_fd_ >= 0 && fixed_buf_registered_) {
        (void) sys_io_uring_register(ring_fd_, IORING_UNREGISTER_BUFFERS, nullptr, 0);
        fixed_buf_registered_ = false;
        fixed_buf_base_ = 0;
        fixed_buf_size_ = 0;
    }
    if (ring_fd_ >= 0 && !registered_fds_.empty()) {
        (void) sys_io_uring_register(ring_fd_, IORING_UNREGISTER_FILES, nullptr, 0);
        registered_fds_.clear();
    }
    if (sqes_) {
        ::munmap(sqes_, sqes_size_);
        sqes_ = nullptr;
        sqes_size_ = 0;
    }
    if (cq_ring_ptr_ && !single_mmap_) {
        ::munmap(cq_ring_ptr_, cq_ring_size_);
    }
    cq_ring_ptr_ = nullptr;
    cq_ring_size_ = 0;
    if (sq_ring_ptr_) {
        ::munmap(sq_ring_ptr_, sq_ring_size_);
        sq_ring_ptr_ = nullptr;
        sq_ring_size_ = 0;
    }
    if (ring_fd_ >= 0) {
        ::close(ring_fd_);
        ring_fd_ = -1;
    }
}

bool IoUringRing::try_queue_read(int fd, std::uint64_t user_data, std::uint64_t offset,
                                 void * destination, std::size_t bytes,
                                 bool * used_fixed_buf,
                                 std::uint16_t ioprio,
                                 bool force_async) {
    if (sq_tail_local_ - sq_head_cached_ >= sq_entries_) {
        sq_head_cached_ = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
        if (sq_tail_local_ - sq_head_cached_ >= sq_entries_) {
            return false;
        }
    }
    const std::uint32_t index = sq_tail_local_ & *sq_ring_mask_;
    auto & sqe = sqes_[index];
    std::memset(&sqe, 0, sizeof(sqe));

    int fixed_slot = -1;
    for (std::size_t i = 0; i < registered_fds_.size(); ++i) {
        if (registered_fds_[i] == fd) {
            fixed_slot = static_cast<int>(i);
            break;
        }
    }
    const auto len = static_cast<std::uint32_t>(std::min<std::size_t>(bytes, 0x7ffff000u));
    const auto addr = reinterpret_cast<std::uintptr_t>(destination);
    const bool use_fixed_buf = fixed_buf_registered_ &&
        addr >= fixed_buf_base_ &&
        static_cast<std::size_t>(addr - fixed_buf_base_) <= fixed_buf_size_ &&
        len <= fixed_buf_size_ - static_cast<std::size_t>(addr - fixed_buf_base_);

    sqe.opcode = use_fixed_buf ? IORING_OP_READ_FIXED : IORING_OP_READ;
    sqe.flags = fixed_slot >= 0 ? IOSQE_FIXED_FILE : 0;
#ifdef IOSQE_ASYNC
    if (force_async) {
        sqe.flags |= IOSQE_ASYNC;
        ++total_async_sqes_;
    }
#else
    (void) force_async;
#endif
    ++total_queued_sqes_;
    sqe.ioprio = ioprio;
    sqe.fd = fixed_slot >= 0 ? fixed_slot : fd;
    sqe.off = offset;
    sqe.addr = static_cast<std::uint64_t>(addr);
    sqe.len = len;
    if (use_fixed_buf) {
        sqe.buf_index = 0;
    }
    sqe.user_data = user_data;
    if (used_fixed_buf) {
        *used_fixed_buf = use_fixed_buf;
    }
    sq_array_[index] = index;
    ++sq_tail_local_;
    ++pending_sqes_;
    return true;
}

std::uint32_t IoUringRing::submit_and_wait(std::uint32_t min_complete) {
    if (pending_sqes_ > 0) {
        __atomic_store_n(sq_tail_, sq_tail_local_, __ATOMIC_RELEASE);
    }
    if (pending_sqes_ == 0 && min_complete == 0) {
        return 0;
    }
    auto reconcile_pending = [&]() {
        sq_head_cached_ = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
        pending_sqes_ = sq_tail_local_ - sq_head_cached_;
    };
    constexpr std::uint32_t max_busy_retries = 64;
    std::uint32_t busy_retries = 0;
    std::uint32_t total_submitted = 0;
    while (pending_sqes_ > 0 || min_complete > 0) {
        const std::uint32_t to_submit = pending_sqes_;
        const std::uint32_t flags = min_complete > 0 ? IORING_ENTER_GETEVENTS : 0;
        const int rc = sys_io_uring_enter(ring_fd_, to_submit, min_complete, flags);
        if (rc < 0) {
            const int code = errno;
            if (code == EINTR) {
                reconcile_pending();
                continue;
            }
            if (code == EAGAIN || code == EBUSY) {
                reconcile_pending();
                if (min_complete == 0) {
                    break;
                }
                if (++busy_retries > max_busy_retries) {
                    throw Error(Failure::io, "io_uring_enter persistent EAGAIN/EBUSY", 0, code);
                }
                continue;
            }
            reconcile_pending();
            throw Error(Failure::io, "io_uring_enter failed", 0, code);
        }
        const auto submitted = static_cast<std::uint32_t>(rc);
        total_submitted += submitted;
        if (submitted > 0) {
            busy_retries = 0;
        }
        reconcile_pending();
        if (min_complete > 0) {
            const std::uint32_t cq_tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            if (cq_tail - cq_head_local_ >= min_complete) {
                min_complete = 0;
                busy_retries = 0;
            }
        }
        if (pending_sqes_ == 0 && min_complete == 0) {
            break;
        }
        if (submitted == 0 && min_complete == 0) {
            break;
        }
    }
    return total_submitted;
}

bool IoUringRing::pop_cqe(IoUringCompletion & out) {
    const std::uint32_t tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
    if (cq_head_local_ == tail) {
        return false;
    }
    const auto & cqe = cqes_[cq_head_local_ & *cq_ring_mask_];
    out.user_data = cqe.user_data;
    out.res = cqe.res;
    ++cq_head_local_;
    __atomic_store_n(cq_head_, cq_head_local_, __ATOMIC_RELEASE);
    return true;
}

} // namespace ppr
#else
namespace ppr {
IoUringRing::IoUringRing(std::uint32_t, int, bool, int) {
    throw Error(Failure::unsupported, "io_uring is only supported on Linux");
}
IoUringRing::IoUringRing(std::uint32_t, const std::vector<int> &, bool) {
    throw Error(Failure::unsupported, "io_uring is only supported on Linux");
}
IoUringRing::~IoUringRing() = default;
bool IoUringRing::register_buffer(void *, std::size_t) { return false; }
void IoUringRing::cleanup() noexcept {}
bool IoUringRing::try_queue_read(int, std::uint64_t, std::uint64_t, void *, std::size_t, bool *, std::uint16_t, bool) { return false; }
std::uint32_t IoUringRing::submit_and_wait(std::uint32_t) { return 0; }
bool IoUringRing::pop_cqe(IoUringCompletion &) { return false; }
} // namespace ppr
#endif
