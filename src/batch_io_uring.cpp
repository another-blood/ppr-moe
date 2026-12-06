#include "ppr/batch_io.hpp"
#include "ppr/expert_buffer.hpp"
#include "ppr/startup_capacity.hpp"
#ifdef __linux__
#include "ppr/io_uring_ring.hpp"
#endif

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <utility>
#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <limits.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ppr {
namespace {

std::size_t max_single_block_bytes(const ExpertSource & source) {
    std::size_t maximum = 0;
    for (const auto role : roles) {
        for (std::size_t layer = 0; layer < source.layers(); ++layer) {
            if (source.has_role(layer, role)) {
                maximum = std::max(maximum, source.block(layer, 0, role).bytes);
            }
        }
    }
    return maximum;
}

std::size_t align_up_size(std::size_t value, std::size_t alignment) {
    const std::size_t rem = value % alignment;
    return rem == 0 ? value : capacity_add(value, alignment - rem);
}

std::size_t direct_slot_count(IoEngineConfig config) {
    if (config.direct_slots > 32) {
        throw Error(Failure::invalid_group, "invalid io_uring direct slot count (expected 1..32)");
    }
    if (config.engine != IoEngine::io_uring || config.direct_mode == IoDirectMode::off) {
        return 0;
    }
    if (config.direct_slots > 0) {
        return config.direct_slots;
    }
    return std::min<std::size_t>(std::max<std::size_t>(1, config.uring_qd), 8);
}

std::size_t direct_slot_stride_bytes(const ExpertSource & source) {
    const auto page = static_cast<std::size_t>(source.page_size());
    return align_up_size(capacity_add(max_single_block_bytes(source), capacity_mul(2, page)), page);
}

std::size_t failed_expert_for(const ExpertSource & source, std::size_t layer,
                              std::size_t first_expert, Role role, std::uint64_t offset,
                              std::size_t count) {
    const auto base = source.block(layer, first_expert, role);
    if (base.bytes == 0 || offset < base.offset) {
        return first_expert;
    }
    return first_expert + std::min<std::size_t>((offset - base.offset) / base.bytes, count - 1);
}

std::size_t total_read_bytes_for(const ExpertSource & source, std::size_t layer,
                                 std::size_t first_expert, Role role, std::size_t count,
                                 const Error & error) {
    if (error.failure != Failure::short_read && error.failure != Failure::io) {
        return error.bytes_read;
    }
    const auto base = source.block(layer, first_expert, role);
    if (base.bytes == 0 || error.offset < base.offset) {
        return error.bytes_read;
    }
    const auto consumed = error.offset - base.offset;
    if (count > SIZE_MAX / base.bytes || consumed >= count * base.bytes) {
        return error.bytes_read;
    }
    return consumed + error.bytes_read;
}

// Acquires up to `want_k` contiguous free bounce slots from `free_mask` (up to 32 slots).
// Picks the longest available contiguous run <= want_k so coalesced prefill extents read
// 2..4 contiguous blocks in one O_DIRECT I/O without extra memory, and degrades cleanly to
// 1 slot under contention without deadlocking.
bool acquire_contiguous_bounce(std::uint32_t & free_mask, std::size_t total_slots,
                               std::size_t want_k, std::size_t & out_start,
                               std::size_t & out_count) {
    if (free_mask == 0 || total_slots == 0) {
        return false;
    }
    const std::size_t cap = std::min<std::size_t>({want_k, std::size_t{4}, total_slots});
    std::size_t best_start = 0;
    std::size_t best_len = 0;
    std::size_t i = 0;
    while (i < total_slots) {
        if ((free_mask & (std::uint32_t{1} << i)) == 0) {
            ++i;
            continue;
        }
        std::size_t run = 1;
        while (run < cap && i + run < total_slots &&
               (free_mask & (std::uint32_t{1} << (i + run))) != 0) {
            ++run;
        }
        if (run > best_len) {
            best_start = i;
            best_len = run;
            if (best_len >= cap) {
                break;
            }
        }
        i += run;
    }
    if (best_len == 0) {
        return false;
    }
    for (std::size_t k = 0; k < best_len; ++k) {
        free_mask &= ~(std::uint32_t{1} << (best_start + k));
    }
    out_start = best_start;
    out_count = best_len;
    return true;
}

void release_contiguous_bounce(std::uint32_t & free_mask, std::size_t start, std::size_t count) {
    for (std::size_t k = 0; k < count; ++k) {
        free_mask |= (std::uint32_t{1} << (start + k));
    }
}

#ifdef __linux__
class LinuxUringBatchBackend final : public BatchIoBackend {
public:
    LinuxUringBatchBackend(std::shared_ptr<const ExpertSource> source,
                           std::shared_ptr<AllocationLedger> ledger,
                           IoEngineConfig config)
        : source_(std::move(source)), config_(config) {
        if (!source_ || !ledger) {
            throw Error(Failure::invalid_group, "invalid source or ledger for io_uring backend");
        }
        if (config_.uring_qd == 0 || config_.uring_qd > 256) {
            throw Error(Failure::invalid_group, "invalid io_uring queue depth (expected 1..256)");
        }
        if (config_.direct_slots > 32) {
            throw Error(Failure::invalid_group, "invalid io_uring direct slot count (expected 1..32)");
        }
        if (config_.direct_mode == IoDirectMode::auto_select && !source_->has_direct_io()) {
            config_.direct_mode = IoDirectMode::off;
        }
        if (config_.direct_mode != IoDirectMode::off && !source_->has_direct_io()) {
            throw Error(Failure::unsupported,
                        "O_DIRECT expert descriptor is unavailable for io_uring direct mode");
        }
        // Fail closed at construction if kernel io_uring is disabled or unsupported.
        IoUringRing probe(8, -1, false);
        (void) probe;

        const auto d_slots = direct_slot_count(config_);
        if (d_slots > 0) {
            direct_slots_ = d_slots;
            direct_slot_stride_ = direct_slot_stride_bytes(*source_);
            direct_bounce_ = ledger->allocate_aligned(
                capacity_mul(d_slots, direct_slot_stride_),
                static_cast<std::size_t>(source_->page_size()));
        }
    }

    std::size_t allocated_bytes() const override { return direct_bounce_.size(); }
    bool uses_direct_io() const override { return config_.direct_mode != IoDirectMode::off; }

    void execute_batch(std::size_t layer,
                       const std::vector<BatchReadTask> & tasks,
                       bool verify_block_identity,
                       bool single_issuer_thread,
                       bool use_direct_for_batch,
                       const DeferredCopy & copy_deferred,
                       const std::function<bool()> & external_abort,
                       const OnTaskDone & on_done,
                       const OnTaskError & on_error) override {
        if (tasks.empty()) {
            return;
        }
        bool & ring_poisoned = single_issuer_thread ? async_poisoned_ : sync_poisoned_;
        auto & ring_slot = single_issuer_thread ? async_ring_ : sync_ring_;
        if (ring_poisoned) {
            const auto & t0 = tasks[0];
            const auto blk0 = source_->block(layer, static_cast<std::size_t>(t0.expert), t0.role);
            const Error err(Failure::io, "io_uring ring poisoned after prior unrecoverable submit/drain failure",
                            0, EIO, blk0.offset);
            on_error(t0, std::make_exception_ptr(err), true, err.failure,
                     static_cast<std::size_t>(t0.expert), 0, 0, EIO, blk0.offset);
            return;
        }
        const bool use_direct = (config_.direct_mode != IoDirectMode::off) && use_direct_for_batch;
        if (!ring_slot) {
            std::vector<int> fixed_fds = source_->all_fds();
            const auto direct_fds = source_->all_direct_fds();
            fixed_fds.insert(fixed_fds.end(), direct_fds.begin(), direct_fds.end());
            ring_slot = std::make_unique<IoUringRing>(
                static_cast<std::uint32_t>(config_.uring_qd),
                fixed_fds, single_issuer_thread);
            if (direct_bounce_.data() && direct_bounce_.size() > 0) {
                (void) ring_slot->register_buffer(direct_bounce_.data(), direct_bounce_.size());
            }
        }
        IoUringRing & ring = *ring_slot;

        const std::uint64_t page_size = source_->page_size();
        const std::uint64_t page_mask = page_size - 1;
        const std::size_t max_inflight = use_direct
            ? std::min<std::size_t>(ring.capacity(), std::min(config_.uring_qd, direct_slots_))
            : std::min<std::size_t>(ring.capacity(), config_.uring_qd);

        struct TaskState {
            std::uint32_t shard = 0;
            std::uint64_t offset = 0;
            std::size_t block_bytes = 0;
            std::size_t total_bytes = 0;
            std::size_t done_bytes = 0;
            std::size_t bounce_idx = 0;
            std::size_t bounce_count = 0;
            std::size_t chunk_head_pad = 0;
            std::size_t chunk_want_payload = 0;
            bool pre_checked = false;
        };
        std::vector<TaskState> states(tasks.size());
        for (std::size_t i = 0; i < tasks.size(); ++i) {
            const auto & t = tasks[i];
            const auto blk = source_->block(layer, static_cast<std::size_t>(t.expert), t.role);
            states[i].shard = blk.shard;
            states[i].offset = blk.offset;
            states[i].block_bytes = blk.bytes;
            states[i].total_bytes = t.bytes * t.slot_count;
        }

        std::uint32_t free_mask = 0;
        if (use_direct) {
            free_mask = (direct_slots_ == 32)
                ? UINT32_MAX
                : ((std::uint32_t{1} << direct_slots_) - 1u);
        }

        std::deque<std::size_t> retry_queue;
        std::size_t next_idx = 0;
        std::size_t in_flight = 0;
        bool aborted = false;

        // Guarantees the drain-before-return contract on every exit path (including
        // io_uring_enter failures and arbitrary exception unwinds). If in-flight CQEs
        // cannot be cleanly drained, tears down and poisons the ring before returning
        // so stale completions can never corrupt a subsequent batch or reuse freed memory.
        struct DrainGuard {
            std::unique_ptr<IoUringRing> & ring_ptr;
            bool & poisoned;
            std::size_t & inflight;
            std::uint32_t & mask;
            bool direct;
            std::vector<TaskState> & st_vec;
            ~DrainGuard() noexcept {
                if (inflight == 0 && !poisoned) {
                    return;
                }
                if (ring_ptr && !poisoned) {
                    const std::size_t max_iters = inflight + 8;
                    for (std::size_t iter = 0; iter < max_iters && inflight > 0; ++iter) {
                        IoUringCompletion cqe{};
                        while (ring_ptr->pop_cqe(cqe)) {
                            if (inflight > 0) {
                                --inflight;
                            }
                            const auto idx = static_cast<std::size_t>(cqe.user_data);
                            if (direct && idx < st_vec.size() && st_vec[idx].bounce_count > 0) {
                                release_contiguous_bounce(mask, st_vec[idx].bounce_idx, st_vec[idx].bounce_count);
                                st_vec[idx].bounce_count = 0;
                            }
                        }
                        if (inflight == 0) {
                            return;
                        }
                        try {
                            (void) ring_ptr->submit_and_wait(1);
                        } catch (...) {
                            break;
                        }
                    }
                }
                if (inflight > 0 || poisoned) {
                    poisoned = true;
                    ring_ptr.reset();
                    inflight = 0;
                }
            }
        } drain_guard{ring_slot, ring_poisoned, in_flight, free_mask, use_direct, states};

        auto report_ppr_error = [&](std::size_t idx, const Error & error) {
            aborted = true;
            const auto & task = tasks[idx];
            const auto failed_exp = failed_expert_for(
                *source_, layer, static_cast<std::size_t>(task.expert), task.role,
                error.offset, task.slot_count);
            const auto read_total = total_read_bytes_for(
                *source_, layer, static_cast<std::size_t>(task.expert), task.role,
                task.slot_count, error);
            on_error(task, std::make_exception_ptr(error), true, error.failure, failed_exp,
                     error.bytes_read, read_total, error.system_error, error.offset);
        };

        auto report_read_failure = [&](std::size_t idx, int sys_err) {
            const auto & task = tasks[idx];
            const auto & st = states[idx];
            const auto failed_index = std::min(st.done_bytes / st.block_bytes, task.slot_count - 1);
            const auto failed_exp = static_cast<std::size_t>(task.expert) + failed_index;
            const auto failed_off = st.offset + failed_index * st.block_bytes;
            const auto failed_bytes = st.done_bytes - failed_index * st.block_bytes;
            const Error err(sys_err ? Failure::io : Failure::short_read,
                            "expert block read failed for layer " + std::to_string(layer) +
                            ", expert " + std::to_string(failed_exp) + ", role " +
                            role_name(task.role),
                            failed_bytes, sys_err, failed_off);
            report_ppr_error(idx, err);
        };

        auto try_enqueue_task = [&](std::size_t idx) -> bool {
            const auto & task = tasks[idx];
            auto & st = states[idx];
            if (use_direct && free_mask == 0) {
                return false;
            }
            if (!st.pre_checked) {
                st.pre_checked = true;
                try {
                    if (verify_block_identity) {
                        source_->check_pre_read_identity(st.offset, st.total_bytes, st.shard);
                    }
                    source_->record_read_request(task.slot_count);
                } catch (const Error & error) {
                    report_ppr_error(idx, error);
                    return false;
                } catch (...) {
                    aborted = true;
                    on_error(task, std::current_exception(), false, Failure::allocation,
                             static_cast<std::size_t>(task.expert), 0, 0, 0, st.offset);
                    return false;
                }
            }
            const int task_fd = use_direct ? source_->shard_direct_fd(st.shard)
                                           : source_->shard_fd(st.shard);
            const std::uint64_t cur_off = st.offset + st.done_bytes;
            const std::size_t remaining = st.total_bytes - st.done_bytes;
            bool used_fixed = false;
            if (!use_direct) {
                if (!ring.try_queue_read(task_fd, static_cast<std::uint64_t>(idx), cur_off,
                                         task.dest + st.done_bytes, remaining, &used_fixed)) {
                    return false;
                }
            } else {
                const std::size_t rem_blocks = std::max<std::size_t>(
                    1, (remaining + st.block_bytes - 1) / st.block_bytes);
                std::size_t bidx = 0;
                std::size_t bcnt = 0;
                if (!acquire_contiguous_bounce(free_mask, direct_slots_, rem_blocks, bidx, bcnt)) {
                    return false;
                }
                const std::size_t span_bytes = bcnt * direct_slot_stride_;
                const std::size_t max_payload = span_bytes - static_cast<std::size_t>(2 * page_size);
                const std::size_t want_payload = std::min(remaining, max_payload);
                const std::uint64_t aligned_off = cur_off & ~page_mask;
                const std::size_t head_pad = static_cast<std::size_t>(cur_off - aligned_off);
                const std::size_t aligned_len =
                    static_cast<std::size_t>((head_pad + want_payload + page_mask) & ~page_mask);
                if (!ring.try_queue_read(task_fd, static_cast<std::uint64_t>(idx), aligned_off,
                                         bounce_ptr(bidx), aligned_len, &used_fixed)) {
                    release_contiguous_bounce(free_mask, bidx, bcnt);
                    return false;
                }
                st.bounce_idx = bidx;
                st.bounce_count = bcnt;
                st.chunk_head_pad = head_pad;
                st.chunk_want_payload = want_payload;
            }
            if (used_fixed) {
                source_->record_uring_fixed_buf_req();
            }
            ++in_flight;
            return true;
        };

        while (true) {
            if (!aborted && external_abort && external_abort()) {
                aborted = true;
            }

            while (!aborted && in_flight < max_inflight && !retry_queue.empty()) {
                const std::size_t idx = retry_queue.front();
                if (!try_enqueue_task(idx)) {
                    break;
                }
                retry_queue.pop_front();
            }

            while (!aborted && in_flight < max_inflight && next_idx < tasks.size()) {
                if (external_abort && external_abort()) {
                    aborted = true;
                    break;
                }
                const std::size_t idx = next_idx;
                const auto & task = tasks[idx];
                if (task.slot_count == 1 && copy_deferred) {
                    bool hit = false;
                    try {
                        hit = copy_deferred(task.expert, task.role, task.dest, task.bytes);
                    } catch (const Error & error) {
                        report_ppr_error(idx, error);
                        break;
                    } catch (...) {
                        aborted = true;
                        on_error(task, std::current_exception(), false, Failure::allocation,
                                 static_cast<std::size_t>(task.expert), 0, 0, 0, states[idx].offset);
                        break;
                    }
                    if (hit) {
                        ++next_idx;
                        on_done(task, true, 0);
                        continue;
                    }
                }
                if (!try_enqueue_task(idx)) {
                    break;
                }
                ++next_idx;
            }

            if (in_flight == 0) {
                if (aborted || (next_idx >= tasks.size() && retry_queue.empty())) {
                    break;
                }
                continue;
            }

            try {
                const std::uint32_t queued = ring.pending_sqes();
                const std::uint32_t submitted = ring.submit_and_wait(1);
                if (queued > 0 || submitted > 0) {
                    source_->record_uring_submit(1, submitted);
                }
            } catch (const Error & error) {
                ring_poisoned = true;
                const std::size_t err_idx = std::min(next_idx > 0 ? next_idx - 1 : 0, tasks.size() - 1);
                report_ppr_error(err_idx, error);
                break;
            }

            IoUringCompletion cqe{};
            while (ring.pop_cqe(cqe)) {
                if (in_flight == 0 || cqe.user_data >= tasks.size()) {
                    ring_poisoned = true;
                    const Error err(Failure::io, "unexpected io_uring CQE user_data or in_flight underflow",
                                    0, EIO, states[0].offset);
                    report_ppr_error(0, err);
                    ring_slot.reset();
                    in_flight = 0;
                    break;
                }
                const auto idx = static_cast<std::size_t>(cqe.user_data);
                --in_flight;
                auto & st = states[idx];
                const auto & task = tasks[idx];
                if (use_direct) {
                    release_contiguous_bounce(free_mask, st.bounce_idx, st.bounce_count);
                    st.bounce_count = 0;
                }
                if (aborted) {
                    continue;
                }
                if (cqe.res == -EINTR || cqe.res == -EAGAIN) {
                    source_->record_uring_cqe_retry();
                    retry_queue.push_back(idx);
                    continue;
                }
                if (cqe.res <= 0) {
                    report_read_failure(idx, cqe.res < 0 ? -cqe.res : 0);
                    continue;
                }
                const auto got = static_cast<std::size_t>(cqe.res);
                if (!use_direct) {
                    st.done_bytes += std::min(got, st.total_bytes - st.done_bytes);
                    if (st.done_bytes < st.total_bytes) {
                        source_->record_uring_cqe_retry();
                        retry_queue.push_back(idx);
                        continue;
                    }
                } else {
                    if (got <= st.chunk_head_pad) {
                        report_read_failure(idx, 0);
                        continue;
                    }
                    const std::size_t got_payload = std::min(st.chunk_want_payload, got - st.chunk_head_pad);
                    std::memcpy(task.dest + st.done_bytes,
                                bounce_ptr(st.bounce_idx) + st.chunk_head_pad,
                                got_payload);
                    st.done_bytes += got_payload;
                    if (st.done_bytes < st.total_bytes) {
                        if (got_payload < st.chunk_want_payload) {
                            source_->record_uring_cqe_retry();
                        }
                        retry_queue.push_back(idx);
                        continue;
                    }
                }

                try {
                    source_->validate_and_advise_extent(
                        layer, static_cast<std::size_t>(task.expert), task.slot_count,
                        task.role, task.dest, st.total_bytes,
                        verify_block_identity, !use_direct);
                } catch (const Error & error) {
                    report_ppr_error(idx, error);
                    continue;
                } catch (...) {
                    aborted = true;
                    on_error(task, std::current_exception(), false, Failure::allocation,
                             static_cast<std::size_t>(task.expert), 0, st.total_bytes, 0, st.offset);
                    continue;
                }
                on_done(task, false, st.total_bytes);
            }
        }
    }

private:
    unsigned char * bounce_ptr(std::size_t idx) const {
        return static_cast<unsigned char *>(direct_bounce_.data()) + idx * direct_slot_stride_;
    }

    std::shared_ptr<const ExpertSource> source_;
    IoEngineConfig config_{};
    AllocationLedger::Allocation direct_bounce_;
    std::size_t direct_slots_ = 0;
    std::size_t direct_slot_stride_ = 0;
    std::unique_ptr<IoUringRing> sync_ring_;
    std::unique_ptr<IoUringRing> async_ring_;
    bool sync_poisoned_ = false;
    bool async_poisoned_ = false;
};
#endif

} // namespace

IoCapabilityProbe probe_io_capabilities(int fd) noexcept {
    IoCapabilityProbe probe;
#ifdef __linux__
    try {
        IoUringRing ring(8, -1, false);
        (void) ring;
        probe.io_uring_available = true;
        probe.io_uring_errno = 0;
    } catch (const Error & err) {
        probe.io_uring_available = false;
        probe.io_uring_errno = err.system_error ? err.system_error : ENOSYS;
    } catch (...) {
        probe.io_uring_available = false;
        probe.io_uring_errno = ENOSYS;
    }

    const long ps = ::sysconf(_SC_PAGESIZE);
    probe.o_direct_alignment = (ps > 0) ? static_cast<std::size_t>(ps) : std::size_t{4096};

#if defined(O_DIRECT)
    if (fd >= 0) {
        struct stat st{};
        if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
            const std::string proc_path = "/proc/self/fd/" + std::to_string(fd);
            const int dfd = ::open(proc_path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
            if (dfd < 0) {
                probe.o_direct_available = false;
                probe.o_direct_errno = errno;
            } else {
                void * buf = nullptr;
                const std::size_t align = std::max<std::size_t>(probe.o_direct_alignment, 4096);
                if (::posix_memalign(&buf, align, align) == 0 && buf != nullptr) {
                    const std::size_t want =
                        st.st_size > 0 ? std::min<std::size_t>(align, static_cast<std::size_t>(st.st_size)) : 0;
                    if (want == 0) {
                        probe.o_direct_available = true;
                        probe.o_direct_errno = 0;
                    } else {
                        const ssize_t rc = ::pread(dfd, buf, align, 0);
                        if (rc > 0) {
                            probe.o_direct_available = true;
                            probe.o_direct_errno = 0;
                        } else {
                            probe.o_direct_available = false;
                            probe.o_direct_errno = (rc < 0) ? errno : EIO;
                        }
                    }
                    std::free(buf);
                } else {
                    probe.o_direct_available = false;
                    probe.o_direct_errno = ENOMEM;
                }
                ::close(dfd);
            }
        } else {
            probe.o_direct_available = false;
            probe.o_direct_errno = errno ? errno : EINVAL;
        }
    }
#else
    (void) fd;
    probe.o_direct_available = false;
    probe.o_direct_errno = ENOTSUP;
#endif
#elif defined(__APPLE__) && defined(F_NOCACHE)
    probe.io_uring_available = false;
    probe.io_uring_errno = ENOSYS;
    const long ps = ::sysconf(_SC_PAGESIZE);
    probe.o_direct_alignment = (ps > 0) ? static_cast<std::size_t>(ps) : std::size_t{4096};
    if (fd >= 0) {
        struct stat st{};
        char pathbuf[PATH_MAX]{};
        if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) &&
            ::fcntl(fd, F_GETPATH, pathbuf) == 0 && pathbuf[0] != '\0') {
            const int dfd = ::open(pathbuf, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
            if (dfd < 0) {
                probe.o_direct_available = false;
                probe.o_direct_errno = errno;
            } else {
                struct stat dst{};
                if (::fstat(dfd, &dst) != 0 || !S_ISREG(dst.st_mode) ||
                    dst.st_dev != st.st_dev || dst.st_ino != st.st_ino) {
                    probe.o_direct_available = false;
                    probe.o_direct_errno = ESTALE;
                } else if (::fcntl(dfd, F_NOCACHE, 1) == 0) {
                    const int dflags = ::fcntl(dfd, F_GETFL);
                    if (dflags >= 0 && (dflags & O_NONBLOCK)) {
                        (void) ::fcntl(dfd, F_SETFL, dflags & ~O_NONBLOCK);
                    }
#ifdef F_RDAHEAD
                    (void) ::fcntl(dfd, F_RDAHEAD, 0);
#endif
                    const std::size_t align = std::max<std::size_t>(probe.o_direct_alignment, 4096);
                    void * buf = nullptr;
                    if (::posix_memalign(&buf, align, align) == 0 && buf != nullptr) {
                        const std::size_t want =
                            st.st_size > 0 ? std::min<std::size_t>(align, static_cast<std::size_t>(st.st_size)) : 0;
                        if (want == 0 || ::pread(dfd, buf, want, 0) > 0) {
                            probe.o_direct_available = true;
                            probe.o_direct_errno = 0;
                        } else {
                            probe.o_direct_available = false;
                            probe.o_direct_errno = errno ? errno : EIO;
                        }
                        std::free(buf);
                    } else {
                        probe.o_direct_available = false;
                        probe.o_direct_errno = ENOMEM;
                    }
                } else {
                    probe.o_direct_available = false;
                    probe.o_direct_errno = errno;
                }
                ::close(dfd);
            }
        } else {
            probe.o_direct_available = false;
            probe.o_direct_errno = errno ? errno : EINVAL;
        }
    }
#else
    (void) fd;
    probe.io_uring_available = false;
    probe.io_uring_errno = ENOSYS;
    probe.o_direct_available = false;
    probe.o_direct_errno = ENOTSUP;
#endif

    probe.reason = probe.io_uring_available
        ? "io_uring_ok"
        : ("io_uring_unavailable(errno=" + std::to_string(probe.io_uring_errno) + ")");
    if (fd >= 0) {
        probe.reason += probe.o_direct_available
            ? "+o_direct_ok"
            : ("+o_direct_unavailable(errno=" + std::to_string(probe.o_direct_errno) + ")");
    }
    return probe;
}

IoEngine BatchIoBackend::resolve_engine(IoEngineConfig config) {
    if (config.direct_slots > 32) {
        throw Error(Failure::invalid_group, "invalid io_uring direct slot count (expected 1..32)");
    }
    if (config.direct_slots != 0 &&
        (config.engine == IoEngine::pread || config.direct_mode == IoDirectMode::off)) {
        throw Error(Failure::invalid_group,
                    "PPR_IO_URING_DIRECT_SLOTS requires io_uring/auto and direct I/O enabled");
    }
    if (config.engine == IoEngine::pread) {
        return IoEngine::pread;
    }
    if (config.uring_qd == 0 || config.uring_qd > 256) {
        throw Error(Failure::invalid_group, "invalid io_uring queue depth (expected 1..256)");
    }
#ifdef __linux__
    try {
        IoUringRing probe(8, -1, false);
        (void) probe;
        return IoEngine::io_uring;
    } catch (const Error & err) {
        if (config.engine == IoEngine::auto_select && err.failure == Failure::unsupported) {
            return IoEngine::pread;
        }
        throw;
    }
#else
    if (config.engine == IoEngine::auto_select) {
        return IoEngine::pread;
    }
    throw Error(Failure::unsupported, "io_uring is only supported on Linux");
#endif
}

std::size_t BatchIoBackend::allocation_size(const ExpertSource & source, IoEngineConfig config) {
    const auto count = direct_slot_count(config);
    if (count == 0) {
        return 0;
    }
    const auto raw = capacity_mul(count, direct_slot_stride_bytes(source));
    return align_up_size(raw, static_cast<std::size_t>(source.page_size()));
}

std::unique_ptr<BatchIoBackend> BatchIoBackend::create(
    std::shared_ptr<const ExpertSource> source,
    std::shared_ptr<AllocationLedger> ledger,
    IoEngineConfig config) {
    if (config.engine == IoEngine::pread) {
        return nullptr;
    }
#ifdef __linux__
    if (config.engine == IoEngine::io_uring) {
        return std::make_unique<LinuxUringBatchBackend>(std::move(source), std::move(ledger), config);
    }
#endif
    throw Error(Failure::unsupported, "requested async batch I/O engine is unsupported on this platform");
}

} // namespace ppr
