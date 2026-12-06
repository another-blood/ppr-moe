#include "ppr/ss_prefetch.hpp"

#ifdef __linux__
#include "ppr/io_uring_ring.hpp"
#include <sys/syscall.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <unistd.h>

namespace ppr {
namespace {

constexpr std::array<Role, 3> kRoles = {Role::gate, Role::up, Role::down};

#ifdef __linux__
// Linux IOPRIO_PRIO_VALUE(IOPRIO_CLASS_BE=2, data=7) without requiring <linux/ioprio.h>.
constexpr std::uint16_t kLinuxIoPrioBeLowest = static_cast<std::uint16_t>((2U << 13) | 7U);
constexpr int kLinuxIoPrioWhoProcess = 1;
#endif

std::size_t align_up_page(std::size_t n, std::size_t page) noexcept {
    return (n + page - 1) & ~(page - 1);
}

bool pread_all_exact(int fd, std::uint64_t offset, unsigned char * dst, std::size_t bytes) noexcept {
    std::size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, dst + done, bytes - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        done += static_cast<std::size_t>(n);
    }
    return true;
}

void apply_linux_low_io_priority() noexcept {
#ifdef __linux__
#ifdef SYS_ioprio_set
    (void) ::syscall(SYS_ioprio_set, kLinuxIoPrioWhoProcess, 0, static_cast<int>(kLinuxIoPrioBeLowest));
#endif
    const int ignored = ::nice(10);
    (void) ignored;
#endif
}

struct BounceBuf {
    std::vector<unsigned char> raw;
    unsigned char * ensure_aligned(std::size_t bytes, std::size_t page) {
        const std::size_t need = bytes + page;
        if (raw.size() < need) {
            raw.resize(need);
        }
        const auto p = reinterpret_cast<std::uintptr_t>(raw.data());
        const auto aligned = (p + static_cast<std::uintptr_t>(page - 1)) &
                             ~static_cast<std::uintptr_t>(page - 1);
        return reinterpret_cast<unsigned char *>(aligned);
    }
};

class PosixPreadPoolBackend final : public StorageIoBackend {
public:
    PosixPreadPoolBackend(std::size_t n_workers, bool supports_direct, std::size_t page_size)
        : bounces_(std::max<std::size_t>(1, n_workers)),
          supports_direct_(supports_direct),
          page_size_(page_size ? page_size : 4096) {}

    StorageIoCapabilities capabilities() const noexcept override {
        StorageIoCapabilities caps;
        caps.backend_name = "posix_pread_pool";
        caps.supports_async_queue = false;
        caps.supports_kernel_cancel = false;
        caps.supports_direct_io = supports_direct_;
#ifdef __linux__
        caps.supports_os_io_priority = true;
#else
        caps.supports_os_io_priority = false;
#endif
        caps.alignment_bytes = page_size_;
        return caps;
    }

    void configure_worker_thread(IoPriority priority) noexcept override {
        if (priority == IoPriority::p2_prefetch) {
            apply_linux_low_io_priority();
        }
    }

    bool read_expert_roles(std::size_t worker_idx,
                           const ExpertSource & source,
                           std::size_t phys_layer,
                           std::size_t expert,
                           const std::array<unsigned char *, 3> & dst_ptrs,
                           bool use_direct,
                           IoPriority /*priority*/,
                           std::size_t & out_bytes) noexcept override {
        out_bytes = 0;
        try {
            const bool direct = use_direct && source.has_direct_io();
            const std::size_t page = static_cast<std::size_t>(source.page_size());
            const std::uint64_t page_mask = static_cast<std::uint64_t>(page - 1);
            auto & bounce = bounces_[worker_idx % bounces_.size()];

            source.verify_identity();
            std::size_t total = 0;
            for (std::size_t r = 0; r < 3; ++r) {
                if (!source.has_role(phys_layer, kRoles[r]) || dst_ptrs[r] == nullptr) {
                    continue;
                }
                const auto blk = source.block(phys_layer, expert, kRoles[r]);
                if (blk.bytes == 0) {
                    continue;
                }
                const int fd = direct ? source.shard_direct_fd(blk.shard) : source.shard_fd(blk.shard);
                if (fd < 0) {
                    return false;
                }
                if (direct) {
                    const std::uint64_t aligned_off = blk.offset & ~page_mask;
                    const std::size_t head = static_cast<std::size_t>(blk.offset - aligned_off);
                    const std::size_t need_end = head + blk.bytes;
                    const std::size_t read_len = align_up_page(need_end, page);
                    if (head == 0 && read_len == blk.bytes &&
                        (reinterpret_cast<std::uintptr_t>(dst_ptrs[r]) & page_mask) == 0) {
                        if (!pread_all_exact(fd, aligned_off, dst_ptrs[r], read_len)) {
                            return false;
                        }
                    } else {
                        unsigned char * aligned_buf = bounce.ensure_aligned(read_len, page);
                        if (!pread_all_exact(fd, aligned_off, aligned_buf, read_len)) {
                            return false;
                        }
                        std::memcpy(dst_ptrs[r], aligned_buf + head, blk.bytes);
                    }
                } else {
                    if (!pread_all_exact(fd, blk.offset, dst_ptrs[r], blk.bytes)) {
                        return false;
                    }
                }
                source.record_read_request(1);
                total += blk.bytes;
            }
            source.verify_identity();
            for (std::size_t r = 0; r < 3; ++r) {
                if (!source.has_role(phys_layer, kRoles[r]) || dst_ptrs[r] == nullptr) {
                    continue;
                }
                const auto blk = source.block(phys_layer, expert, kRoles[r]);
                if (blk.bytes == 0) {
                    continue;
                }
                source.validate_and_advise_extent(
                    phys_layer, expert, 1, kRoles[r], dst_ptrs[r], blk.bytes,
                    /*verify_block_identity=*/false, /*apply_fadv_dontneed=*/false);
            }
            out_bytes = total;
            return true;
        } catch (...) {
            return false;
        }
    }

private:
    std::vector<BounceBuf> bounces_;
    bool supports_direct_ = false;
    std::size_t page_size_ = 4096;
};

#ifdef __linux__
class LinuxIoUringBackend final : public StorageIoBackend {
public:
    LinuxIoUringBackend(const ExpertSource & source, std::size_t n_workers)
        : supports_direct_(source.has_direct_io()),
          page_size_(static_cast<std::size_t>(source.page_size())) {
        const std::size_t count = std::max<std::size_t>(1, n_workers);
        std::vector<int> fixed_fds = source.all_fds();
        for (int dfd : source.all_direct_fds()) {
            if (dfd >= 0) {
                fixed_fds.push_back(dfd);
            }
        }
        workers_.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            auto ws = std::make_unique<WorkerState>();
            // Dedicated lightweight P2 ring per worker (QD=8; single_issuer=false because
            // created on main thread and used exclusively by its bound worker thread).
            ws->ring = std::make_unique<IoUringRing>(8U, fixed_fds, /*single_issuer=*/false);
            workers_.push_back(std::move(ws));
        }
    }

    StorageIoCapabilities capabilities() const noexcept override {
        StorageIoCapabilities caps;
        caps.backend_name = "linux_io_uring";
        caps.supports_async_queue = true;
        caps.supports_kernel_cancel = true;
        caps.supports_direct_io = supports_direct_;
        caps.supports_os_io_priority = true;
        caps.alignment_bytes = page_size_;
        return caps;
    }

    void configure_worker_thread(IoPriority priority) noexcept override {
        if (priority == IoPriority::p2_prefetch) {
            apply_linux_low_io_priority();
        }
    }

    bool read_expert_roles(std::size_t worker_idx,
                           const ExpertSource & source,
                           std::size_t phys_layer,
                           std::size_t expert,
                           const std::array<unsigned char *, 3> & dst_ptrs,
                           bool use_direct,
                           IoPriority priority,
                           std::size_t & out_bytes) noexcept override {
        out_bytes = 0;
        try {
            auto & ws = *workers_[worker_idx % workers_.size()];
            const bool direct = use_direct && source.has_direct_io();
            const std::size_t page = static_cast<std::size_t>(source.page_size());
            const std::uint64_t page_mask = static_cast<std::uint64_t>(page - 1);
            const std::uint16_t ioprio = (priority == IoPriority::p2_prefetch) ? kLinuxIoPrioBeLowest : 0U;

            struct PendingRole {
                Role role = Role::gate;
                int fd = -1;
                std::uint64_t aligned_off = 0;
                std::size_t head = 0;
                std::size_t bytes = 0;
                std::size_t read_len = 0;
                std::size_t done = 0;
                unsigned char * dst = nullptr;
                unsigned char * buf = nullptr;
                bool direct_into_dst = false;
            };
            std::array<PendingRole, 3> ops{};
            std::size_t n_ops = 0;
            std::size_t total_bytes = 0;

            source.verify_identity();
            for (std::size_t r = 0; r < 3; ++r) {
                if (!source.has_role(phys_layer, kRoles[r]) || dst_ptrs[r] == nullptr) {
                    continue;
                }
                const auto blk = source.block(phys_layer, expert, kRoles[r]);
                if (blk.bytes == 0) {
                    continue;
                }
                const int fd = direct ? source.shard_direct_fd(blk.shard) : source.shard_fd(blk.shard);
                if (fd < 0) {
                    return false;
                }
                auto & op = ops[n_ops];
                op.role = kRoles[r];
                op.fd = fd;
                op.bytes = blk.bytes;
                op.dst = dst_ptrs[r];
                op.aligned_off = direct ? (blk.offset & ~page_mask) : blk.offset;
                op.head = direct ? static_cast<std::size_t>(blk.offset - op.aligned_off) : 0;
                const std::size_t need_end = op.head + blk.bytes;
                op.read_len = direct ? align_up_page(need_end, page) : need_end;
                if (op.head == 0 && op.read_len == blk.bytes &&
                    (!direct || (reinterpret_cast<std::uintptr_t>(op.dst) & page_mask) == 0)) {
                    op.buf = op.dst;
                    op.direct_into_dst = true;
                } else {
                    op.buf = ws.bounces[n_ops].ensure_aligned(op.read_len, page);
                    op.direct_into_dst = false;
                }
                total_bytes += blk.bytes;
                ++n_ops;
            }
            if (n_ops == 0) {
                return true;
            }

            std::size_t inflight = 0;
            for (std::size_t i = 0; i < n_ops; ++i) {
                if (!ws.ring->try_queue_read(ops[i].fd, static_cast<std::uint64_t>(i),
                                             ops[i].aligned_off, ops[i].buf, ops[i].read_len,
                                             nullptr, ioprio)) {
                    return false;
                }
                source.record_read_request(1);
                ++inflight;
            }
            source.record_uring_submit(1, inflight);

            bool ok = true;
            while (inflight > 0) {
                ws.ring->submit_and_wait(1U);
                IoUringCompletion cqe{};
                while (ws.ring->pop_cqe(cqe)) {
                    --inflight;
                    const std::size_t idx = static_cast<std::size_t>(cqe.user_data);
                    if (idx >= n_ops) {
                        ok = false;
                        continue;
                    }
                    auto & op = ops[idx];
                    if (cqe.res < 0) {
                        if (-cqe.res == EINTR || -cqe.res == EAGAIN) {
                            if (ws.ring->try_queue_read(op.fd, static_cast<std::uint64_t>(idx),
                                                        op.aligned_off + op.done,
                                                        op.buf + op.done,
                                                        op.read_len - op.done,
                                                        nullptr, ioprio)) {
                                source.record_uring_cqe_retry();
                                ++inflight;
                                continue;
                            }
                        }
                        ok = false;
                        continue;
                    }
                    if (cqe.res == 0) {
                        ok = false;
                        continue;
                    }
                    op.done += static_cast<std::size_t>(cqe.res);
                    if (op.done < op.head + op.bytes) {
                        // Partial read: queue remainder (buffered/aligned)
                        const std::size_t rem = op.read_len - op.done;
                        if (rem > 0 && ws.ring->try_queue_read(op.fd, static_cast<std::uint64_t>(idx),
                                                               op.aligned_off + op.done,
                                                               op.buf + op.done, rem,
                                                               nullptr, ioprio)) {
                            source.record_uring_cqe_retry();
                            ++inflight;
                        } else {
                            ok = false;
                        }
                    } else if (!op.direct_into_dst) {
                        std::memcpy(op.dst, op.buf + op.head, op.bytes);
                    }
                }
            }
            if (!ok) {
                return false;
            }
            source.verify_identity();
            for (std::size_t i = 0; i < n_ops; ++i) {
                source.validate_and_advise_extent(
                    phys_layer, expert, 1, ops[i].role, ops[i].dst, ops[i].bytes,
                    /*verify_block_identity=*/false, /*apply_fadv_dontneed=*/false);
            }
            out_bytes = total_bytes;
            return true;
        } catch (...) {
            return false;
        }
    }

private:
    struct WorkerState {
        std::unique_ptr<IoUringRing> ring;
        std::array<BounceBuf, 3> bounces;
    };
    std::vector<std::unique_ptr<WorkerState>> workers_;
    bool supports_direct_ = false;
    std::size_t page_size_ = 4096;
};
#endif

} // namespace

const char * env_prefetch_policy_name(EnvPrefetchPolicy policy) noexcept {
    switch (policy) {
        case EnvPrefetchPolicy::disabled: return "disabled";
        case EnvPrefetchPolicy::ss_to_host_hs: return "ss_to_host_hs";
        case EnvPrefetchPolicy::ss_to_unified_cs: return "ss_to_unified_cs";
        case EnvPrefetchPolicy::legacy_cpu_cs: return "legacy_cpu_cs";
    }
    return "disabled";
}

EnvPrefetchPolicy select_env_prefetch_policy(bool all_strong_uma,
                                             bool has_host_hs,
                                             bool all_resident) noexcept {
    if (all_resident) {
        return EnvPrefetchPolicy::disabled;
    }
    if (has_host_hs) {
        return EnvPrefetchPolicy::ss_to_host_hs;
    }
    if (all_strong_uma) {
        return EnvPrefetchPolicy::ss_to_unified_cs;
    }
    return EnvPrefetchPolicy::disabled;
}

BypassPrefetchRing::BypassPrefetchRing(const ExpertSource & source, std::size_t n_slots)
    : source_(&source),
      page_size_(static_cast<std::size_t>(source.page_size() > 0 ? source.page_size() : 4096)) {
    const std::size_t count = std::max<std::size_t>(1, n_slots);
    std::size_t max_stride = 0;
    for (std::size_t l = 0; l < source.layers(); ++l) {
        if (!source.is_moe_layer(l)) {
            continue;
        }
        std::size_t s = 0;
        for (std::size_t r = 0; r < 3; ++r) {
            if (source.has_role(l, kRoles[r])) {
                s += align_up_page(source.block(l, 0, kRoles[r]).bytes, page_size_);
            }
        }
        max_stride = std::max(max_stride, s);
    }
    if (max_stride == 0) {
        max_stride = page_size_;
    }
    slot_stride_ = align_up_page(max_stride, page_size_);
    total_bytes_ = count * slot_stride_;
    const std::size_t alloc_bytes = total_bytes_ + page_size_;
    ledger_ = AllocationLedger::create(alloc_bytes + page_size_);
    storage_ = ledger_->allocate(alloc_bytes);
    const auto raw = reinterpret_cast<std::uintptr_t>(storage_.data());
    const auto aligned = (raw + static_cast<std::uintptr_t>(page_size_ - 1)) &
                         ~static_cast<std::uintptr_t>(page_size_ - 1);
    auto * base = reinterpret_cast<unsigned char *>(aligned);
    slots_.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        slots_[i].base = base + i * slot_stride_;
    }
}

bool BypassPrefetchRing::contains_or_inflight(std::size_t phys_layer, std::size_t expert) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto & s : slots_) {
        if (s.state != Slot::State::free && s.phys_layer == phys_layer && s.expert == expert) {
            return true;
        }
    }
    return false;
}

bool BypassPrefetchRing::try_acquire(std::size_t phys_layer,
                                     std::size_t expert,
                                     std::size_t & out_slot,
                                     std::array<unsigned char *, 3> & out_ptrs) noexcept {
    out_slot = SIZE_MAX;
    out_ptrs = {nullptr, nullptr, nullptr};
    if (!source_ || phys_layer >= source_->layers() || !source_->is_moe_layer(phys_layer) ||
        expert >= source_->layer_experts(phys_layer)) {
        return false;
    }
    std::array<std::size_t, 3> rbytes{0, 0, 0};
    std::size_t need = 0;
    for (std::size_t r = 0; r < 3; ++r) {
        if (source_->has_role(phys_layer, kRoles[r])) {
            rbytes[r] = source_->block(phys_layer, expert, kRoles[r]).bytes;
            need += align_up_page(rbytes[r], page_size_);
        }
    }
    if (need > slot_stride_) {
        return false;
    }

    std::lock_guard<std::mutex> lk(mu_);
    std::size_t victim = SIZE_MAX;
    std::uint64_t oldest_seq = UINT64_MAX;
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        const auto & s = slots_[i];
        if (s.state != Slot::State::free && s.phys_layer == phys_layer && s.expert == expert) {
            return false;
        }
        if (s.busy_readers > 0 || s.state == Slot::State::reading) {
            continue;
        }
        if (s.state == Slot::State::free) {
            victim = i;
            oldest_seq = 0;
        } else if (oldest_seq != 0 && s.seq < oldest_seq) {
            victim = i;
            oldest_seq = s.seq;
        }
    }
    if (victim == SIZE_MAX) {
        return false;
    }
    auto & slot = slots_[victim];
    if (slot.state == Slot::State::ready) {
        ring_rotations_.fetch_add(1, std::memory_order_relaxed);
    }
    slot.state = Slot::State::reading;
    slot.phys_layer = phys_layer;
    slot.expert = expert;
    slot.seq = ++seq_;
    slot.role_bytes = rbytes;
    std::size_t off = 0;
    for (std::size_t r = 0; r < 3; ++r) {
        if (rbytes[r] > 0) {
            slot.role_ptrs[r] = slot.base + off;
            off += align_up_page(rbytes[r], page_size_);
        } else {
            slot.role_ptrs[r] = nullptr;
        }
    }
    out_slot = victim;
    out_ptrs = slot.role_ptrs;
    return true;
}

void BypassPrefetchRing::commit(std::size_t slot) noexcept {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot < slots_.size() && slots_[slot].state == Slot::State::reading) {
            slots_[slot].state = Slot::State::ready;
        }
    }
    cv_.notify_all();
}

void BypassPrefetchRing::abort(std::size_t slot) noexcept {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot < slots_.size() && slots_[slot].state == Slot::State::reading) {
            slots_[slot].state = Slot::State::free;
            slots_[slot].phys_layer = SIZE_MAX;
            slots_[slot].expert = 0;
        }
    }
    cv_.notify_all();
}

bool BypassPrefetchRing::try_consume(std::size_t phys_layer,
                                     std::size_t expert,
                                     bool wait_if_inflight,
                                     const std::array<unsigned char *, 3> & dst_ptrs,
                                     const std::array<std::size_t, 3> & expected_role_bytes,
                                     bool & out_was_late) noexcept {
    out_was_late = false;
    std::size_t found = SIZE_MAX;
    std::array<unsigned char *, 3> src_ptrs{nullptr, nullptr, nullptr};
    {
        std::unique_lock<std::mutex> lk(mu_);
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            const auto & s = slots_[i];
            if (s.state != Slot::State::free && s.phys_layer == phys_layer && s.expert == expert) {
                found = i;
                break;
            }
        }
        if (found == SIZE_MAX) {
            return false;
        }
        auto & slot = slots_[found];
        if (slot.state == Slot::State::reading) {
            if (!wait_if_inflight) {
                return false;
            }
            cv_.wait(lk, [&] {
                return !(slot.state == Slot::State::reading &&
                         slot.phys_layer == phys_layer &&
                         slot.expert == expert);
            });
            if (slot.state != Slot::State::ready ||
                slot.phys_layer != phys_layer ||
                slot.expert != expert) {
                return false;
            }
            out_was_late = true;
        }
        if (slot.role_bytes != expected_role_bytes) {
            return false;
        }
        ++slot.busy_readers;
        src_ptrs = slot.role_ptrs;
    }

    for (std::size_t r = 0; r < 3; ++r) {
        if (expected_role_bytes[r] > 0 && dst_ptrs[r] != nullptr && src_ptrs[r] != nullptr) {
            std::memcpy(dst_ptrs[r], src_ptrs[r], expected_role_bytes[r]);
        }
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto & slot = slots_[found];
        if (slot.busy_readers > 0) {
            --slot.busy_readers;
        }
        if (slot.busy_readers == 0 &&
            slot.state == Slot::State::ready &&
            slot.phys_layer == phys_layer &&
            slot.expert == expert) {
            slot.state = Slot::State::free;
            slot.phys_layer = SIZE_MAX;
            slot.expert = 0;
        }
    }
    if (out_was_late) {
        late_adopted_.fetch_add(1, std::memory_order_relaxed);
    } else {
        timely_hits_.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

bool BypassPrefetchRingTarget::is_resident_or_inflight(std::size_t phys_layer, std::size_t expert) const {
    return hs_pool_.contains_or_inflight(phys_layer, expert) ||
           ring_.contains_or_inflight(phys_layer, expert);
}

PrefetchTargetLease BypassPrefetchRingTarget::try_acquire_cold_slot(std::size_t phys_layer, std::size_t expert) {
    PrefetchTargetLease out;
    if (hs_pool_.contains_or_inflight(phys_layer, expert)) {
        return out;
    }
    std::size_t slot = SIZE_MAX;
    std::array<unsigned char *, 3> ptrs{nullptr, nullptr, nullptr};
    if (!ring_.try_acquire(phys_layer, expert, slot, ptrs)) {
        return out;
    }
    out.ring_slot = slot;
    out.dest_ptrs = ptrs;
    out.phys_layer = phys_layer;
    out.expert = expert;
    return out;
}

void BypassPrefetchRingTarget::commit(PrefetchTargetLease & lease) noexcept {
    if (lease.ring_slot != SIZE_MAX) {
        ring_.commit(lease.ring_slot);
        lease.ring_slot = SIZE_MAX;
    }
}

void BypassPrefetchRingTarget::abort(PrefetchTargetLease & lease) noexcept {
    if (lease.ring_slot != SIZE_MAX) {
        ring_.abort(lease.ring_slot);
        lease.ring_slot = SIZE_MAX;
    }
}

std::size_t BypassPrefetchRingTarget::cold_budget_slots(std::size_t /*phys_layer*/) const noexcept {
    return ring_.capacity_slots();
}

std::uint64_t BypassPrefetchRingTarget::timely_hits() const noexcept {
    return ring_.timely_hits();
}

std::uint64_t BypassPrefetchRingTarget::late_adopted() const noexcept {
    return ring_.late_adopted();
}

bool UnifiedCsTarget::is_resident_or_inflight(std::size_t phys_layer, std::size_t expert) const {
    return (is_in_unified_cs_ && is_in_unified_cs_(phys_layer, expert)) ||
           ring_.contains_or_inflight(phys_layer, expert);
}

PrefetchTargetLease UnifiedCsTarget::try_acquire_cold_slot(std::size_t phys_layer, std::size_t expert) {
    PrefetchTargetLease out;
    if (is_in_unified_cs_ && is_in_unified_cs_(phys_layer, expert)) {
        return out;
    }
    std::size_t slot = SIZE_MAX;
    std::array<unsigned char *, 3> ptrs{nullptr, nullptr, nullptr};
    if (!ring_.try_acquire(phys_layer, expert, slot, ptrs)) {
        return out;
    }
    out.ring_slot = slot;
    out.dest_ptrs = ptrs;
    out.phys_layer = phys_layer;
    out.expert = expert;
    return out;
}

void UnifiedCsTarget::commit(PrefetchTargetLease & lease) noexcept {
    if (lease.ring_slot != SIZE_MAX) {
        ring_.commit(lease.ring_slot);
        lease.ring_slot = SIZE_MAX;
    }
}

void UnifiedCsTarget::abort(PrefetchTargetLease & lease) noexcept {
    if (lease.ring_slot != SIZE_MAX) {
        ring_.abort(lease.ring_slot);
        lease.ring_slot = SIZE_MAX;
    }
}

std::size_t UnifiedCsTarget::cold_budget_slots(std::size_t) const noexcept {
    return ring_.capacity_slots();
}

std::uint64_t UnifiedCsTarget::timely_hits() const noexcept {
    return ring_.timely_hits();
}

std::uint64_t UnifiedCsTarget::late_adopted() const noexcept {
    return ring_.late_adopted();
}

bool HostHsSlotPoolTarget::is_resident_or_inflight(std::size_t phys_layer, std::size_t expert) const {
    return pool_.contains_or_inflight(phys_layer, expert);
}

PrefetchTargetLease HostHsSlotPoolTarget::try_acquire_cold_slot(std::size_t phys_layer, std::size_t expert) {
    PrefetchTargetLease out;
    auto lease = pool_.acquire_prefetch_slot(phys_layer, expert);
    if (!lease.valid()) {
        return out;
    }
    out.dest_ptrs = lease.dest_ptrs();
    out.phys_layer = phys_layer;
    out.expert = expert;
    out.hs_lease = std::move(lease);
    return out;
}

void HostHsSlotPoolTarget::commit(PrefetchTargetLease & lease) noexcept {
    if (lease.hs_lease.valid()) {
        lease.hs_lease.commit(0);
    }
}

void HostHsSlotPoolTarget::abort(PrefetchTargetLease & lease) noexcept {
    if (lease.hs_lease.valid()) {
        lease.hs_lease.rollback();
    }
}

std::size_t HostHsSlotPoolTarget::cold_budget_slots(std::size_t phys_layer) const noexcept {
    return pool_.cold_budget_slots(phys_layer);
}

std::uint64_t HostHsSlotPoolTarget::timely_hits() const noexcept {
    return pool_.prefetch_timely_hits();
}

std::uint64_t HostHsSlotPoolTarget::late_adopted() const noexcept {
    return pool_.prefetch_late_adopted();
}

std::unique_ptr<StorageIoBackend> create_storage_io_backend(const ExpertSource & source,
                                                            IoEngine requested_engine,
                                                            std::size_t n_workers) {
    const std::size_t workers = std::max<std::size_t>(1, n_workers);
#ifdef __linux__
    if (requested_engine != IoEngine::pread) {
        try {
            return std::make_unique<LinuxIoUringBackend>(source, workers);
        } catch (const Error & err) {
            if (requested_engine == IoEngine::io_uring && err.failure != Failure::unsupported) {
                throw;
            }
            // Fall back cleanly to POSIX pread pool when io_uring is unsupported (seccomp/SELinux/old kernel).
        } catch (...) {
            if (requested_engine == IoEngine::io_uring) {
                throw;
            }
        }
    }
#else
    (void) requested_engine;
#endif
    return std::make_unique<PosixPreadPoolBackend>(
        workers, source.has_direct_io(), static_cast<std::size_t>(source.page_size()));
}

SsPrefetchWorker::SsPrefetchWorker(std::shared_ptr<const ExpertSource> source,
                                   PrefetchTarget & target,
                                   std::unique_ptr<StorageIoBackend> io_backend,
                                   const std::atomic<std::uint32_t> * p0_active_io,
                                   const std::atomic<std::int64_t> * current_virt_layer,
                                   const std::atomic<std::uint64_t> * current_token_gen,
                                   std::size_t n_threads,
                                   std::size_t max_inflight_bytes,
                                   bool use_direct_io)
    : source_(std::move(source)),
      target_(target),
      io_backend_(std::move(io_backend)),
      p0_active_io_(p0_active_io),
      current_virt_layer_(current_virt_layer),
      current_token_gen_(current_token_gen),
      n_threads_(std::clamp<std::size_t>(n_threads ? n_threads : 1, 1, 4)),
      max_inflight_bytes_(std::max<std::size_t>(max_inflight_bytes, 1024ULL * 1024ULL)),
      use_direct_io_(use_direct_io) {
    threads_.reserve(n_threads_);
    for (std::size_t i = 0; i < n_threads_; ++i) {
        threads_.emplace_back([this, i] { worker_loop(i); });
    }
}

SsPrefetchWorker::~SsPrefetchWorker() {
    stop();
}

void SsPrefetchWorker::enqueue(const SsPrefetchRequest & req) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_) {
            return;
        }
        if (queue_.size() >= kMaxQueueDepth) {
            queue_.pop_front();
            dropped_stale_.fetch_add(1, std::memory_order_relaxed);
        }
        queue_.push_back(req);
        enqueued_.fetch_add(1, std::memory_order_relaxed);
    }
    cv_.notify_one();
}

void SsPrefetchWorker::notify_p0_idle() noexcept {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (queue_.empty()) {
            return;
        }
    }
    cv_.notify_all();
}

void SsPrefetchWorker::flush_queue() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (!queue_.empty()) {
        dropped_stale_.fetch_add(queue_.size(), std::memory_order_relaxed);
        queue_.clear();
    }
}

std::size_t SsPrefetchWorker::cancel_streams(const std::int32_t * seq_ids, std::size_t count) noexcept {
    if (!seq_ids || count == 0) {
        return 0;
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (queue_.empty()) {
        return 0;
    }
    std::size_t dropped = 0;
    std::deque<SsPrefetchRequest> kept;
    for (auto & req : queue_) {
        if (req.n_owners == 0 || req.owners_overflow) {
            kept.push_back(req);
            continue;
        }
        std::uint8_t write_idx = 0;
        for (std::uint8_t i = 0; i < req.n_owners; ++i) {
            const std::int32_t owner = req.owner_seqs[i];
            bool cancelled = false;
            for (std::size_t c = 0; c < count; ++c) {
                if (seq_ids[c] == owner) {
                    cancelled = true;
                    break;
                }
            }
            if (!cancelled) {
                req.owner_seqs[write_idx++] = owner;
            }
        }
        req.n_owners = write_idx;
        if (req.n_owners == 0) {
            ++dropped;
        } else {
            kept.push_back(req);
        }
    }
    queue_.swap(kept);
    if (dropped > 0) {
        dropped_stale_.fetch_add(dropped, std::memory_order_relaxed);
    }
    return dropped;
}

std::size_t SsPrefetchWorker::queued_count() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return queue_.size();
}

void SsPrefetchWorker::stop() noexcept {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_ && threads_.empty()) {
            return;
        }
        stop_ = true;
        if (!queue_.empty()) {
            dropped_stale_.fetch_add(queue_.size(), std::memory_order_relaxed);
            queue_.clear();
        }
    }
    cv_.notify_all();
    for (auto & t : threads_) {
        if (t.joinable()) {
            t.join();
        }
    }
    threads_.clear();
}

SsPrefetchWorkerStats SsPrefetchWorker::stats() const noexcept {
    SsPrefetchWorkerStats s;
    s.enqueued = enqueued_.load(std::memory_order_relaxed);
    s.completed = completed_.load(std::memory_order_relaxed);
    s.failed = failed_.load(std::memory_order_relaxed);
    s.dropped_stale = dropped_stale_.load(std::memory_order_relaxed);
    s.skipped_resident = skipped_resident_.load(std::memory_order_relaxed);
    s.skipped_budget = skipped_budget_.load(std::memory_order_relaxed);
    s.p0_yields = p0_yields_.load(std::memory_order_relaxed);
    s.bytes_read = bytes_read_.load(std::memory_order_relaxed);
    return s;
}

void SsPrefetchWorker::worker_loop(std::size_t worker_idx) noexcept {
    io_backend_->configure_worker_thread(IoPriority::p2_prefetch);
    while (true) {
        SsPrefetchRequest req{};
        {
            std::unique_lock<std::mutex> lk(mu_);
            bool yielded_once = false;
            cv_.wait(lk, [&] {
                if (stop_) {
                    return true;
                }
                if (queue_.empty()) {
                    return false;
                }
                if (p0_active_io_ && p0_active_io_->load(std::memory_order_acquire) > 0) {
                    if (!yielded_once) {
                        yielded_once = true;
                        p0_yields_.fetch_add(1, std::memory_order_relaxed);
                    }
                    return false;
                }
                return true;
            });
            if (stop_) {
                return;
            }
            req = queue_.front();
            queue_.pop_front();
        }

        // Unstarted staleness check before touching PrefetchTarget or issuing any I/O.
        const std::uint64_t cur_gen = current_token_gen_
            ? current_token_gen_->load(std::memory_order_acquire) : req.token_gen;
        const std::int64_t cur_layer = current_virt_layer_
            ? current_virt_layer_->load(std::memory_order_acquire) : -1;
        if (req.token_gen != cur_gen || static_cast<std::int64_t>(req.target_virt_layer) <= cur_layer) {
            dropped_stale_.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        if (target_.is_resident_or_inflight(req.phys_layer, req.expert)) {
            skipped_resident_.fetch_add(1, std::memory_order_relaxed);
            continue;
        }

        const std::size_t req_bytes = req.expert_bytes;
        const std::size_t prev_inflight = inflight_bytes_.fetch_add(req_bytes, std::memory_order_acq_rel);
        if (prev_inflight + req_bytes > max_inflight_bytes_) {
            inflight_bytes_.fetch_sub(req_bytes, std::memory_order_acq_rel);
            skipped_budget_.fetch_add(1, std::memory_order_relaxed);
            continue;
        }

        PrefetchTargetLease lease = target_.try_acquire_cold_slot(req.phys_layer, req.expert);
        if (!lease.valid()) {
            inflight_bytes_.fetch_sub(req_bytes, std::memory_order_acq_rel);
            skipped_resident_.fetch_add(1, std::memory_order_relaxed);
            continue;
        }

        // Already started (holding PrefetchTargetLease): NEVER yield or wait on P0.
        // Finish reading all active roles of this single expert and commit/abort immediately.
        std::size_t read_bytes = 0;
        const bool ok = io_backend_->read_expert_roles(
            worker_idx, *source_, req.phys_layer, req.expert,
            lease.dest_ptrs, use_direct_io_, IoPriority::p2_prefetch, read_bytes);
        if (ok) {
            target_.commit(lease);
            completed_.fetch_add(1, std::memory_order_relaxed);
            bytes_read_.fetch_add(read_bytes, std::memory_order_relaxed);
        } else {
            target_.abort(lease);
            failed_.fetch_add(1, std::memory_order_relaxed);
        }
        inflight_bytes_.fetch_sub(req_bytes, std::memory_order_acq_rel);
    }
}

SsPrefetchController::SsPrefetchController(const SsPrefetchConfig & cfg,
                                           std::shared_ptr<const ExpertSource> source,
                                           std::size_t virtual_layers,
                                           EnvPrefetchPolicy policy,
                                           std::unique_ptr<PrefetchTarget> target,
                                           const std::atomic<std::uint32_t> * p0_active_io,
                                           IsLayerResidentFn is_layer_resident,
                                           IsInVramFn is_in_vram,
                                           ResolvePhysLayerFn resolve_phys_layer,
                                           ExpertStrideBytesFn expert_stride_bytes)
    : cfg_(cfg),
      source_(std::move(source)),
      virtual_layers_(virtual_layers),
      policy_(policy),
      target_(std::move(target)),
      is_layer_resident_(std::move(is_layer_resident)),
      is_in_vram_(std::move(is_in_vram)),
      resolve_phys_layer_(std::move(resolve_phys_layer)),
      expert_stride_bytes_(std::move(expert_stride_bytes)) {
    const double clamped_tau = std::clamp(cfg_.tau, 1e-4, 1.0 - 1e-4);
    logit_tau_ = static_cast<float>(std::log(clamped_tau / (1.0 - clamped_tau)));

    if ((policy_ != EnvPrefetchPolicy::ss_to_host_hs &&
         policy_ != EnvPrefetchPolicy::ss_to_unified_cs) ||
        !target_ || cfg_.weights_path.empty() ||
        cfg_.gate_mode == LinearPredictorGateMode::always_off) {
        return;
    }

    // Fail-closed load of PPRF12L2 / PPRF12L1 weights matching model dimensions.
    predictor_.load_weights(cfg_.weights_path, virtual_layers_, source_->experts(),
                            source_->embedding_length());
    if (!source_->model_path().empty()) {
        predictor_.open_model_embeddings(source_->model_path());
    }

    PrefetchGateConfig gcfg = PrefetchGateConfig::hetero_defaults(predictor_.distance());
    gcfg.mode = cfg_.gate_mode;
    if (cfg_.eval_steps > 0) gcfg.eval_steps = cfg_.eval_steps;
    if (cfg_.min_hit_rate >= 0.0) gcfg.min_hit_rate = cfg_.min_hit_rate;
    if (cfg_.min_io_share >= 0.0) gcfg.min_io_share = cfg_.min_io_share;
    if (cfg_.window_ratio > 0.0) gcfg.window_ratio = cfg_.window_ratio;
    if (cfg_.min_ctx > 0) gcfg.min_ctx = cfg_.min_ctx;
    gate_ = std::make_unique<PrefetchGateController>(gcfg);

    const std::size_t n_threads = cfg_.worker_threads > 0 ? cfg_.worker_threads : 1;
    auto io_backend = create_storage_io_backend(*source_, cfg_.io_engine, n_threads);
    worker_ = std::make_unique<SsPrefetchWorker>(
        source_, *target_, std::move(io_backend),
        p0_active_io, &current_virt_layer_, &current_token_gen_,
        n_threads, cfg_.max_inflight_mib * 1024ULL * 1024ULL, cfg_.use_direct_io);

    const std::size_t E = predictor_.experts();
    const std::size_t r = predictor_.rank();
    z_cur_.assign(E, 0.0f);
    x_in_.assign(2U * E + r, 0.0f);
    pred_logits_.assign(E, 0.0f);
    top_ids_.assign(std::max<std::size_t>(cfg_.max_per_layer * 4U, 16U), -1);
    agg_gen_.assign(E, 0);
    agg_idx_.assign(E, 0);
    agg_cands_.reserve(std::min<std::size_t>(E, 64U));
}

SsPrefetchController::~SsPrefetchController() {
    stop();
}

SsPrefetchController::StreamState & SsPrefetchController::get_or_create_stream(std::int32_t seq_id) {
    auto it = streams_.find(seq_id);
    if (it != streams_.end()) {
        return it->second;
    }
    // Bound tracked stream states to avoid unbounded growth if caller assigns rotating seq_ids.
    if (streams_.size() >= 64U) {
        streams_.erase(streams_.begin());
    }
    StreamState st;
    st.z_embd.assign(predictor_.rank(), 0.0f);
    st.z_prev.assign(predictor_.experts(), 0.0f);
    auto [ins, _] = streams_.emplace(seq_id, std::move(st));
    return ins->second;
}

void SsPrefetchController::notify_p0_idle() noexcept {
    if (worker_) {
        worker_->notify_p0_idle();
    }
}

void SsPrefetchController::flush_pending() noexcept {
    current_token_gen_.fetch_add(1, std::memory_order_acq_rel);
    if (worker_) {
        worker_->flush_queue();
    }
}

void SsPrefetchController::reset_turn() noexcept {
    turn_started_ = false;
    streams_.clear();
    current_virt_layer_.store(-1, std::memory_order_release);
    flush_pending();
}

void SsPrefetchController::reset_stream(std::int32_t seq_id) noexcept {
    const auto erased = streams_.erase(seq_id);
    if (erased > 0) {
        ++stream_resets_;
    }
    // Drop ONLY queued speculative requests solely owned by `seq_id` (preserve sibling
    // decode streams' queued prefetches and let any already-started I/O lease finish safely).
    if (worker_) {
        worker_->cancel_streams(&seq_id, 1);
    }
}

void SsPrefetchController::reset_streams(const std::int32_t * seq_ids, std::size_t count) noexcept {
    if (!seq_ids || count == 0) {
        return;
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (streams_.erase(seq_ids[i]) > 0) {
            ++stream_resets_;
        }
    }
    if (worker_) {
        worker_->cancel_streams(seq_ids, count);
    }
}

void SsPrefetchController::stop() noexcept {
    current_token_gen_.fetch_add(1, std::memory_order_acq_rel);
    if (worker_) {
        worker_->stop();
    }
}

void SsPrefetchController::enqueue_predictions(std::size_t target_virt,
                                               const float * logits,
                                               std::int32_t owner_seq_id) {
    if (!worker_ || !target_ || target_virt >= virtual_layers_) {
        return;
    }
    const std::size_t target_phys = resolve_phys_layer_(target_virt);
    if (target_phys == SIZE_MAX || is_layer_resident_(target_phys)) {
        return;
    }
    if (!source_ || target_phys >= source_->layers() || !source_->is_moe_layer(target_phys)) {
        return;
    }
    const std::size_t layer_E = source_->layer_experts(target_phys);
    const std::size_t E = std::min<std::size_t>(predictor_.experts(), layer_E);
    if (E == 0) {
        return;
    }
    const std::size_t scan_k = std::min<std::size_t>(top_ids_.size(), E);
    const std::size_t n_cand = LinearPredictor::select_top_above(
        logits, E, logit_tau_, scan_k, top_ids_.data());
    if (n_cand == 0) {
        return;
    }
    const std::size_t stride = expert_stride_bytes_(target_phys);
    const std::uint64_t gen = current_token_gen_.load(std::memory_order_acquire);
    std::size_t issued = 0;
    for (std::size_t i = 0; i < n_cand && issued < cfg_.max_per_layer; ++i) {
        const auto eid = static_cast<std::size_t>(top_ids_[i]);
        if (eid >= layer_E) {
            continue;
        }
        if (is_in_vram_(target_phys, eid)) {
            continue;
        }
        if (target_->is_resident_or_inflight(target_phys, eid)) {
            continue;
        }
        SsPrefetchRequest req{};
        req.token_gen = gen;
        req.target_virt_layer = target_virt;
        req.phys_layer = target_phys;
        req.expert = eid;
        req.expert_bytes = stride;
        req.confidence = logits[eid];
        req.add_owner(owner_seq_id);
        worker_->enqueue(req);
        ++issued;
    }
}

void SsPrefetchController::enqueue_aggregated(std::size_t target_virt,
                                              std::size_t n_tokens,
                                              std::vector<AggCandidate> & candidates) {
    if (!worker_ || !target_ || target_virt >= virtual_layers_ || candidates.empty()) {
        return;
    }
    const std::size_t target_phys = resolve_phys_layer_(target_virt);
    if (target_phys == SIZE_MAX || is_layer_resident_(target_phys)) {
        return;
    }
    if (!source_ || target_phys >= source_->layers() || !source_->is_moe_layer(target_phys)) {
        return;
    }
    const std::size_t layer_E = source_->layer_experts(target_phys);
    if (layer_E == 0) {
        return;
    }
    // Prioritize experts shared across multiple concurrent streams first, then higher
    // expected hit sum (sum_prob), then max logit confidence.
    std::sort(candidates.begin(), candidates.end(), [](const AggCandidate & a, const AggCandidate & b) {
        if (a.votes != b.votes) {
            return a.votes > b.votes;
        }
        if (a.sum_prob != b.sum_prob) {
            return a.sum_prob > b.sum_prob;
        }
        return a.max_logit > b.max_logit;
    });
    const std::size_t base_cap = std::max<std::size_t>(1, cfg_.max_per_layer);
    const std::size_t eff_cap = (n_tokens <= 1)
        ? base_cap
        : std::min<std::size_t>(base_cap * 2U, std::max<std::size_t>(base_cap, n_tokens));
    const std::size_t stride = expert_stride_bytes_(target_phys);
    const std::uint64_t gen = current_token_gen_.load(std::memory_order_acquire);
    std::size_t issued = 0;
    for (const auto & c : candidates) {
        if (issued >= eff_cap) {
            break;
        }
        if (c.expert >= layer_E) {
            continue;
        }
        if (is_in_vram_(target_phys, c.expert)) {
            continue;
        }
        if (target_->is_resident_or_inflight(target_phys, c.expert)) {
            continue;
        }
        SsPrefetchRequest req{};
        req.token_gen = gen;
        req.target_virt_layer = target_virt;
        req.phys_layer = target_phys;
        req.expert = c.expert;
        req.expert_bytes = stride;
        req.confidence = c.max_logit;
        req.owner_seqs = c.owner_seqs;
        req.n_owners = c.n_owners;
        req.owners_overflow = c.owners_overflow;
        worker_->enqueue(req);
        ++issued;
    }
}

void SsPrefetchController::on_decode_token_begin(std::uint64_t pos, std::int32_t token_id) {
    const std::int32_t seq0 = 0;
    on_decode_batch_begin(&seq0, &pos, &token_id, 1);
}

void SsPrefetchController::on_decode_batch_begin(const std::int32_t * seq_ids,
                                                 const std::uint64_t * positions,
                                                 const std::int32_t * token_ids,
                                                 std::size_t n_tokens) {
    if (!gate_ || !worker_ || n_tokens == 0) {
        return;
    }
    if (n_tokens > active_streams_max_) {
        active_streams_max_ = n_tokens;
    }
    if (!turn_started_) {
        const std::uint64_t p0 = positions ? positions[0] : 0;
        gate_->begin_turn_decode(static_cast<std::size_t>(p0));
        turn_started_ = true;
    }
    current_token_gen_.fetch_add(1, std::memory_order_acq_rel);
    current_virt_layer_.store(-1, std::memory_order_release);

    const std::size_t E = predictor_.experts();
    const std::size_t scan_k = std::min<std::size_t>(top_ids_.size(), E);
    const bool gate_on = gate_->active();

    if (n_tokens == 1) {
        const std::int32_t sid = seq_ids ? seq_ids[0] : 0;
        const std::uint64_t pos = positions ? positions[0] : 0;
        const std::int32_t tok = token_ids ? token_ids[0] : -1;
        StreamState & st = get_or_create_stream(sid);
        if (st.has_pos && pos <= st.last_pos) {
            std::fill(st.z_embd.begin(), st.z_embd.end(), 0.0f);
            ++stream_resets_;
        }
        st.last_pos = pos;
        st.has_pos = true;
        std::fill(st.z_prev.begin(), st.z_prev.end(), 0.0f);
        if (!gate_on) {
            return;
        }
        if (tok >= 0) {
            predictor_.project_token(tok, st.z_embd.data());
        } else {
            std::fill(st.z_embd.begin(), st.z_embd.end(), 0.0f);
        }
        predictor_.predict_l0(st.z_embd.data(), pred_logits_.data());
        enqueue_predictions(0, pred_logits_.data(), sid);
        return;
    }

    // Multi-stream decode batch: update each stream's isolated z_embd / z_prev and aggregate L0 predictions.
    if (++agg_cur_gen_ == 0) {
        std::fill(agg_gen_.begin(), agg_gen_.end(), 0);
        agg_cur_gen_ = 1;
    }
    agg_cands_.clear();

    for (std::size_t t = 0; t < n_tokens; ++t) {
        const std::int32_t sid = seq_ids ? seq_ids[t] : static_cast<std::int32_t>(t);
        const std::uint64_t pos = positions ? positions[t] : 0;
        const std::int32_t tok = token_ids ? token_ids[t] : -1;
        StreamState & st = get_or_create_stream(sid);
        if (st.has_pos && pos <= st.last_pos) {
            std::fill(st.z_embd.begin(), st.z_embd.end(), 0.0f);
            ++stream_resets_;
        }
        st.last_pos = pos;
        st.has_pos = true;
        std::fill(st.z_prev.begin(), st.z_prev.end(), 0.0f);
        if (!gate_on) {
            continue;
        }
        if (tok >= 0) {
            predictor_.project_token(tok, st.z_embd.data());
        } else {
            std::fill(st.z_embd.begin(), st.z_embd.end(), 0.0f);
        }
        predictor_.predict_l0(st.z_embd.data(), pred_logits_.data());
        const std::size_t n_cand = LinearPredictor::select_top_above(
            pred_logits_.data(), E, logit_tau_, scan_k, top_ids_.data());
        for (std::size_t i = 0; i < n_cand; ++i) {
            const auto eid = static_cast<std::size_t>(top_ids_[i]);
            const float lg = pred_logits_[eid];
            const float prob = 1.0f / (1.0f + std::exp(-lg));
            if (agg_gen_[eid] != agg_cur_gen_) {
                agg_gen_[eid] = agg_cur_gen_;
                agg_idx_[eid] = agg_cands_.size();
                AggCandidate cand{};
                cand.expert = eid;
                cand.votes = 1U;
                cand.sum_prob = prob;
                cand.max_logit = lg;
                cand.add_owner(sid);
                agg_cands_.push_back(cand);
            } else {
                auto & c = agg_cands_[agg_idx_[eid]];
                ++c.votes;
                c.sum_prob += prob;
                if (lg > c.max_logit) c.max_logit = lg;
                c.add_owner(sid);
                ++multi_stream_deduped_;
            }
        }
    }
    if (gate_on && !agg_cands_.empty()) {
        enqueue_aggregated(0, n_tokens, agg_cands_);
    }
}

void SsPrefetchController::on_router_signal(const RouterSignalEvent & ev) {
    if (!gate_ || !worker_) {
        return;
    }
    current_virt_layer_.store(static_cast<std::int64_t>(ev.virt_layer), std::memory_order_release);
    const std::size_t n_tokens = std::max<std::size_t>(1, ev.n_tokens);
    if (!gate_->active() || !ev.signal || ev.n_experts != predictor_.experts()) {
        return;
    }
    const std::size_t E = predictor_.experts();
    const std::size_t r = predictor_.rank();
    const std::size_t d = predictor_.distance();
    const std::size_t target_virt = ev.virt_layer + d;
    const bool has_target = (target_virt < virtual_layers_);

    if (n_tokens == 1) {
        const std::int32_t sid = ev.seq_ids ? ev.seq_ids[0] : 0;
        StreamState & st = get_or_create_stream(sid);
        LinearPredictor::standardize_logits(ev.signal, z_cur_.data(), E);
        if (has_target) {
            std::memcpy(x_in_.data(), z_cur_.data(), E * sizeof(float));
            if (ev.virt_layer > 0) {
                std::memcpy(x_in_.data() + E, st.z_prev.data(), E * sizeof(float));
            } else {
                std::memset(x_in_.data() + E, 0, E * sizeof(float));
            }
            std::memcpy(x_in_.data() + 2U * E, st.z_embd.data(), r * sizeof(float));
            predictor_.predict_layer(target_virt, x_in_.data(), pred_logits_.data());
            enqueue_predictions(target_virt, pred_logits_.data(), sid);
        }
        st.z_prev.swap(z_cur_);
        return;
    }

    // Multi-stream decode batch: score each stream strictly with its own isolated StreamState,
    // then deduplicate and aggregate priorities across streams before enqueuing!
    const std::size_t scan_k = std::min<std::size_t>(top_ids_.size(), E);
    if (has_target) {
        if (++agg_cur_gen_ == 0) {
            std::fill(agg_gen_.begin(), agg_gen_.end(), 0);
            agg_cur_gen_ = 1;
        }
        agg_cands_.clear();
    }

    for (std::size_t t = 0; t < n_tokens; ++t) {
        const std::int32_t sid = ev.seq_ids ? ev.seq_ids[t] : static_cast<std::int32_t>(t);
        StreamState & st = get_or_create_stream(sid);
        LinearPredictor::standardize_logits(ev.signal + t * E, z_cur_.data(), E);
        if (has_target) {
            std::memcpy(x_in_.data(), z_cur_.data(), E * sizeof(float));
            if (ev.virt_layer > 0) {
                std::memcpy(x_in_.data() + E, st.z_prev.data(), E * sizeof(float));
            } else {
                std::memset(x_in_.data() + E, 0, E * sizeof(float));
            }
            std::memcpy(x_in_.data() + 2U * E, st.z_embd.data(), r * sizeof(float));
            predictor_.predict_layer(target_virt, x_in_.data(), pred_logits_.data());
            const std::size_t n_cand = LinearPredictor::select_top_above(
                pred_logits_.data(), E, logit_tau_, scan_k, top_ids_.data());
            for (std::size_t i = 0; i < n_cand; ++i) {
                const auto eid = static_cast<std::size_t>(top_ids_[i]);
                const float lg = pred_logits_[eid];
                const float prob = 1.0f / (1.0f + std::exp(-lg));
                if (agg_gen_[eid] != agg_cur_gen_) {
                    agg_gen_[eid] = agg_cur_gen_;
                    agg_idx_[eid] = agg_cands_.size();
                    AggCandidate cand{};
                    cand.expert = eid;
                    cand.votes = 1U;
                    cand.sum_prob = prob;
                    cand.max_logit = lg;
                    cand.add_owner(sid);
                    agg_cands_.push_back(cand);
                } else {
                    auto & c = agg_cands_[agg_idx_[eid]];
                    ++c.votes;
                    c.sum_prob += prob;
                    if (lg > c.max_logit) c.max_logit = lg;
                    c.add_owner(sid);
                    ++multi_stream_deduped_;
                }
            }
        }
        st.z_prev.swap(z_cur_);
    }

    if (has_target && !agg_cands_.empty()) {
        enqueue_aggregated(target_virt, n_tokens, agg_cands_);
    }
}

void SsPrefetchController::on_decode_token_end(std::uint64_t /*pos*/) {
    if (worker_) {
        worker_->flush_queue();
    }
}

void SsPrefetchController::observe_token_metrics(std::size_t kv_len,
                                                 double residency_ratio,
                                                 double step_miss_rate,
                                                 double layer_exec_ms,
                                                 double p0_nvme_ms_per_expert,
                                                 double io_share) {
    if (!gate_) {
        return;
    }
    const auto ws = worker_ ? worker_->stats() : SsPrefetchWorkerStats{};
    const std::uint64_t timely = target_ ? target_->timely_hits() : 0;
    const std::uint64_t late = target_ ? target_->late_adopted() : 0;
    const bool now_active = gate_->observe_hetero_decode_token(
        kv_len, residency_ratio, step_miss_rate, layer_exec_ms,
        p0_nvme_ms_per_expert, io_share, ws.completed, timely + late);
    if (!now_active && worker_) {
        worker_->flush_queue();
    }
}

SsPrefetchStats SsPrefetchController::stats() const {
    SsPrefetchStats s;
    s.policy = policy_;
    s.tau = cfg_.tau;
    s.max_per_layer = cfg_.max_per_layer;
    s.enabled = (worker_ != nullptr);
    if (predictor_.loaded()) {
        s.distance = predictor_.distance();
    }
    if (worker_) {
        s.io_backend = worker_->io_capabilities().backend_name;
        const auto ws = worker_->stats();
        s.submitted = ws.enqueued;
        s.completed = ws.completed;
        s.failed = ws.failed;
        s.skipped_budget = ws.skipped_budget;
        s.dropped_stale = ws.dropped_stale;
        s.p0_yields = ws.p0_yields;
        s.bytes_read = ws.bytes_read;
    }
    if (target_) {
        s.target_name = target_->name();
        s.timely_hits = target_->timely_hits();
        s.late_adopted = target_->late_adopted();
    }
    const std::uint64_t eff_hits = s.timely_hits + s.late_adopted;
    if (s.completed > 0) {
        s.effective_precision = static_cast<double>(eff_hits) / static_cast<double>(s.completed);
        const std::uint64_t wasted_count = s.completed > eff_hits ? (s.completed - eff_hits) : 0;
        const double avg_bytes = static_cast<double>(s.bytes_read) / static_cast<double>(s.completed);
        s.wasted_bytes = static_cast<std::uint64_t>(std::llround(avg_bytes * static_cast<double>(wasted_count)));
    }
    if (gate_) {
        s.p0_io_ms_ema = gate_->ema_p0_io_ms();
        s.baseline_p0_io_ms = gate_->baseline_p0_io_ms();
        s.gate_active_steps = gate_->active_decode_steps();
        s.gate_total_steps = gate_->total_decode_steps();
        s.gate_final_active = gate_->active();
        s.circuit_tripped = gate_->circuit_tripped();
        s.circuit_reason = gate_->circuit_reason();
    }
    s.multi_stream_deduped = multi_stream_deduped_;
    s.active_streams_max = active_streams_max_;
    s.stream_resets = stream_resets_;
    return s;
}

std::string SsPrefetchController::summary_json() const {
    const auto s = stats();
    std::ostringstream out;
    out << std::fixed << std::setprecision(4);
    out << "{\"enabled\":" << (s.enabled ? "true" : "false")
        << ",\"ss_pf_policy\":\"" << env_prefetch_policy_name(s.policy) << "\""
        << ",\"ss_pf_target\":\"" << s.target_name << "\""
        << ",\"ss_pf_io_backend\":\"" << s.io_backend << "\""
        << ",\"distance\":" << s.distance
        << ",\"tau\":" << s.tau
        << ",\"max_per_layer\":" << s.max_per_layer
        << ",\"ss_pf_submitted\":" << s.submitted
        << ",\"ss_pf_completed\":" << s.completed
        << ",\"ss_pf_failed\":" << s.failed
        << ",\"ss_pf_skipped_budget\":" << s.skipped_budget
        << ",\"ss_pf_timely_hits\":" << s.timely_hits
        << ",\"ss_pf_late_adopted\":" << s.late_adopted
        << ",\"ss_pf_dropped_stale\":" << s.dropped_stale
        << ",\"ss_pf_bytes_read\":" << s.bytes_read
        << ",\"ss_pf_wasted_bytes\":" << s.wasted_bytes
        << ",\"ss_pf_effective_precision\":" << s.effective_precision
        << ",\"ss_pf_p0_yields\":" << s.p0_yields
        << ",\"ss_pf_p0_io_ms_ema\":" << s.p0_io_ms_ema
        << ",\"ss_pf_baseline_p0_io_ms\":" << s.baseline_p0_io_ms
        << ",\"ss_pf_gate_active_steps\":" << s.gate_active_steps
        << ",\"ss_pf_gate_total_steps\":" << s.gate_total_steps
        << ",\"ss_pf_gate_final_active\":" << (s.gate_final_active ? "true" : "false")
        << ",\"ss_pf_circuit_tripped\":" << (s.circuit_tripped ? "true" : "false")
        << ",\"ss_pf_circuit_reason\":\"" << s.circuit_reason << "\""
        << ",\"ss_pf_multi_stream_deduped\":" << s.multi_stream_deduped
        << ",\"ss_pf_active_streams_max\":" << s.active_streams_max
        << ",\"ss_pf_stream_resets\":" << s.stream_resets << "}";
    return out.str();
}

} // namespace ppr
