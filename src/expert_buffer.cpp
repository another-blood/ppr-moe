#include "ppr/expert_buffer.hpp"
#include "ppr/startup_capacity.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <memory>
#ifdef __linux__
#include <cstdio>
#include <cstring>
#include <sys/mman.h>
#endif
#include <thread>
#include <utility>
#include <vector>

namespace ppr {
namespace {

std::array<std::size_t, 3> bank_role_sizes(const ExpertSource & source, std::size_t slots) {
    std::array<std::size_t, 3> sizes{};
    if (slots == 0 || slots > source.experts()) {
        throw Error(Failure::invalid_group, "invalid Bank slot count");
    }
    for (const auto role : roles) {
        std::size_t maximum = 0;
        for (std::size_t layer = 0; layer < source.layers(); ++layer) {
            if (source.has_role(layer, role)) {
                maximum = std::max(maximum, source.block(layer, 0, role).bytes);
            }
        }
        sizes[static_cast<std::size_t>(role)] = maximum > 0 ? aligned_allocation_size(capacity_mul(maximum, slots)) : 0;
    }
    return sizes;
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

// Error::bytes_read keeps the original per-block contract for short reads.
// Aggregate BufferStats must still count every byte actually transferred,
// including the fully read blocks that precede the failing block.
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

} // namespace

AllocationLedger::AllocationLedger(std::size_t budget) : stats_{budget, 0, 0} {}

std::shared_ptr<AllocationLedger> AllocationLedger::create(std::size_t budget) {
    return std::shared_ptr<AllocationLedger>(new AllocationLedger(budget));
}

AllocationLedger::Allocation::Allocation(std::shared_ptr<AllocationLedger> ledger, void * data,
                                         std::size_t size)
    : ledger_(std::move(ledger)), data_(data), size_(size) {}

AllocationLedger::Allocation::Allocation(Allocation && other) noexcept
    : ledger_(std::move(other.ledger_)), data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)) {}

AllocationLedger::Allocation & AllocationLedger::Allocation::operator=(Allocation && other) noexcept {
    if (this != &other) {
        reset();
        ledger_ = std::move(other.ledger_);
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
    }
    return *this;
}

AllocationLedger::Allocation::~Allocation() { reset(); }

void AllocationLedger::Allocation::reset() noexcept {
    if (data_) {
        std::lock_guard lock(ledger_->mutex_);
        std::free(data_);
        ledger_->stats_.allocated -= size_;
        data_ = nullptr;
        size_ = 0;
    }
}

AllocationLedger::Allocation AllocationLedger::allocate(std::size_t bytes) {
    return allocate_aligned(bytes, allocation_alignment);
}

AllocationLedger::Allocation AllocationLedger::allocate_aligned(std::size_t bytes, std::size_t alignment) {
    const std::size_t eff_align = std::max(allocation_alignment, alignment);
    if ((eff_align & (eff_align - 1)) != 0 || eff_align < sizeof(void *)) {
        throw Error(Failure::invalid_group, "invalid allocation alignment");
    }
    if (!bytes) {
        return {};
    }
    const auto size = aligned_allocation_size(bytes);
    std::lock_guard lock(mutex_);
    if (size > stats_.budget - stats_.allocated) {
        throw Error(Failure::insufficient_budget,
                    "allocation of " + std::to_string(size) + " bytes exceeds remaining budget " +
                    std::to_string(stats_.budget - stats_.allocated));
    }
    void * data = nullptr;
    const int code = ::posix_memalign(&data, eff_align, size);
    if (code != 0) {
        throw Error(Failure::allocation, "aligned host allocation failed", 0, code);
    }
#ifdef MADV_HUGEPAGE
    // Hint transparent huge pages for multi-MiB pools (CS/HS/Bank) on a clean 2 MiB-aligned
    // interior range. When Linux THP defrag is [madvise]/[always], cap the MADV_HUGEPAGE prefix
    // by live MemFree minus 2 GiB headroom so allocations that reclaim page cache do NOT trigger
    // multi-second synchronous kernel direct compaction (try_to_compact_pages) during Prefill.
    constexpr std::size_t kHugePageBytes = 2u << 20;
    if (size >= kHugePageBytes) {
        std::size_t thp_limit = size;
#ifdef __linux__
        bool sync_defrag = false;
        if (std::FILE * df = std::fopen("/sys/kernel/mm/transparent_hugepage/defrag", "r")) {
            char buf[128]{};
            if (std::fgets(buf, sizeof(buf), df)) {
                if (std::strstr(buf, "[madvise]") != nullptr || std::strstr(buf, "[always]") != nullptr) {
                    sync_defrag = true;
                }
            }
            std::fclose(df);
        }
        if (sync_defrag) {
            std::uint64_t mem_free_bytes = 0;
            if (std::FILE * mf = std::fopen("/proc/meminfo", "r")) {
                char line[256]{};
                while (std::fgets(line, sizeof(line), mf)) {
                    if (std::strncmp(line, "MemFree:", 8) == 0) {
                        unsigned long long kb = 0;
                        if (std::sscanf(line + 8, "%llu", &kb) == 1) {
                            mem_free_bytes = static_cast<std::uint64_t>(kb) * 1024ULL;
                        }
                        break;
                    }
                }
                std::fclose(mf);
            }
            if (const auto eff_mem = inspect_host_memory().effective()) {
                if (mem_free_bytes == 0 || *eff_mem < mem_free_bytes) {
                    mem_free_bytes = *eff_mem;
                }
            }
            constexpr std::uint64_t kFreeHeadroom = 2ULL << 30;
            if (mem_free_bytes > kFreeHeadroom) {
                const std::uint64_t safe_free = mem_free_bytes - kFreeHeadroom;
                if (safe_free < static_cast<std::uint64_t>(thp_limit)) {
                    thp_limit = static_cast<std::size_t>(safe_free);
                }
            } else if (mem_free_bytes > 0) {
                thp_limit = 0;
            }
        }
#endif
        const auto base_addr = reinterpret_cast<std::uintptr_t>(data);
        const auto end_addr = base_addr + thp_limit;
        const auto aligned_start = (base_addr + kHugePageBytes - 1) & ~(static_cast<std::uintptr_t>(kHugePageBytes - 1));
        const auto aligned_end = end_addr & ~(static_cast<std::uintptr_t>(kHugePageBytes - 1));
        if (aligned_end > aligned_start) {
            (void) ::madvise(reinterpret_cast<void *>(aligned_start), aligned_end - aligned_start, MADV_HUGEPAGE);
        }
    }
#endif
    stats_.allocated += size;
    stats_.peak = std::max(stats_.peak, stats_.allocated);
    return Allocation(shared_from_this(), data, size);
}

AllocationStats AllocationLedger::stats() const {
    std::lock_guard lock(mutex_);
    return stats_;
}

struct ExpertBuffer::Storage {
    using IoTask = BatchReadTask;

    std::shared_ptr<const ExpertSource> source;
    AllocationLedger::Allocation allocation;
    std::unique_ptr<BatchIoBackend> batch_backend;
    std::array<std::size_t, 3> role_offsets{};
    mutable std::mutex mutex;
    BufferStats stats;
    GroupStatus status;

    // Persistent P0 concurrent I/O pool (spawned lazily on first async use).
    IoDirectMode direct_mode = IoDirectMode::off;
    std::size_t pool_threads = 0;
    std::condition_variable pool_cv;
    std::condition_variable done_cv;
    std::vector<std::thread> workers;
    bool pool_closing = false;

    // Active async group state (protected by mutex).
    std::size_t job_layer = 0;
    std::size_t job_used_bytes = 0;
    std::size_t task_cursor = 0;
    std::size_t active_workers = 0;
    std::size_t ready_slots = 0;
    bool job_building = false;
    bool job_active = false;
    bool job_verify_block_identity = true;
    bool job_group_identity_check = false;
    bool job_allow_direct_io = true;
    std::atomic<bool> job_abort{false};
    std::vector<IoTask> tasks;
    std::vector<std::uint8_t> slot_roles_remaining;
    std::vector<std::uint8_t> slot_ready;
    CachedBlock deferred_copy;
    BufferStats job_delta;
    std::uint64_t job_parallel_disk_blocks = 0;
    std::exception_ptr job_error;
    bool job_has_ppr_error = false;
    Failure job_failure = Failure::allocation;
    std::size_t job_failed_expert = 0;
    Role job_failed_role = Role::gate;
    std::size_t job_failed_bytes_read = 0;
    int job_system_error = 0;
    std::uint64_t job_file_offset = 0;

    ~Storage() {
        {
            std::lock_guard lock(mutex);
            pool_closing = true;
            job_abort.store(true, std::memory_order_release);
        }
        pool_cv.notify_all();
        for (auto & worker : workers) {
            if (worker.joinable()) {
                worker.join();
            }
        }
    }

    unsigned char * data(Role role) const {
        return static_cast<unsigned char *>(allocation.data()) +
               role_offsets[static_cast<std::size_t>(role)];
    }

    void start_pool(std::size_t count) {
        if (batch_backend) {
            workers.reserve(1);
            workers.emplace_back(&Storage::batch_worker_loop, this);
            return;
        }
        if (count == 0) {
            return;
        }
        pool_threads = count;
        workers.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            workers.emplace_back(&Storage::worker_loop, this);
        }
    }

    void batch_worker_loop() {
        std::unique_lock lock(mutex);
        while (true) {
            pool_cv.wait(lock, [&] {
                return pool_closing ||
                       (!job_building && job_active && !job_abort.load(std::memory_order_acquire) &&
                        task_cursor < tasks.size());
            });
            if (pool_closing) {
                break;
            }
            if (job_building || !job_active || job_abort.load(std::memory_order_acquire) ||
                task_cursor >= tasks.size()) {
                continue;
            }
            const auto layer = job_layer;
            const auto copy_fn = deferred_copy;
            const bool verify_block_identity = job_verify_block_identity;
            const bool allow_direct = job_allow_direct_io;
            ++active_workers;
            lock.unlock();

            try {
                batch_backend->execute_batch(
                    layer, tasks, verify_block_identity, /*single_issuer_thread=*/true, allow_direct, copy_fn,
                    [&] { return job_abort.load(std::memory_order_acquire); },
                    [&](const IoTask & task, bool cached, std::size_t bytes) {
                        std::lock_guard guard(mutex);
                        if (cached) {
                            ++job_delta.cached_blocks;
                        } else {
                            job_delta.bytes_read += bytes;
                            job_delta.blocks_read += task.slot_count;
                            job_parallel_disk_blocks += task.slot_count;
                        }
                        for (std::size_t k = 0; k < task.slot_count; ++k) {
                            const auto slot = task.slot + k;
                            if (slot_roles_remaining[slot] > 0) {
                                --slot_roles_remaining[slot];
                                if (slot_roles_remaining[slot] == 0 && !slot_ready[slot]) {
                                    slot_ready[slot] = 1;
                                    ++ready_slots;
                                    done_cv.notify_all();
                                }
                            }
                        }
                    },
                    [&](const IoTask & task, std::exception_ptr err, bool is_ppr, Failure failure,
                        std::size_t failed_expert, std::size_t failed_bytes,
                        std::size_t total_read_bytes, int sys_err, std::uint64_t file_off) {
                        std::lock_guard guard(mutex);
                        job_abort.store(true, std::memory_order_release);
                        job_delta.bytes_read += total_read_bytes;
                        if (!job_error) {
                            job_error = err;
                            job_has_ppr_error = is_ppr;
                            job_failure = failure;
                            job_failed_expert = failed_expert;
                            job_failed_role = task.role;
                            job_failed_bytes_read = failed_bytes;
                            job_system_error = sys_err;
                            job_file_offset = file_off;
                        }
                        done_cv.notify_all();
                    });
            } catch (const Error & error) {
                std::lock_guard guard(mutex);
                job_abort.store(true, std::memory_order_release);
                if (!job_error) {
                    job_error = std::current_exception();
                    job_has_ppr_error = true;
                    job_failure = error.failure;
                    job_failed_bytes_read = error.bytes_read;
                    job_system_error = error.system_error;
                    job_file_offset = error.offset;
                }
                done_cv.notify_all();
            } catch (...) {
                std::lock_guard guard(mutex);
                job_abort.store(true, std::memory_order_release);
                if (!job_error) {
                    job_error = std::current_exception();
                    job_has_ppr_error = false;
                }
                done_cv.notify_all();
            }

            lock.lock();
            task_cursor = tasks.size();
            --active_workers;
            done_cv.notify_all();
        }
    }

    void worker_loop() {
        std::unique_lock lock(mutex);
        while (true) {
            pool_cv.wait(lock, [&] {
                return pool_closing ||
                       (!job_building && job_active && !job_abort.load(std::memory_order_acquire) &&
                        task_cursor < tasks.size());
            });
            if (pool_closing) {
                break;
            }
            if (job_building || !job_active || job_abort.load(std::memory_order_acquire) || task_cursor >= tasks.size()) {
                continue;
            }
            const auto task = tasks[task_cursor++];
            const auto layer = job_layer;
            const auto copy_fn = deferred_copy;
            const bool verify_block_identity = job_verify_block_identity;
            const bool use_direct =
                job_allow_direct_io && direct_mode != IoDirectMode::off && source->has_direct_io();
            ++active_workers;
            lock.unlock();

            std::uint64_t bytes = 0;
            bool cached = false;
            std::exception_ptr err;
            bool is_ppr_error = false;
            Failure err_failure = Failure::allocation;
            std::size_t err_bytes = 0;
            std::size_t err_total = 0;
            int err_sys = 0;
            std::uint64_t err_off = 0;
            try {
                if (task.slot_count == 1 && copy_fn &&
                    copy_fn(task.expert, task.role, task.dest, task.bytes)) {
                    cached = true;
                } else {
                    bytes = source->read_contiguous(layer, static_cast<std::size_t>(task.expert),
                                                    task.slot_count, task.role, task.dest,
                                                    task.bytes * task.slot_count,
                                                    verify_block_identity, use_direct);
                }
            } catch (const Error & error) {
                err = std::current_exception();
                is_ppr_error = true;
                err_failure = error.failure;
                err_bytes = error.bytes_read;
                err_total = total_read_bytes_for(*source, layer, static_cast<std::size_t>(task.expert),
                                                 task.role, task.slot_count, error);
                err_sys = error.system_error;
                err_off = error.offset;
            } catch (...) {
                err = std::current_exception();
            }

            lock.lock();
            --active_workers;
            if (err) {
                job_abort.store(true, std::memory_order_release);
                job_delta.bytes_read += err_total;
                if (!job_error) {
                    job_error = err;
                    job_has_ppr_error = is_ppr_error;
                    job_failure = err_failure;
                    job_failed_expert = is_ppr_error
                        ? failed_expert_for(*source, layer, static_cast<std::size_t>(task.expert),
                                            task.role, err_off, task.slot_count)
                        : static_cast<std::size_t>(task.expert);
                    job_failed_role = task.role;
                    job_failed_bytes_read = err_bytes;
                    job_system_error = err_sys;
                    job_file_offset = err_off;
                }
                done_cv.notify_all();
            } else {
                if (cached) {
                    ++job_delta.cached_blocks;
                } else {
                    job_delta.bytes_read += bytes;
                    job_delta.blocks_read += task.slot_count;
                    job_parallel_disk_blocks += task.slot_count;
                }
                for (std::size_t k = 0; k < task.slot_count; ++k) {
                    const auto slot = task.slot + k;
                    if (slot_roles_remaining[slot] > 0) {
                        --slot_roles_remaining[slot];
                        if (slot_roles_remaining[slot] == 0 && !slot_ready[slot]) {
                            slot_ready[slot] = 1;
                            ++ready_slots;
                            done_cv.notify_all();
                        }
                    }
                }
                if (active_workers == 0 &&
                    (task_cursor >= tasks.size() || job_abort.load(std::memory_order_acquire))) {
                    done_cv.notify_all();
                }
            }
        }
    }
};

ExpertBuffer::ExpertBuffer(std::shared_ptr<const ExpertSource> source,
                           std::shared_ptr<AllocationLedger> ledger, std::size_t slots,
                           std::size_t p0_io_threads, IoEngineConfig io_config)
    : storage_(std::make_shared<Storage>()) {
    if (!source || !ledger) {
        throw Error(Failure::invalid_group, "invalid source or allocation ledger");
    }
    if (p0_io_threads == 0 || p0_io_threads > 8) {
        throw Error(Failure::invalid_group, "invalid P0 I/O thread count (expected 1..8)");
    }
    io_config.engine = BatchIoBackend::resolve_engine(io_config);
    storage_->direct_mode = io_config.direct_mode;
    storage_->source = std::move(source);
    const auto sizes = bank_role_sizes(*storage_->source, slots);
    std::size_t total = 0;
    for (const auto role : roles) {
        const auto index = static_cast<std::size_t>(role);
        storage_->role_offsets[index] = total;
        total = capacity_add(total, sizes[index]);
    }
    storage_->allocation = ledger->allocate(total);
    storage_->batch_backend = BatchIoBackend::create(storage_->source, ledger, io_config);
    const std::size_t backend_bytes = storage_->batch_backend ? storage_->batch_backend->allocated_bytes() : 0;
    storage_->stats.bank_bytes = capacity_add(storage_->allocation.size(), backend_bytes);
    storage_->stats.slots = slots;
    storage_->tasks.reserve(slots * roles.size());
    storage_->slot_roles_remaining.resize(slots, 0);
    storage_->slot_ready.resize(slots, 0);
    storage_->pool_threads = p0_io_threads;
}

std::size_t ExpertBuffer::allocation_size(const ExpertSource & source, std::size_t slots,
                                          IoEngineConfig io_config) {
    const auto sizes = bank_role_sizes(source, slots);
    const auto bank_only = capacity_add(capacity_add(sizes[0], sizes[1]), sizes[2]);
    const auto backend = BatchIoBackend::allocation_size(source, io_config);
    return backend ? capacity_add(bank_only, backend) : bank_only;
}

std::size_t ExpertBuffer::p0_io_threads() const {
    return storage_->pool_threads;
}

ExpertBuffer::Lease::Lease(std::shared_ptr<Storage> storage, std::size_t slots, std::uint64_t generation)
    : storage_(std::move(storage)), slots_(slots), generation_(generation) {}

ExpertBuffer::Lease::Lease(Lease && other) noexcept
    : storage_(std::move(other.storage_)), slots_(other.slots_), generation_(other.generation_) {}

ExpertBuffer::Lease::~Lease() {
    if (storage_) {
        std::lock_guard lock(storage_->mutex);
        storage_->status.state = GroupState::idle;
        ++storage_->stats.groups_released;
    }
}

const void * ExpertBuffer::Lease::data(Role role) const {
    if (!storage_ || static_cast<std::size_t>(role) >= roles.size()) {
        throw Error(Failure::out_of_range, "invalid lease or role");
    }
    return storage_->data(role);
}

ExpertBuffer::AsyncGroup::AsyncGroup(std::shared_ptr<Storage> storage, std::size_t slots,
                                     std::size_t missing_tasks, std::size_t missing_blocks)
    : storage_(std::move(storage)), slots_(slots), missing_tasks_(missing_tasks),
      missing_blocks_(missing_blocks) {}

ExpertBuffer::AsyncGroup::AsyncGroup(AsyncGroup && other) noexcept
    : storage_(std::move(other.storage_)),
      slots_(other.slots_),
      missing_tasks_(other.missing_tasks_),
      missing_blocks_(other.missing_blocks_),
      finalized_(std::exchange(other.finalized_, true)),
      disk_blocks_sink_(std::exchange(other.disk_blocks_sink_, nullptr)) {}

ExpertBuffer::AsyncGroup::~AsyncGroup() {
    if (!storage_) {
        return;
    }
    std::unique_lock lock(storage_->mutex);
    if (!finalized_) {
        // Exception unwind path: abort pending tasks and strictly wait for all
        // active P0 workers to exit before releasing the Bank.
        storage_->job_abort.store(true, std::memory_order_release);
        storage_->done_cv.wait(lock, [&] { return storage_->active_workers == 0; });
        storage_->job_active = false;
        storage_->deferred_copy = {};
        if (disk_blocks_sink_) {
            *disk_blocks_sink_ = storage_->job_parallel_disk_blocks;
        }
        if (storage_->status.state == GroupState::preparing) {
            storage_->stats.bytes_read += storage_->job_delta.bytes_read;
            storage_->stats.blocks_read += storage_->job_delta.blocks_read;
            storage_->stats.cached_blocks += storage_->job_delta.cached_blocks;
            if (storage_->job_error) {
                ++storage_->stats.groups_failed;
                storage_->status.state = GroupState::failed;
                storage_->status.failure = storage_->job_has_ppr_error ? storage_->job_failure : Failure::allocation;
                storage_->status.failed_expert = storage_->job_failed_expert;
                storage_->status.failed_role = storage_->job_failed_role;
                storage_->status.failed_bytes_read = storage_->job_failed_bytes_read;
                storage_->status.system_error = storage_->job_system_error;
                storage_->status.file_offset = storage_->job_file_offset;
            } else {
                // Clean abort/drain (e.g. sibling compute exception unwind): do not
                // fabricate an I/O or allocation failure for a cleanly drained group.
                storage_->status.state = GroupState::idle;
                ++storage_->stats.groups_released;
            }
        }
        finalized_ = true;
    }
    if (storage_->status.state == GroupState::ready) {
        storage_->status.state = GroupState::idle;
        ++storage_->stats.groups_released;
    }
}

const void * ExpertBuffer::AsyncGroup::data(Role role) const {
    if (!storage_ || static_cast<std::size_t>(role) >= roles.size()) {
        throw Error(Failure::out_of_range, "invalid async group or role");
    }
    return storage_->data(role);
}

bool ExpertBuffer::AsyncGroup::all_ready() const {
    if (!storage_) {
        return true;
    }
    std::lock_guard lock(storage_->mutex);
    return storage_->ready_slots >= slots_ || storage_->job_abort.load(std::memory_order_acquire);
}

std::uint64_t ExpertBuffer::AsyncGroup::disk_blocks_read() const {
    if (!storage_) {
        return 0;
    }
    std::lock_guard lock(storage_->mutex);
    return storage_->job_parallel_disk_blocks;
}

bool ExpertBuffer::AsyncGroup::has_error() const {
    if (!storage_) {
        return false;
    }
    return storage_->job_abort.load(std::memory_order_acquire);
}

bool ExpertBuffer::AsyncGroup::is_slot_ready(std::size_t slot) const {
    if (!storage_) {
        return false;
    }
    std::lock_guard lock(storage_->mutex);
    return slot < slots_ && storage_->slot_ready[slot] != 0;
}

std::size_t ExpertBuffer::AsyncGroup::ready_uncomputed(const bool * computed) const {
    if (!storage_) {
        return 0;
    }
    std::lock_guard lock(storage_->mutex);
    std::size_t count = 0;
    for (std::size_t i = 0; i < slots_; ++i) {
        if (!computed[i] && storage_->slot_ready[i] != 0) {
            ++count;
        }
    }
    return count;
}

void ExpertBuffer::AsyncGroup::wait_for_batch(const bool * computed, std::size_t target_count,
                                              std::uint64_t timeout_us) {
    if (!storage_) {
        return;
    }
    std::unique_lock lock(storage_->mutex);
    const auto pred = [&] {
        if (storage_->job_abort.load(std::memory_order_acquire) || storage_->ready_slots >= slots_) {
            return true;
        }
        std::size_t avail = 0;
        for (std::size_t i = 0; i < slots_; ++i) {
            if (!computed[i] && storage_->slot_ready[i] != 0) {
                ++avail;
            }
        }
        return avail >= target_count;
    };
    if (timeout_us == 0) {
        storage_->done_cv.wait(lock, pred);
    } else {
        storage_->done_cv.wait_for(lock, std::chrono::microseconds(timeout_us), pred);
    }
}

void ExpertBuffer::AsyncGroup::wait_all_and_finalize() {
    if (!storage_ || finalized_) {
        return;
    }
    std::exception_ptr err;
    bool group_identity_check = false;
    {
        std::unique_lock lock(storage_->mutex);
        storage_->done_cv.wait(lock, [&] {
            return storage_->active_workers == 0 &&
                   (storage_->task_cursor >= storage_->tasks.size() ||
                    storage_->job_abort.load(std::memory_order_acquire));
        });
        storage_->job_active = false;
        storage_->deferred_copy = {};
        err = storage_->job_error;
        group_identity_check = storage_->job_group_identity_check;
    }

    std::exception_ptr identity_error;
    Failure identity_failure = Failure::source_changed;
    std::size_t identity_bytes = 0;
    int identity_system_error = 0;
    std::uint64_t identity_offset = 0;
    if (!err && group_identity_check && missing_tasks_ > 0) {
        try {
            storage_->source->verify_identity();
        } catch (const Error & error) {
            identity_error = std::current_exception();
            identity_failure = error.failure;
            identity_bytes = error.bytes_read;
            identity_system_error = error.system_error;
            identity_offset = error.offset;
        } catch (...) {
            identity_error = std::current_exception();
        }
    }

    {
        std::lock_guard lock(storage_->mutex);
        if (disk_blocks_sink_) {
            *disk_blocks_sink_ = storage_->job_parallel_disk_blocks;
        }
        storage_->stats.bytes_read += storage_->job_delta.bytes_read;
        storage_->stats.blocks_read += storage_->job_delta.blocks_read;
        storage_->stats.cached_blocks += storage_->job_delta.cached_blocks;
        finalized_ = true;
        if (err || identity_error) {
            ++storage_->stats.groups_failed;
            storage_->status.state = GroupState::failed;
            if (err) {
                storage_->status.failure = storage_->job_has_ppr_error ? storage_->job_failure : Failure::allocation;
                storage_->status.failed_expert = storage_->job_failed_expert;
                storage_->status.failed_role = storage_->job_failed_role;
                storage_->status.failed_bytes_read = storage_->job_failed_bytes_read;
                storage_->status.system_error = storage_->job_system_error;
                storage_->status.file_offset = storage_->job_file_offset;
            } else {
                // Group-level post-read identity check: never publish a ready group
                // whose source changed while its blocks were read.
                storage_->status.failure = identity_failure;
                storage_->status.failed_bytes_read = identity_bytes;
                storage_->status.system_error = identity_system_error;
                storage_->status.file_offset = identity_offset;
            }
        } else {
            storage_->stats.peak_used_bytes = std::max(storage_->stats.peak_used_bytes, storage_->job_used_bytes);
            ++storage_->stats.groups_ready;
            storage_->status.state = GroupState::ready;
        }
    }
    if (err) {
        std::rethrow_exception(err);
    }
    if (identity_error) {
        std::rethrow_exception(identity_error);
    }
}

ExpertBuffer::AsyncGroup ExpertBuffer::prepare_async(std::size_t layer, const std::int32_t * expert_ids,
                                                     std::size_t count,
                                                     const CachedBlock & copy_immediate,
                                                     const CachedBlock & copy_deferred,
                                                     const PrepareOptions & options) {
    const auto storage = storage_;
    {
        std::lock_guard lock(storage->mutex);
        if (storage->status.state == GroupState::ready || storage->status.state == GroupState::preparing) {
            throw Error(Failure::busy, "expert bank still has a writer or consumer");
        }
        // Lazily start persistent P0 I/O worker pool on first async use.
        if (storage->workers.empty()) {
            storage->start_pool(std::max<std::size_t>(1, storage->pool_threads));
        }
        const auto generation = storage->status.generation + 1;
        storage->status = {GroupState::preparing, generation, layer, {}};
        storage->job_building = true;
        storage->job_active = false;
        storage->job_layer = layer;
        storage->job_used_bytes = 0;
        storage->task_cursor = 0;
        storage->ready_slots = 0;
        storage->job_abort.store(false, std::memory_order_release);
        storage->tasks.clear();
        storage->job_delta = {};
        storage->job_parallel_disk_blocks = 0;
        storage->job_error = {};
        storage->job_has_ppr_error = false;
        storage->job_failure = Failure::allocation;
        storage->job_failed_expert = 0;
        storage->job_failed_role = Role::gate;
        storage->job_failed_bytes_read = 0;
        storage->job_system_error = 0;
        storage->job_file_offset = 0;
        storage->deferred_copy = copy_deferred;
        storage->job_verify_block_identity = !options.group_identity_check;
        storage->job_group_identity_check = options.group_identity_check;
        storage->job_allow_direct_io = options.allow_direct_io;
    }

    std::uint64_t local_cached_blocks = 0;
    try {
        if (!expert_ids || count == 0 || layer >= storage->source->layers()) {
            throw Error(Failure::invalid_group, "invalid expert group");
        }
        if (count > storage->stats.slots) {
            throw Error(Failure::insufficient_budget, "expert group exceeds the declared slots");
        }
        for (std::size_t slot = 0; slot < count; ++slot) {
            const auto id = expert_ids[slot];
            if (id < 0 || static_cast<std::size_t>(id) >= storage->source->experts()) {
                throw Error(Failure::out_of_range, "expert ID outside the source");
            }
            if (std::find(expert_ids, expert_ids + slot, id) != expert_ids + slot) {
                throw Error(Failure::invalid_group, "duplicate expert in group");
            }
        }
        // Verify source file identity fail-closed BEFORE launching P0 workers or round-1 compute.
        storage->source->verify_identity();

        // Build per-job task queue and slot readiness locally so idle workers
        // waking spuriously under mutex never race with classification writes.
        const std::size_t active_roles = storage->source->active_role_count(layer);
        std::vector<Storage::IoTask> local_tasks;
        local_tasks.reserve(count * active_roles);
        std::vector<std::uint8_t> local_roles_rem(count, static_cast<std::uint8_t>(active_roles));
        std::vector<std::uint8_t> local_slot_ready(count, 0);
        std::size_t used_bytes = 0;
        for (const auto block_role : roles) {
            if (storage->source->has_role(layer, block_role)) {
                used_bytes += count * storage->source->block(layer, 0, block_role).bytes;
            }
        }
        std::size_t ready_count = 0;

        // Classify and fill immediately-ready blocks synchronously (CS hits & already-ready HS).
        // Without coalescing, queue missing tasks in (slot, role) order so whole experts
        // complete early in waves for dynamic multi-round coalescing (D2-3).
        // Coalescing is applied only to whole-group consumption; it is disabled when a
        // deferred copy exists so an in-flight HS hit is never delayed behind a run.
        const bool coalesce = options.coalesce_contiguous && !copy_deferred;
        if (!coalesce) {
            for (std::size_t slot = 0; slot < count; ++slot) {
                const auto expert = expert_ids[slot];
                for (const auto block_role : roles) {
                    if (!storage->source->has_role(layer, block_role)) {
                        continue;
                    }
                    const auto layout = storage->source->block(layer, 0, block_role);
                    auto * data = storage->data(block_role) + slot * layout.bytes;
                    if (copy_immediate && copy_immediate(expert, block_role, data, layout.bytes)) {
                        ++local_cached_blocks;
                        --local_roles_rem[slot];
                        if (local_roles_rem[slot] == 0) {
                            local_slot_ready[slot] = 1;
                            ++ready_count;
                        }
                    } else {
                        local_tasks.push_back({slot, expert, block_role, data, layout.bytes});
                    }
                }
            }
        } else {
            for (const auto block_role : roles) {
                if (!storage->source->has_role(layer, block_role)) {
                    continue;
                }
                const auto layout = storage->source->block(layer, 0, block_role);
                std::size_t slot = 0;
                while (slot < count) {
                    const auto expert = expert_ids[slot];
                    auto * data = storage->data(block_role) + slot * layout.bytes;
                    if (copy_immediate && copy_immediate(expert, block_role, data, layout.bytes)) {
                        ++local_cached_blocks;
                        --local_roles_rem[slot];
                        if (local_roles_rem[slot] == 0) {
                            local_slot_ready[slot] = 1;
                            ++ready_count;
                        }
                        ++slot;
                        continue;
                    }
                    std::size_t run = 1;
                    bool stopped_at_hit = false;
                    while (slot + run < count &&
                           static_cast<std::int64_t>(expert_ids[slot + run]) ==
                               static_cast<std::int64_t>(expert) + static_cast<std::int64_t>(run)) {
                        auto * next_data = data + run * layout.bytes;
                        if (copy_immediate &&
                            copy_immediate(expert_ids[slot + run], block_role, next_data, layout.bytes)) {
                            ++local_cached_blocks;
                            --local_roles_rem[slot + run];
                            if (local_roles_rem[slot + run] == 0) {
                                local_slot_ready[slot + run] = 1;
                                ++ready_count;
                            }
                            stopped_at_hit = true;
                            break;
                        }
                        ++run;
                    }
                    local_tasks.push_back({slot, expert, block_role, data, layout.bytes, run});
                    slot += run;
                    if (stopped_at_hit) {
                        ++slot;
                    }
                }
            }
        }

        std::size_t missing_tasks = 0;
        std::size_t missing_blocks = 0;
        for (const auto & task : local_tasks) {
            missing_blocks += task.slot_count;
        }
        {
            std::lock_guard lock(storage->mutex);
            storage->tasks.swap(local_tasks);
            std::copy(local_roles_rem.begin(), local_roles_rem.end(), storage->slot_roles_remaining.begin());
            std::copy(local_slot_ready.begin(), local_slot_ready.end(), storage->slot_ready.begin());
            storage->job_delta.cached_blocks = local_cached_blocks;
            storage->job_used_bytes = used_bytes;
            storage->ready_slots = ready_count;
            missing_tasks = storage->tasks.size();
            storage->job_building = false;
            if (missing_tasks > 0) {
                storage->job_active = true;
            }
        }
        if (missing_tasks > 0) {
            storage->pool_cv.notify_all();
        }
        return AsyncGroup(storage, count, missing_tasks, missing_blocks);
    } catch (const Error & error) {
        std::lock_guard lock(storage->mutex);
        storage->job_building = false;
        storage->job_active = false;
        storage->deferred_copy = {};
        storage->stats.cached_blocks += local_cached_blocks;
        ++storage->stats.groups_failed;
        storage->status.state = GroupState::failed;
        storage->status.failure = error.failure;
        storage->status.failed_bytes_read = error.bytes_read;
        storage->status.system_error = error.system_error;
        storage->status.file_offset = error.offset;
        throw;
    } catch (...) {
        std::lock_guard lock(storage->mutex);
        storage->job_building = false;
        storage->job_active = false;
        storage->deferred_copy = {};
        storage->stats.cached_blocks += local_cached_blocks;
        ++storage->stats.groups_failed;
        storage->status.state = GroupState::failed;
        storage->status.failure = Failure::allocation;
        throw;
    }
}

ExpertBuffer::Lease ExpertBuffer::prepare(std::size_t layer, const std::int32_t * expert_ids,
                                         std::size_t count, const CachedBlock & copy_cached,
                                         const PrepareOptions & options) {
    const auto storage = storage_;
    {
        std::lock_guard lock(storage->mutex);
        if (storage->status.state == GroupState::ready || storage->status.state == GroupState::preparing) {
            throw Error(Failure::busy, "expert bank still has a writer or consumer");
        }
        const auto generation = storage->status.generation + 1;
        storage->status = {GroupState::preparing, generation, layer, {}};
    }

    BufferStats delta;
    std::size_t used_bytes = 0;
    std::size_t expert = 0;
    std::size_t expert_count = 1;
    Role role = Role::gate;
    try {
        if (!expert_ids || count == 0 || layer >= storage->source->layers()) {
            throw Error(Failure::invalid_group, "invalid expert group");
        }
        if (count > storage->stats.slots) {
            throw Error(Failure::insufficient_budget, "expert group exceeds the declared slots");
        }
        for (std::size_t slot = 0; slot < count; ++slot) {
            const auto id = expert_ids[slot];
            if (id < 0 || static_cast<std::size_t>(id) >= storage->source->experts()) {
                throw Error(Failure::out_of_range, "expert ID outside the source");
            }
            if (std::find(expert_ids, expert_ids + slot, id) != expert_ids + slot) {
                throw Error(Failure::invalid_group, "duplicate expert in group");
            }
        }
        for (const auto block_role : roles) {
            if (storage->source->has_role(layer, block_role)) {
                used_bytes += count * storage->source->block(layer, 0, block_role).bytes;
            }
        }
        // With a group-level identity check, verify the source once before any
        // block is read and skip the per-extent checks; the final verify below
        // still gates publication of the ready group.
        if (options.group_identity_check) {
            storage->source->verify_identity();
        }
        if (storage->batch_backend) {
            std::vector<Storage::IoTask> local_tasks;
            local_tasks.reserve(count * storage->source->active_role_count(layer));
            for (const auto block_role : roles) {
                if (!storage->source->has_role(layer, block_role)) {
                    continue;
                }
                role = block_role;
                const auto layout = storage->source->block(layer, 0, role);
                std::size_t slot = 0;
                while (slot < count) {
                    expert = static_cast<std::size_t>(expert_ids[slot]);
                    auto * data = storage->data(role) + slot * layout.bytes;
                    if (copy_cached && copy_cached(expert_ids[slot], role, data, layout.bytes)) {
                        ++delta.cached_blocks;
                        ++slot;
                        continue;
                    }
                    std::size_t run = 1;
                    bool stopped_at_hit = false;
                    if (options.coalesce_contiguous) {
                        while (slot + run < count &&
                               static_cast<std::int64_t>(expert_ids[slot + run]) ==
                                   static_cast<std::int64_t>(expert_ids[slot]) + static_cast<std::int64_t>(run)) {
                            auto * next_data = data + run * layout.bytes;
                            if (copy_cached &&
                                copy_cached(expert_ids[slot + run], role, next_data, layout.bytes)) {
                                ++delta.cached_blocks;
                                stopped_at_hit = true;
                                break;
                            }
                            ++run;
                        }
                    }
                    local_tasks.push_back({slot, expert_ids[slot], role, data, layout.bytes, run});
                    slot += run;
                    if (stopped_at_hit) {
                        ++slot;
                    }
                }
            }
            if (!local_tasks.empty()) {
                std::exception_ptr sync_err;
                storage->batch_backend->execute_batch(
                    layer, local_tasks, !options.group_identity_check, /*single_issuer_thread=*/false,
                    options.allow_direct_io, {}, {},
                    [&](const Storage::IoTask & task, bool /*cached*/, std::size_t bytes) {
                        delta.bytes_read += bytes;
                        delta.blocks_read += task.slot_count;
                    },
                    [&](const Storage::IoTask & task, std::exception_ptr err, bool /*is_ppr*/,
                        Failure /*failure*/, std::size_t /*failed_exp*/, std::size_t /*failed_bytes*/,
                        std::size_t /*total_read*/, int /*sys_err*/, std::uint64_t /*file_off*/) {
                        if (!sync_err) {
                            expert = static_cast<std::size_t>(task.expert);
                            expert_count = task.slot_count;
                            role = task.role;
                            sync_err = err;
                        }
                    });
                if (sync_err) {
                    std::rethrow_exception(sync_err);
                }
            }
        } else {
            for (const auto block_role : roles) {
                if (!storage->source->has_role(layer, block_role)) {
                    continue;
                }
                role = block_role;
                const auto layout = storage->source->block(layer, 0, role);
                std::size_t slot = 0;
                while (slot < count) {
                    expert = static_cast<std::size_t>(expert_ids[slot]);
                    auto * data = storage->data(role) + slot * layout.bytes;
                    if (copy_cached && copy_cached(expert_ids[slot], role, data, layout.bytes)) {
                        ++delta.cached_blocks;
                        ++slot;
                        continue;
                    }
                    std::size_t run = 1;
                    bool stopped_at_hit = false;
                    if (options.coalesce_contiguous) {
                        while (slot + run < count &&
                               static_cast<std::int64_t>(expert_ids[slot + run]) ==
                                   static_cast<std::int64_t>(expert_ids[slot]) + static_cast<std::int64_t>(run)) {
                            auto * next_data = data + run * layout.bytes;
                            if (copy_cached &&
                                copy_cached(expert_ids[slot + run], role, next_data, layout.bytes)) {
                                ++delta.cached_blocks;
                                stopped_at_hit = true;
                                break;
                            }
                            ++run;
                        }
                    }
                    expert_count = run;
                    const bool use_direct = options.allow_direct_io &&
                                            storage->direct_mode != IoDirectMode::off &&
                                            storage->source->has_direct_io();
                    delta.bytes_read += storage->source->read_contiguous(
                        layer, expert, run, role, data, run * layout.bytes,
                        !options.group_identity_check, use_direct);
                    delta.blocks_read += run;
                    slot += run;
                    if (stopped_at_hit) {
                        ++slot;
                    }
                }
            }
        }
        storage->source->verify_identity();
        std::lock_guard lock(storage->mutex);
        storage->stats.bytes_read += delta.bytes_read;
        storage->stats.blocks_read += delta.blocks_read;
        storage->stats.cached_blocks += delta.cached_blocks;
        storage->stats.peak_used_bytes = std::max(
            storage->stats.peak_used_bytes, used_bytes);
        ++storage->stats.groups_ready;
        storage->status.state = GroupState::ready;
        return Lease(storage, count, storage->status.generation);
    } catch (const Error & error) {
        std::size_t failed_expert = expert;
        if (error.failure == Failure::short_read || error.failure == Failure::io ||
            error.failure == Failure::invalid_payload) {
            failed_expert = failed_expert_for(*storage->source, layer, expert, role,
                                              error.offset, expert_count);
        }
        const auto read_bytes = total_read_bytes_for(*storage->source, layer, expert, role,
                                                     expert_count, error);
        std::lock_guard lock(storage->mutex);
        storage->stats.bytes_read += delta.bytes_read + read_bytes;
        storage->stats.blocks_read += delta.blocks_read;
        storage->stats.cached_blocks += delta.cached_blocks;
        ++storage->stats.groups_failed;
        storage->status.state = GroupState::failed;
        storage->status.failure = error.failure;
        storage->status.failed_expert = failed_expert;
        storage->status.failed_role = role;
        storage->status.failed_bytes_read = error.bytes_read;
        storage->status.system_error = error.system_error;
        storage->status.file_offset = error.offset;
        throw;
    } catch (...) {
        std::lock_guard lock(storage->mutex);
        storage->stats.bytes_read += delta.bytes_read;
        storage->stats.blocks_read += delta.blocks_read;
        storage->stats.cached_blocks += delta.cached_blocks;
        ++storage->stats.groups_failed;
        storage->status.state = GroupState::failed;
        storage->status.failure = Failure::allocation;
        throw;
    }
}

BufferStats ExpertBuffer::stats() const {
    std::lock_guard lock(storage_->mutex);
    return storage_->stats;
}

void ExpertBuffer::prepare_external(std::size_t layer, const std::int32_t * expert_ids,
                                    std::size_t count,
                                    const std::array<unsigned char *, 3> * dest_ptrs,
                                    const std::uint8_t * already_ready,
                                    const CachedBlock & copy_cached,
                                    const PrepareOptions & options) {
    const auto storage = storage_;
    {
        std::lock_guard lock(storage->mutex);
        if (storage->status.state == GroupState::ready || storage->status.state == GroupState::preparing) {
            throw Error(Failure::busy, "expert bank still has a writer or consumer");
        }
        const auto generation = storage->status.generation + 1;
        storage->status = {GroupState::preparing, generation, layer, {}};
    }

    BufferStats delta;
    std::size_t expert = 0;
    Role role = Role::gate;
    try {
        if (!expert_ids || !dest_ptrs || !already_ready || count == 0 || layer >= storage->source->layers()) {
            throw Error(Failure::invalid_group, "invalid external expert group");
        }
        if (count > storage->stats.slots) {
            throw Error(Failure::insufficient_budget, "external expert group exceeds declared slots");
        }
        for (std::size_t slot = 0; slot < count; ++slot) {
            const auto id = expert_ids[slot];
            if (id < 0 || static_cast<std::size_t>(id) >= storage->source->experts()) {
                throw Error(Failure::out_of_range, "expert ID outside the source");
            }
            if (std::find(expert_ids, expert_ids + slot, id) != expert_ids + slot) {
                throw Error(Failure::invalid_group, "duplicate expert in group");
            }
        }
        if (options.group_identity_check) {
            storage->source->verify_identity();
        }
        const std::size_t active_roles = storage->source->active_role_count(layer);
        if (storage->batch_backend) {
            std::vector<Storage::IoTask> local_tasks;
            local_tasks.reserve(count * active_roles);
            for (std::size_t slot = 0; slot < count; ++slot) {
                if (already_ready[slot]) {
                    delta.cached_blocks += active_roles;
                    continue;
                }
                expert = static_cast<std::size_t>(expert_ids[slot]);
                for (const auto block_role : roles) {
                    if (!storage->source->has_role(layer, block_role)) {
                        continue;
                    }
                    role = block_role;
                    const auto r = static_cast<std::size_t>(role);
                    const auto layout = storage->source->block(layer, 0, role);
                    auto * dst = dest_ptrs[slot][r];
                    if (copy_cached && copy_cached(expert_ids[slot], role, dst, layout.bytes)) {
                        ++delta.cached_blocks;
                    } else {
                        local_tasks.push_back({slot, expert_ids[slot], role, dst, layout.bytes, 1});
                    }
                }
            }
            if (!local_tasks.empty()) {
                std::exception_ptr sync_err;
                storage->batch_backend->execute_batch(
                    layer, local_tasks, !options.group_identity_check, /*single_issuer_thread=*/false,
                    options.allow_direct_io, {}, {},
                    [&](const Storage::IoTask & task, bool /*cached*/, std::size_t bytes) {
                        delta.bytes_read += bytes;
                        delta.blocks_read += task.slot_count;
                    },
                    [&](const Storage::IoTask & task, std::exception_ptr err, bool /*is_ppr*/,
                        Failure /*failure*/, std::size_t /*failed_exp*/, std::size_t /*failed_bytes*/,
                        std::size_t /*total_read*/, int /*sys_err*/, std::uint64_t /*file_off*/) {
                        if (!sync_err) {
                            expert = static_cast<std::size_t>(task.expert);
                            role = task.role;
                            sync_err = err;
                        }
                    });
                if (sync_err) {
                    std::rethrow_exception(sync_err);
                }
            }
        } else {
            for (std::size_t slot = 0; slot < count; ++slot) {
                if (already_ready[slot]) {
                    delta.cached_blocks += active_roles;
                    continue;
                }
                expert = static_cast<std::size_t>(expert_ids[slot]);
                for (const auto block_role : roles) {
                    if (!storage->source->has_role(layer, block_role)) {
                        continue;
                    }
                    role = block_role;
                    const auto r = static_cast<std::size_t>(role);
                    const auto layout = storage->source->block(layer, 0, role);
                    auto * dst = dest_ptrs[slot][r];
                    if (copy_cached && copy_cached(expert_ids[slot], role, dst, layout.bytes)) {
                        ++delta.cached_blocks;
                    } else {
                        const bool use_direct = options.allow_direct_io &&
                                                storage->direct_mode != IoDirectMode::off &&
                                                storage->source->has_direct_io();
                        delta.bytes_read += storage->source->read_contiguous(
                            layer, expert, 1, role, dst, layout.bytes, !options.group_identity_check,
                            use_direct);
                        ++delta.blocks_read;
                    }
                }
            }
        }
        storage->source->verify_identity();
        std::lock_guard lock(storage->mutex);
        storage->stats.bytes_read += delta.bytes_read;
        storage->stats.blocks_read += delta.blocks_read;
        storage->stats.cached_blocks += delta.cached_blocks;
        ++storage->stats.groups_ready;
        ++storage->stats.groups_released;
        storage->status.state = GroupState::idle;
    } catch (const Error & error) {
        const auto read_bytes = total_read_bytes_for(*storage->source, layer, expert, role, 1, error);
        std::lock_guard lock(storage->mutex);
        storage->stats.bytes_read += delta.bytes_read + read_bytes;
        storage->stats.blocks_read += delta.blocks_read;
        storage->stats.cached_blocks += delta.cached_blocks;
        ++storage->stats.groups_failed;
        storage->status.state = GroupState::failed;
        storage->status.failure = error.failure;
        storage->status.failed_expert = expert;
        storage->status.failed_role = role;
        storage->status.failed_bytes_read = error.bytes_read;
        storage->status.system_error = error.system_error;
        storage->status.file_offset = error.offset;
        throw;
    } catch (...) {
        std::lock_guard lock(storage->mutex);
        storage->stats.bytes_read += delta.bytes_read;
        storage->stats.blocks_read += delta.blocks_read;
        storage->stats.cached_blocks += delta.cached_blocks;
        ++storage->stats.groups_failed;
        storage->status.state = GroupState::failed;
        storage->status.failure = Failure::allocation;
        throw;
    }
}

ExpertBuffer::AsyncGroup ExpertBuffer::prepare_external_async(
    std::size_t layer, const std::int32_t * expert_ids, std::size_t count,
    const std::array<unsigned char *, 3> * dest_ptrs,
    const std::uint8_t * already_ready,
    const CachedBlock & copy_deferred,
    const PrepareOptions & options) {
    const auto storage = storage_;
    {
        std::lock_guard lock(storage->mutex);
        if (storage->status.state == GroupState::ready || storage->status.state == GroupState::preparing) {
            throw Error(Failure::busy, "expert bank still has a writer or consumer");
        }
        if (storage->workers.empty()) {
            storage->start_pool(std::max<std::size_t>(1, storage->pool_threads));
        }
        const auto generation = storage->status.generation + 1;
        storage->status = {GroupState::preparing, generation, layer, {}};
        storage->job_building = true;
        storage->job_active = false;
        storage->job_layer = layer;
        storage->job_used_bytes = 0;
        storage->task_cursor = 0;
        storage->ready_slots = 0;
        storage->job_abort.store(false, std::memory_order_release);
        storage->tasks.clear();
        storage->job_delta = {};
        storage->job_parallel_disk_blocks = 0;
        storage->job_error = {};
        storage->job_has_ppr_error = false;
        storage->job_failure = Failure::allocation;
        storage->job_failed_expert = 0;
        storage->job_failed_role = Role::gate;
        storage->job_failed_bytes_read = 0;
        storage->job_system_error = 0;
        storage->job_file_offset = 0;
        storage->deferred_copy = copy_deferred;
        storage->job_verify_block_identity = !options.group_identity_check;
        storage->job_group_identity_check = options.group_identity_check;
        storage->job_allow_direct_io = options.allow_direct_io;
    }

    std::uint64_t local_cached_blocks = 0;
    try {
        if (!expert_ids || !dest_ptrs || !already_ready || count == 0 || layer >= storage->source->layers()) {
            throw Error(Failure::invalid_group, "invalid external expert group");
        }
        if (count > storage->stats.slots) {
            throw Error(Failure::insufficient_budget, "external expert group exceeds declared slots");
        }
        for (std::size_t slot = 0; slot < count; ++slot) {
            const auto id = expert_ids[slot];
            if (id < 0 || static_cast<std::size_t>(id) >= storage->source->experts()) {
                throw Error(Failure::out_of_range, "expert ID outside the source");
            }
            if (std::find(expert_ids, expert_ids + slot, id) != expert_ids + slot) {
                throw Error(Failure::invalid_group, "duplicate expert in group");
            }
        }
        storage->source->verify_identity();

        const std::size_t active_roles = storage->source->active_role_count(layer);
        std::vector<Storage::IoTask> local_tasks;
        local_tasks.reserve(count * active_roles);
        std::vector<std::uint8_t> local_roles_rem(count, static_cast<std::uint8_t>(active_roles));
        std::vector<std::uint8_t> local_slot_ready(count, 0);
        std::size_t ready_count = 0;

        for (std::size_t slot = 0; slot < count; ++slot) {
            if (already_ready[slot]) {
                local_cached_blocks += active_roles;
                local_roles_rem[slot] = 0;
                local_slot_ready[slot] = 1;
                ++ready_count;
                continue;
            }
            const auto expert = expert_ids[slot];
            for (const auto block_role : roles) {
                if (!storage->source->has_role(layer, block_role)) {
                    continue;
                }
                const auto r = static_cast<std::size_t>(block_role);
                const auto layout = storage->source->block(layer, 0, block_role);
                local_tasks.push_back({slot, expert, block_role, dest_ptrs[slot][r], layout.bytes, 1});
            }
        }

        std::size_t missing_tasks = 0;
        const std::size_t missing_blocks = local_tasks.size();
        {
            std::lock_guard lock(storage->mutex);
            storage->tasks.swap(local_tasks);
            std::copy(local_roles_rem.begin(), local_roles_rem.end(), storage->slot_roles_remaining.begin());
            std::copy(local_slot_ready.begin(), local_slot_ready.end(), storage->slot_ready.begin());
            storage->job_delta.cached_blocks = local_cached_blocks;
            storage->job_used_bytes = 0;
            storage->ready_slots = ready_count;
            missing_tasks = storage->tasks.size();
            storage->job_building = false;
            if (missing_tasks > 0) {
                storage->job_active = true;
            }
        }
        if (missing_tasks > 0) {
            storage->pool_cv.notify_all();
        }
        return AsyncGroup(storage, count, missing_tasks, missing_blocks);
    } catch (const Error & error) {
        std::lock_guard lock(storage->mutex);
        storage->job_building = false;
        storage->job_active = false;
        storage->deferred_copy = {};
        storage->stats.cached_blocks += local_cached_blocks;
        ++storage->stats.groups_failed;
        storage->status.state = GroupState::failed;
        storage->status.failure = error.failure;
        storage->status.failed_bytes_read = error.bytes_read;
        storage->status.system_error = error.system_error;
        storage->status.file_offset = error.offset;
        throw;
    } catch (...) {
        std::lock_guard lock(storage->mutex);
        storage->job_building = false;
        storage->job_active = false;
        storage->deferred_copy = {};
        storage->stats.cached_blocks += local_cached_blocks;
        ++storage->stats.groups_failed;
        storage->status.state = GroupState::failed;
        storage->status.failure = Failure::allocation;
        throw;
    }
}

GroupStatus ExpertBuffer::status() const {
    std::lock_guard lock(storage_->mutex);
    return storage_->status;
}

} // namespace ppr
