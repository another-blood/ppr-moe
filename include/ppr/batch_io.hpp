#pragma once

#include "ppr/expert_source.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ppr {

class AllocationLedger;

enum class IoEngine : std::uint8_t { pread = 0, io_uring = 1, auto_select = 2 };
// IoDirectMode is defined in ppr/expert_source.hpp.

struct IoCapabilityProbe {
    bool io_uring_available = false;
    int io_uring_errno = 0;
    bool o_direct_available = false;
    int o_direct_errno = 0;
    std::size_t o_direct_alignment = 4096;
    std::string reason;
};

// Probes kernel/sandbox I/O capabilities at runtime (independent of OS name):
// - tests io_uring_setup (detecting seccomp EPERM, Android SELinux EACCES, or ENOSYS);
// - if fd >= 0, tests opening an O_DIRECT handle + one page-aligned pread(4096@0).
IoCapabilityProbe probe_io_capabilities(int fd = -1) noexcept;

struct IoEngineConfig {
    IoEngine engine = IoEngine::pread;
    std::size_t uring_qd = 32;
    IoDirectMode direct_mode = IoDirectMode::off;
    std::size_t direct_slots = 0; // 0 = default min(uring_qd, 8); explicit 1..32
};

struct BatchReadTask {
    std::size_t slot = 0;
    std::int32_t expert = 0;
    Role role = Role::gate;
    unsigned char * dest = nullptr;
    std::size_t bytes = 0;       // single-expert block bytes
    std::size_t slot_count = 1;  // contiguous experts (>1 when coalesced)
};

// OS-agnostic batch I/O backend sitting below ExpertBuffer (and future Stage-B
// BankClass SlotPool). Implementations own platform rings and any page-aligned
// bounce memory, and guarantee all in-flight I/O is drained before returning.
class BatchIoBackend {
public:
    using DeferredCopy = std::function<bool(std::int32_t, Role, void *, std::size_t)>;
    using OnTaskDone = std::function<void(const BatchReadTask & task, bool cached, std::size_t bytes)>;
    using OnTaskError = std::function<void(const BatchReadTask & task, std::exception_ptr err,
                                           bool is_ppr_error, Failure failure,
                                           std::size_t failed_expert, std::size_t failed_bytes,
                                           std::size_t total_read_bytes, int system_error,
                                           std::uint64_t file_offset)>;

    virtual ~BatchIoBackend() = default;

    // Resolves IoEngine::auto_select to a concrete engine (io_uring if supported by
    // the kernel, else pread). Explicit IoEngine::io_uring fails closed if unavailable.
    static IoEngine resolve_engine(IoEngineConfig config);

    // Extra bytes allocated through AllocationLedger for this backend (e.g. O_DIRECT bounce).
    static std::size_t allocation_size(const ExpertSource & source, IoEngineConfig config);

    // Creates the concrete async batch backend for a resolved non-pread engine.
    static std::unique_ptr<BatchIoBackend> create(
        std::shared_ptr<const ExpertSource> source,
        std::shared_ptr<AllocationLedger> ledger,
        IoEngineConfig config);

    virtual std::size_t allocated_bytes() const = 0;
    virtual bool uses_direct_io() const = 0;

    // Executes missing-block tasks for `layer`. Set `single_issuer_thread = true`
    // only when always invoked from one dedicated I/O worker thread.
    // `use_direct_for_batch` allows phase-selective O_DIRECT (e.g. prefill-only).
    virtual void execute_batch(std::size_t layer,
                               const std::vector<BatchReadTask> & tasks,
                               bool verify_block_identity,
                               bool single_issuer_thread,
                               bool use_direct_for_batch,
                               const DeferredCopy & copy_deferred,
                               const std::function<bool()> & external_abort,
                               const OnTaskDone & on_done,
                               const OnTaskError & on_error) = 0;
};

} // namespace ppr
