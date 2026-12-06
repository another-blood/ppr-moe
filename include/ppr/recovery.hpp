#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>

namespace ppr {

struct RecoveryLimits {
    std::size_t attempts = 0;
    std::size_t tokens = 0;
    std::size_t input_bytes = 0;
    std::chrono::milliseconds time{0};
};

enum class ForwardFailure {
    recoverable_io,
    source_invalid,
    cancelled,
    capacity,
    other,
};

struct ForwardResult {
    int engine_status = 0;
    ForwardFailure failure = ForwardFailure::other;
};

struct ReplayBatch {
    const std::int32_t * tokens = nullptr;
    std::size_t count = 0;
};

struct RecoveryProgress {
    std::size_t committed_batches = 0;
    std::size_t committed_tokens = 0;
    std::size_t attempts = 0;
    std::size_t replayed_tokens = 0;
    std::size_t replayed_bytes = 0;
    std::size_t epoch = 0;
    bool stopped = false;
};

enum class RecoveryEvent {
    failed,
    rebuild,
    replayed,
    recovered,
    stopped,
};

struct RecoveryRecord {
    RecoveryEvent event;
    std::size_t batch;
    ForwardResult result;
    RecoveryProgress progress;
    const char * reason;
};

// The owner retains the actual inputs and identical logical batches. A driver
// calls forward in order, publishes results on success, and never re-publishes
// the results produced while this controller is rebuilding the engine.
class ForwardRecovery {
public:
    explicit ForwardRecovery(RecoveryLimits limits);

    using Source = std::function<ReplayBatch(std::size_t)>;
    using Forward = std::function<ForwardResult(ReplayBatch, bool replaying)>;
    using Rebuild = std::function<bool()>;
    using Record = std::function<void(const RecoveryRecord &)>;

    ForwardResult forward(const Source & source, const Forward & execute,
                          const Rebuild & rebuild, const Record & record);

    const RecoveryProgress & progress() const { return progress_; }

private:
    RecoveryLimits limits_;
    RecoveryProgress progress_;
    std::chrono::steady_clock::duration spent_{};
};

const char * recovery_event_name(RecoveryEvent event) noexcept;
const char * forward_failure_name(ForwardFailure failure) noexcept;

} // namespace ppr
