#include "ppr/recovery.hpp"

#include <limits>
#include <stdexcept>

namespace ppr {
namespace {

using Clock = std::chrono::steady_clock;

bool valid(ReplayBatch batch) {
    return batch.tokens && batch.count && batch.count <=
        std::numeric_limits<std::size_t>::max() / sizeof(*batch.tokens);
}

} // namespace

ForwardRecovery::ForwardRecovery(RecoveryLimits limits) : limits_(limits) {
    if (limits_.attempts &&
        (!limits_.tokens || !limits_.input_bytes || limits_.time <= limits_.time.zero())) {
        throw std::invalid_argument("recovery requires explicit token, byte and time bounds");
    }
}

ForwardResult ForwardRecovery::forward(const Source & source, const Forward & execute,
                                        const Rebuild & rebuild, const Record & record) {
    if (progress_.stopped) {
        throw std::logic_error("the forward execution has stopped");
    }
    const auto current_index = progress_.committed_batches;
    const auto current = source(current_index);
    if (!valid(current) || current.count > SIZE_MAX - progress_.committed_tokens) {
        throw std::invalid_argument("invalid current batch in replay source");
    }
    const auto emit = [&](RecoveryEvent event, std::size_t batch, ForwardResult result, const char * reason) {
        if (record) {
            record({event, batch, result, progress_, reason});
        }
    };
    const auto accept = [&] {
        ++progress_.committed_batches;
        progress_.committed_tokens += current.count;
    };
    auto result = execute(current, false);
    if (result.engine_status == 0) {
        accept();
        return result;
    }
    progress_.stopped = true;
    emit(RecoveryEvent::failed, current_index, result, "current engine state may be partial");
    if (result.failure != ForwardFailure::recoverable_io) {
        emit(RecoveryEvent::stopped, current_index, result, "failure class cannot be replayed");
        return result;
    }
    const auto started = Clock::now();
    const auto expired = [&] { return spent_ + (Clock::now() - started) >= limits_.time; };
    const auto finish = [&](const char * reason) {
        spent_ += Clock::now() - started;
        emit(RecoveryEvent::stopped, current_index, result, reason);
        return result;
    };

    // Charge the failed batch retry as recovery work in addition to the prefix.
    const auto tokens = progress_.committed_tokens + current.count;
    while (progress_.attempts < limits_.attempts && !expired()) {
        if (tokens > limits_.tokens - progress_.replayed_tokens ||
            tokens > (limits_.input_bytes - progress_.replayed_bytes) / sizeof(*current.tokens)) {
            return finish("replay input budget exhausted");
        }
        ++progress_.attempts;
        emit(RecoveryEvent::rebuild, current_index, result, "close old context, then rebuild");
        if (!rebuild()) {
            return finish("old context could not be safely replaced");
        }
        ++progress_.epoch;

        std::size_t prefix_tokens = 0;
        for (std::size_t index = 0; index <= current_index; ++index) {
            if (expired()) {
                return finish("recovery time budget exhausted");
            }
            const bool replay = index != current_index;
            const auto batch = replay ? source(index) : current;
            if (!valid(batch) || (replay && batch.count > progress_.committed_tokens - prefix_tokens)) {
                return finish("missing or inconsistent committed replay input");
            }
            if (replay) {
                prefix_tokens += batch.count;
            } else if (prefix_tokens != progress_.committed_tokens) {
                return finish("committed replay extent changed");
            }
            progress_.replayed_tokens += batch.count;
            progress_.replayed_bytes += batch.count * sizeof(*batch.tokens);
            result = execute(batch, replay);
            if (result.engine_status != 0) {
                emit(RecoveryEvent::failed, index, result, "recovery forward failed");
                break;
            }
            if (replay) {
                emit(RecoveryEvent::replayed, index, result, "previously committed input");
            } else {
                // The in-flight CPU call owns its buffers until it returns.
                // Crossing the deadline invalidates the result even on success.
                if (expired()) {
                    result = {-3, ForwardFailure::other};
                    return finish("recovery time budget exhausted");
                }
                accept();
                progress_.stopped = false;
                spent_ += Clock::now() - started;
                emit(RecoveryEvent::recovered, current_index, result, "new context committed current input");
                return result;
            }
        }
        if (result.failure != ForwardFailure::recoverable_io) {
            return finish("recovery failed with a non-retryable error");
        }
    }
    return finish(expired() ? "recovery time budget exhausted" : "recovery attempts exhausted");
}

const char * recovery_event_name(RecoveryEvent event) noexcept {
    switch (event) {
        case RecoveryEvent::failed: return "failed";
        case RecoveryEvent::rebuild: return "rebuild";
        case RecoveryEvent::replayed: return "replayed";
        case RecoveryEvent::recovered: return "recovered";
        case RecoveryEvent::stopped: return "stopped";
    }
    return "unknown";
}

const char * forward_failure_name(ForwardFailure failure) noexcept {
    switch (failure) {
        case ForwardFailure::recoverable_io: return "recoverable_io";
        case ForwardFailure::source_invalid: return "source_invalid";
        case ForwardFailure::cancelled: return "cancelled";
        case ForwardFailure::capacity: return "capacity";
        case ForwardFailure::other: return "other";
    }
    return "unknown";
}

} // namespace ppr
