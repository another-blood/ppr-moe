#pragma once

#include "ppr/tiny_gru.hpp"

#include <chrono>
#include <filesystem>
#include <functional>
#include <mutex>

namespace ppr {

enum class TrainingPurpose { train, holdout };
enum class TrainingOrigin { local, external };
enum class TrainingMode { automatic, manual, external };

struct TrainingLimits {
    std::size_t store_bytes = 256 * 1024 * 1024;
    std::size_t job_windows = 256;
    std::size_t warmup = 8;
    std::size_t unroll = 8;
    std::size_t minimum_windows = 4;
    std::size_t fresh_trigger = 16;
    std::size_t queued_jobs = 64;
};

struct StoreRecoveryBudget {
    std::chrono::milliseconds time_limit{500};
    std::size_t scan_limit = 4096;
};

struct StoreRecoveryReport {
    bool attempted = false;
    bool healthy = true;
    bool degraded = false;
    bool budget_exhausted = false;
    std::uint64_t elapsed_ms = 0;
    std::size_t scanned_entries = 0;
    std::size_t orphans_removed = 0;
    std::size_t missing_shards_isolated = 0;
    std::size_t corrupt_shards_isolated = 0;
    std::string isolated_scope = "none";
    std::string reason;
};

struct TrainingSelection {
    std::string id;
    std::string scope;
    TrainingMode mode = TrainingMode::automatic;
    std::string base;
    std::size_t maximum_windows = 32;
    float learning_rate = 0.05f;
    std::size_t first_target = 0;
    std::size_t end_target = SIZE_MAX;
};

struct TrainingStatus {
    std::string id, state, base, artifact;
    std::size_t selected = 0;
    std::size_t processed_steps = 0;
    std::size_t observed_targets = 0;
    double last_loss = 0;
    std::size_t attempts = 1;
};

struct TrainingEvaluation {
    std::size_t windows = 0;
    std::size_t groups = 0;
    std::size_t targets = 0;
    double recall = 0;
    double traditional_recall = 0;
    double active_recall = 0;
    bool active_compared = false;
    bool independent = false;
    bool eligible = false;
};

class TrainingControl {
public:
    using Clock = std::chrono::steady_clock;

    class Step {
    public:
        Step(Step && other) noexcept;
        Step & operator=(Step &&) = delete;
        Step(const Step &) = delete;
        ~Step();
    private:
        friend class TrainingControl;
        explicit Step(TrainingControl & domain) : domain_(&domain) {}
        TrainingControl * domain_;
    };

    explicit TrainingControl(Clock::duration normal = std::chrono::seconds(30),
                             Clock::duration low_volume = std::chrono::seconds(300));
    std::uint64_t begin_round();
    void end_round(std::uint64_t round);
    std::optional<Step> claim(TrainingMode mode, bool resume, bool fresh_threshold);
    bool eligible(TrainingMode mode, bool resume, bool fresh_threshold) const;
    bool idle() const;
    bool publish_if_idle(const std::function<void()> & publish);

private:
    bool eligible_locked(TrainingMode mode, bool resume, bool fresh_threshold) const;
    mutable std::mutex mutex_;
    Clock::duration normal_, low_volume_;
    Clock::time_point idle_since_;
    std::vector<std::uint64_t> rounds_;
    std::uint64_t next_round_ = 0;
    bool in_step_ = false;
};

class TrainingStore {
public:
    static constexpr std::size_t record_batch_limit = 4;
    TrainingStore(const std::filesystem::path & directory, GruSpec spec, TrainingLimits limits = {});
    // DATA16 (spec 10.9 & 11.7): Bounded startup recovery for optional inference-time
    // persistent cache. Never throws; isolates unreadable shards while preserving
    // committed records, or returns nullptr with structured degradation report when
    // the store cannot be recovered within budget.
    static std::unique_ptr<TrainingStore> open_with_recovery(
        const std::filesystem::path & directory, GruSpec spec,
        StoreRecoveryBudget budget, StoreRecoveryReport & report,
        TrainingLimits limits = {}) noexcept;
    ~TrainingStore();
    TrainingStore(const TrainingStore &) = delete;

    const GruSpec & spec() const;
    bool record(std::string stream, std::string family, TrainingPurpose purpose, TrainingOrigin origin,
                const std::vector<RoutePosition> & positions);
    // Returns the number of newly registered positions in one catalog transaction.
    std::size_t record_batch(std::string stream, std::string family, TrainingPurpose purpose, TrainingOrigin origin,
                             const std::vector<std::vector<RoutePosition>> & shards);
    TrainingStatus admit(const TrainingSelection & request);
    std::optional<TrainingStatus> schedule(const TrainingSelection & automatic, TrainingControl & control);
    std::optional<TrainingStatus> run_next(TrainingControl & control);
    std::size_t pin_stream(std::string_view stream, bool protect);
    TrainingStatus status(std::string_view job) const;
    TrainingStatus step(std::string_view job, TrainingControl & control);
    TrainingStatus pause(std::string_view job);
    TrainingStatus finish(std::string_view job, bool early_stop = false);
    TrainingStatus cancel(std::string_view job);
    TrainingStatus restart(std::string_view job);
    TrainingEvaluation evaluate(std::string_view job, std::size_t candidate_count,
                                std::size_t minimum_groups, double min_recall);
    bool activate(std::string_view job, TrainingControl & control);
    bool rollback(TrainingControl & control);
    std::string active() const;
    void lock_active(bool lock);
    std::filesystem::path weights(std::string_view artifact) const;

private:
    struct Impl;
    explicit TrainingStore(std::unique_ptr<Impl> impl) noexcept;
    std::size_t record_group(std::string_view stream, std::string_view family, TrainingPurpose purpose,
                             TrainingOrigin origin,
                             const std::vector<std::reference_wrapper<const std::vector<RoutePosition>>> & routes);
    TrainingStatus admit_locked(const TrainingSelection & request, TrainingControl * control);
    TrainingStatus step_locked(std::string_view job, TrainingControl & control);
    std::unique_ptr<Impl> impl_;
};

} // namespace ppr
