#include "ppr/training.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace ppr {

TrainingControl::TrainingControl(Clock::duration normal, Clock::duration low_volume)
    : normal_(normal), low_volume_(low_volume), idle_since_(Clock::now()) {
    if (normal_ < Clock::duration::zero() || low_volume_ < normal_) {
        throw std::invalid_argument("invalid training idle durations");
    }
}

std::uint64_t TrainingControl::begin_round() {
    std::lock_guard lock(mutex_);
    if (rounds_.size() == 1024 || next_round_ == UINT64_MAX) {
        throw std::runtime_error("generation round limit");
    }
    const auto round = ++next_round_;
    rounds_.push_back(round);
    return round;
}

void TrainingControl::end_round(std::uint64_t round) {
    std::lock_guard lock(mutex_);
    const auto it = std::find(rounds_.begin(), rounds_.end(), round);
    if (it == rounds_.end()) {
        throw std::invalid_argument("unknown generation round");
    }
    rounds_.erase(it);
    if (rounds_.empty()) {
        idle_since_ = Clock::now();
    }
}

std::optional<TrainingControl::Step> TrainingControl::claim(TrainingMode mode, bool resume, bool fresh_threshold) {
    std::lock_guard lock(mutex_);
    if (!eligible_locked(mode, resume, fresh_threshold)) {
        return {};
    }
    in_step_ = true;
    return Step(*this);
}

TrainingControl::Step::Step(Step && other) noexcept : domain_(std::exchange(other.domain_, nullptr)) {}

TrainingControl::Step::~Step() {
    if (domain_) {
        std::lock_guard lock(domain_->mutex_);
        domain_->in_step_ = false;
    }
}

bool TrainingControl::eligible_locked(TrainingMode mode, bool resume, bool fresh_threshold) const {
    return rounds_.empty() && !in_step_ && (mode != TrainingMode::automatic ||
        Clock::now() - idle_since_ >= (resume || fresh_threshold ? normal_ : low_volume_));
}

bool TrainingControl::eligible(TrainingMode mode, bool resume, bool fresh_threshold) const {
    std::lock_guard lock(mutex_);
    return eligible_locked(mode, resume, fresh_threshold);
}

bool TrainingControl::idle() const {
    std::lock_guard lock(mutex_);
    return rounds_.empty() && !in_step_;
}

bool TrainingControl::publish_if_idle(const std::function<void()> & publish) {
    std::lock_guard lock(mutex_);
    if (!rounds_.empty() || in_step_) {
        return false;
    }
    publish();
    return true;
}

} // namespace ppr
