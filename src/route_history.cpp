#include "ppr/route_history.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ppr {

void RouteLayout::validate() const {
    if (model.empty() || model.size() > 256 || experts.empty() || experts.size() > 1024 ||
        experts.size() != top_k.size()) {
        throw std::invalid_argument("invalid model and route layout");
    }
    for (std::size_t site = 0; site < experts.size(); ++site) {
        if (experts[site] > 1024 || !top_k[site] || top_k[site] > experts[site]) {
            throw std::invalid_argument("invalid expert count or Top-K");
        }
    }
}

bool RouteLayout::operator==(const RouteLayout & other) const {
    return model == other.model && experts == other.experts && top_k == other.top_k;
}

void canonicalize(ExpertSet & ids, std::size_t experts, std::size_t top_k) {
    if (ids.empty() || ids.size() > top_k) {
        throw std::invalid_argument("invalid actual expert set size");
    }
    std::sort(ids.begin(), ids.end());
    if (ids.front() < 0 || static_cast<std::size_t>(ids.back()) >= experts ||
        std::adjacent_find(ids.begin(), ids.end()) != ids.end()) {
        throw std::invalid_argument("invalid or duplicate actual expert ID");
    }
}

RouteHistory::RouteHistory(RouteLayout layout, std::size_t retained)
    : layout_(std::move(layout)), retained_(retained) {
    layout_.validate();
    if (!retained_ || retained_ > 1024) {
        throw std::invalid_argument("invalid route history bound");
    }
    tail_.reserve(retained_);
}

bool RouteHistory::commit(RoutePosition route) {
    if (started_ && route.position < next_position_) {
        return false;
    }
    if (route.sites.size() != layout_.experts.size() || route.position == UINT64_MAX ||
        (route.phase != RoutePhase::prefill && route.phase != RoutePhase::decode)) {
        throw std::invalid_argument("invalid committed route");
    }
    for (std::size_t site = 0; site < route.sites.size(); ++site) {
        if (route.sites[site]) {
            canonicalize(*route.sites[site], layout_.experts[site], layout_.top_k[site]);
        }
    }
    if (started_ && route.position > next_position_) {
        tail_.clear();
        ++revision_;
    }
    if (tail_.size() == retained_) {
        tail_.erase(tail_.begin());
    }
    tail_.push_back(std::move(route));
    next_position_ = tail_.back().position + 1;
    started_ = true;
    return true;
}

void RouteHistory::fork(std::uint64_t next_position) {
    const auto first = std::lower_bound(tail_.begin(), tail_.end(), next_position,
                                        [](const auto & route, auto position) { return route.position < position; });
    tail_.erase(first, tail_.end());
    if (!tail_.empty() && tail_.back().position + 1 != next_position) {
        tail_.clear();
    }
    next_position_ = next_position;
    started_ = true;
    ++revision_;
}

} // namespace ppr
