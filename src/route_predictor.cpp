#include "ppr/route_predictor.hpp"

#include <algorithm>
#include <stdexcept>

namespace ppr {
namespace {

std::size_t matches(const ExpertSet & ids, const Candidates & candidates) {
    return std::count_if(candidates.begin(), candidates.end(), [&](const auto & candidate) {
        return std::binary_search(ids.begin(), ids.end(), candidate.expert);
    });
}

} // namespace

RoutePredictor::RoutePredictor(RouteLayout layout, PredictorRecipe recipe, std::shared_ptr<const TinyGru> active)
    : recipe_(recipe), history_(layout, recipe.history), traditional_(layout), active_(std::move(active)),
      sites_(layout.experts.size()), pending_(layout.experts.size()) {
    const auto maximum = *std::max_element(layout.experts.begin(), layout.experts.end());
    if (!recipe_.candidates || recipe_.candidates > maximum || recipe_.additions > maximum ||
        recipe_.memory_budget < 8 * 1024 * 1024 ||
        (active_ && !(active_->spec().routes == layout))) {
        throw std::invalid_argument("invalid route predictor recipe or artifact mapping");
    }
    std::size_t estimated = traditional_.memory_bytes();
    for (std::size_t i = 0; i < layout.experts.size(); ++i) {
        estimated += 2 * layout.experts[i] * 16 * sizeof(Candidate);
        estimated += recipe_.history * (sizeof(std::optional<ExpertSet>) + layout.top_k[i] * sizeof(ExpertId));
        estimated += sizeof(Site) + sizeof(SitePrediction) + 3 * layout.experts[i] * sizeof(Candidate);
    }
    if (active_) {
        estimated += active_->weights().size() * sizeof(float);
        estimated += (layout.experts.size() + 12) * active_->spec().hidden * sizeof(float);
    }
    if (estimated > recipe_.memory_budget) {
        throw std::invalid_argument("predictor exceeds declared runtime memory bound");
    }
    reset();
}

Candidates RoutePredictor::spatial(std::size_t source, std::size_t target, const ExpertSet & actual) const {
    return traditional_.spatial(source, target, actual, recipe_.additions);
}

void RoutePredictor::reset() {
    traditional_.reset();
    for (auto & site : sites_) {
        site.hidden.clear();
        site.shadow = ShadowState();
        site.observations = 0;
        if (active_) {
            site.hidden = active_->zero();
        }
    }
    std::fill(pending_.begin(), pending_.end(), SitePrediction{});
    metrics_.shadow_sites = 0;
}

bool RoutePredictor::commit(RoutePosition route) {
    const auto revision = history_.revision();
    if (!history_.commit(std::move(route))) {
        return false;
    }
    if (revision != history_.revision()) {
        reset();
    }
    observe(history_.tail().back(), true);
    return true;
}

void RoutePredictor::fork(std::uint64_t position) {
    history_.fork(position);
    // Learned spatial counts only came from the discarded revision. Rebuild
    // from the retained prefix without settling old comparisons a second time.
    traditional_ = TraditionalPredictor(history_.layout());
    reset();
    for (const auto & route : history_.tail()) {
        observe(route, false);
    }
}

void RoutePredictor::observe(const RoutePosition & route, bool score) {
    traditional_.update(route);
    metrics_.shadow_sites = 0;
    for (std::size_t site = 0; site < sites_.size(); ++site) {
        auto & state = sites_[site];
        auto & prediction = pending_[site];
        if (!route.sites[site]) {
            state.observations = 0;
            state.shadow.gap();
            if (active_) {
                state.hidden = active_->zero();
            }
            prediction = {};
            continue;
        }
        const auto & actual = *route.sites[site];
        if (score && !prediction.temporal.empty()) {
            if (!prediction.neural.empty()) {
                state.shadow.settle(actual, prediction.neural, prediction.temporal);
            }
            ++metrics_.comparisons;
            metrics_.temporal_hits += matches(actual, prediction.temporal);
            metrics_.neural_hits += matches(actual, prediction.neural);
            metrics_.combined_hits += matches(actual, prediction.combined);
        }
        prediction = {};
        prediction.temporal = traditional_.temporal(site, recipe_.candidates);
        prediction.combined = prediction.temporal;
        if (!active_) {
            continue;
        }
        try {
            state.hidden = active_->advance(site, actual, state.hidden);
            state.observations = std::min(recipe_.history, state.observations + 1);
            if (state.observations == recipe_.history && route.phase == RoutePhase::decode) {
                prediction.neural = active_->predict(site, 0, actual, state.hidden, recipe_.candidates);
                prediction.neural_participating = state.shadow.participating();
                if (prediction.neural_participating) {
                    prediction.combined = combine_candidates(prediction.neural, prediction.temporal,
                        recipe_.candidates + recipe_.additions, recipe_.additions,
                        recipe_.supplement_threshold, recipe_.supplement_support);
                }
            }
        } catch (const std::runtime_error &) {
            state.observations = 0;
            state.hidden = active_->zero();
            state.shadow.gap();
            prediction.neural.clear();
            prediction.neural_participating = false;
        }
        metrics_.shadow_sites += !state.shadow.participating();
    }
}

} // namespace ppr
