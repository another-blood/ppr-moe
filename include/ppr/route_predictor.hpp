#pragma once

#include "ppr/tiny_gru.hpp"

namespace ppr {

struct PredictorRecipe {
    std::size_t candidates = 8;
    std::size_t additions = 2;
    std::size_t history = 8;
    std::size_t memory_budget = 32 * 1024 * 1024;
    float supplement_threshold = 0.45f;
    std::uint32_t supplement_support = 4;
};

struct SitePrediction {
    Candidates temporal, neural, combined;
    bool neural_participating = false;
};

struct PredictionMetrics {
    std::uint64_t comparisons = 0;
    std::uint64_t temporal_hits = 0;
    std::uint64_t neural_hits = 0;
    std::uint64_t combined_hits = 0;
    std::uint64_t shadow_sites = 0;
};

class RoutePredictor {
public:
    RoutePredictor(RouteLayout layout, PredictorRecipe recipe, std::shared_ptr<const TinyGru> active = {});
    bool commit(RoutePosition route);
    void fork(std::uint64_t position);
    const std::vector<SitePrediction> & next() const { return pending_; }
    Candidates spatial(std::size_t source, std::size_t target, const ExpertSet & actual) const;
    PredictionMetrics metrics() const { return metrics_; }

private:
    struct Site {
        std::vector<float> hidden;
        ShadowState shadow;
        std::size_t observations = 0;
    };

    void reset();
    void observe(const RoutePosition & route, bool score);

    PredictorRecipe recipe_;
    RouteHistory history_;
    TraditionalPredictor traditional_;
    std::shared_ptr<const TinyGru> active_;
    std::vector<Site> sites_;
    std::vector<SitePrediction> pending_;
    PredictionMetrics metrics_;
};

} // namespace ppr
