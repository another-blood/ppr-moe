#pragma once

#include "ppr/route_history.hpp"

#include <array>
#include <map>
#include <optional>
#include <vector>

namespace ppr {

struct Candidate {
    ExpertId expert;
    float score;
    std::uint32_t support = 0;
};

using Candidates = std::vector<Candidate>;

struct TraditionalRecipe {
    float history_reference = 16;
    float spatial_prior = 8;
    std::size_t spatial_width = 8;
    std::size_t spatial_distance = 2;
};

class TraditionalPredictor {
public:
    TraditionalPredictor(RouteLayout layout, TraditionalRecipe recipe = {});
    void update(const RoutePosition & route);
    void reset();
    Candidates temporal(std::size_t site, std::size_t count, std::size_t horizon = 1) const;
    Candidates spatial(std::size_t source_site, std::size_t target_site,
                       const ExpertSet & actual, std::size_t count) const;
    std::size_t memory_bytes() const;

private:
    struct EdgeRow {
        std::uint32_t seen = 0;
        Candidates retained;
    };

    struct Site {
        std::vector<float> heat;
        ExpertSet last;
        std::uint32_t observations = 0;
        std::vector<std::vector<EdgeRow>> edges;
    };

    RouteLayout layout_;
    TraditionalRecipe recipe_;
    std::vector<Site> sites_;
    std::optional<std::uint64_t> last_position_;
};

Candidates combine_candidates(const Candidates & neural, const Candidates & traditional,
                              std::size_t total, std::size_t additions,
                              float threshold, std::uint32_t min_support);

enum class Capacity { sufficient, future_insufficient, current_insufficient };
enum class PlacementOrder { urgency, confidence, tick, confirmed };
enum class CandidateSource { temporal, spatial, neural };

struct PlacementScope {
    std::uint64_t stream, history, target;
    std::size_t site;
    CandidateSource source;
    bool operator<(const PlacementScope & other) const;
};

struct PlacementIntent {
    ExpertId expert;
    float confidence;
    std::uint32_t urgency;
    bool confirmed;
};

struct PlacementItem {
    PlacementScope scope;
    std::uint64_t revision;
    PlacementIntent intent;
    std::uint64_t tick;
};

class PlacementQueue {
public:
    PlacementQueue(std::size_t max_scopes, std::size_t max_per_scope,
                   PlacementOrder order = PlacementOrder::urgency);
    bool replace(PlacementScope scope, std::uint64_t revision, std::vector<PlacementIntent> intents);
    void expire(std::uint64_t stream, std::uint64_t history, std::uint64_t before_target);
    void withdraw(std::uint64_t stream, std::uint64_t history, CandidateSource source);
    std::optional<PlacementItem> next(Capacity capacity);
    bool valid(const PlacementItem & item) const;
    std::size_t sorts() const { return sorts_; }

private:
    struct Batch {
        std::uint64_t revision;
        std::uint64_t tick;
        std::vector<PlacementIntent> intents;
    };
    std::size_t max_scopes_, max_per_scope_;
    PlacementOrder order_;
    std::uint64_t tick_ = 0;
    std::size_t sorts_ = 0;
    bool dirty_ = false;
    std::map<PlacementScope, Batch> scopes_;
    std::vector<PlacementItem> ordered_;
    std::size_t cursor_ = 0;
    std::map<PlacementScope, std::pair<std::uint64_t, ExpertSet>> emitted_;
    std::map<std::uint64_t, std::pair<std::uint64_t, std::uint64_t>> cutoffs_;
};

struct ShadowRecipe {
    std::size_t misses = 8;
    std::size_t recoveries = 16;
    float minimum_recall = 0.25f;
};

class ShadowState {
public:
    explicit ShadowState(ShadowRecipe recipe = {});
    void settle(const ExpertSet & actual, const Candidates & neural, const Candidates & traditional);
    void gap();
    bool participating() const { return !shadow_; }
    std::uint64_t generation() const { return generation_; }

private:
    ShadowRecipe recipe_;
    std::size_t streak_ = 0;
    std::uint64_t generation_ = 0;
    bool shadow_ = false;
};

} // namespace ppr
