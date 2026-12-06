#include "ppr/prediction.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace ppr {
namespace {

void rank(Candidates & candidates, std::size_t count) {
    const auto order = [](const Candidate & a, const Candidate & b) {
        return a.score == b.score ? a.expert < b.expert : a.score > b.score;
    };
    if (count < candidates.size()) {
        std::partial_sort(candidates.begin(), candidates.begin() + count, candidates.end(), order);
        candidates.resize(count);
    } else {
        std::sort(candidates.begin(), candidates.end(), order);
    }
}

std::uint32_t increment(std::uint32_t value) {
    return value == UINT32_MAX ? value : value + 1;
}

std::size_t hits(const ExpertSet & actual, const Candidates & candidates) {
    return std::count_if(actual.begin(), actual.end(), [&](const auto id) {
        return std::any_of(candidates.begin(), candidates.end(), [id](const auto & c) { return c.expert == id; });
    });
}

} // namespace

TraditionalPredictor::TraditionalPredictor(RouteLayout layout, TraditionalRecipe recipe)
    : layout_(std::move(layout)), recipe_(recipe) {
    layout_.validate();
    if (!std::isfinite(recipe_.history_reference) || recipe_.history_reference < 1 ||
        !std::isfinite(recipe_.spatial_prior) || recipe_.spatial_prior <= 0 ||
        recipe_.spatial_distance > 8 || recipe_.spatial_width > 64) {
        throw std::invalid_argument("invalid traditional recipe");
    }
    sites_.resize(layout_.experts.size());
    for (std::size_t site = 0; site < sites_.size(); ++site) {
        auto & state = sites_[site];
        state.heat.resize(layout_.experts[site]);
        const auto distance = std::min(recipe_.spatial_distance, sites_.size() - site - 1);
        state.edges.resize(distance);
        for (auto & edge : state.edges) {
            edge.resize(layout_.experts[site]);
        }
    }
}

void TraditionalPredictor::reset() {
    last_position_.reset();
    for (auto & state : sites_) {
        std::fill(state.heat.begin(), state.heat.end(), 0);
        state.last.clear();
        state.observations = 0;
    }
}

void TraditionalPredictor::update(const RoutePosition & route) {
    if (route.sites.size() != sites_.size() || route.position == UINT64_MAX) {
        throw std::invalid_argument("unexpected traditional predictor route");
    }
    if (last_position_ && route.position <= *last_position_) {
        return;
    }
    auto actual = route.sites;
    for (std::size_t site = 0; site < actual.size(); ++site) {
        if (actual[site]) {
            canonicalize(*actual[site], layout_.experts[site], layout_.top_k[site]);
        }
    }
    if (last_position_ && route.position != *last_position_ + 1) {
        reset();
    }
    last_position_ = route.position;
    const float beta = 2 / (recipe_.history_reference + 1);
    for (std::size_t site = 0; site < actual.size(); ++site) {
        auto & state = sites_[site];
        if (!actual[site]) {
            std::fill(state.heat.begin(), state.heat.end(), 0);
            state.last.clear();
            state.observations = 0;
            continue;
        }
        state.last = *actual[site];
        state.observations = increment(state.observations);
        for (float & h : state.heat) {
            h *= 1 - beta;
        }
        for (const auto id : state.last) {
            state.heat[id] += beta;
        }
        for (std::size_t distance = 0; distance < state.edges.size(); ++distance) {
            const auto & target = actual[site + distance + 1];
            if (!target || !recipe_.spatial_width) {
                continue;
            }
            for (const auto source_id : state.last) {
                auto & row = state.edges[distance][source_id];
                row.seen = increment(row.seen);
                for (const auto target_id : *target) {
                    auto it = std::find_if(row.retained.begin(), row.retained.end(),
                                           [target_id](const auto & c) { return c.expert == target_id; });
                    if (it != row.retained.end()) {
                        it->support = increment(it->support);
                    } else if (row.retained.size() < recipe_.spatial_width) {
                        row.retained.push_back({target_id, 0, 1});
                    } else {
                        // Bounded Misra-Gries counts are conservative lower estimates.
                        for (auto & candidate : row.retained) {
                            --candidate.support;
                        }
                        row.retained.erase(std::remove_if(row.retained.begin(), row.retained.end(),
                            [](const auto & candidate) { return !candidate.support; }), row.retained.end());
                    }
                }
            }
        }
    }
}

Candidates TraditionalPredictor::temporal(std::size_t site, std::size_t count, std::size_t horizon) const {
    const auto & state = sites_.at(site);
    if (!state.observations || !horizon) {
        return {};
    }
    const float prior = static_cast<float>(layout_.top_k[site]) / state.heat.size();
    const float decay = 1.0f / horizon;
    Candidates candidates;
    candidates.reserve(state.heat.size());
    for (std::size_t id = 0; id < state.heat.size(); ++id) {
        const bool recent = std::binary_search(state.last.begin(), state.last.end(), static_cast<ExpertId>(id));
        const float score = prior + decay * (0.20f * prior + 0.35f * recent + 0.45f * state.heat[id] - prior);
        candidates.push_back({static_cast<ExpertId>(id), score, state.observations});
    }
    rank(candidates, count);
    return candidates;
}

Candidates TraditionalPredictor::spatial(std::size_t source, std::size_t target,
                                         const ExpertSet & observed, std::size_t count) const {
    const auto & edges = sites_.at(source).edges;
    if (target <= source || target - source > edges.size() || observed.empty()) {
        return {};
    }
    auto actual = observed;
    canonicalize(actual, layout_.experts[source], layout_.top_k[source]);
    std::vector<float> scores(layout_.experts[target]);
    std::vector<std::uint32_t> support(scores.size());
    const auto & edge = edges[target - source - 1];
    const float prior = static_cast<float>(layout_.top_k[target]) / scores.size();
    for (const auto id : actual) {
        const auto & row = edge[id];
        const float denom = row.seen + recipe_.spatial_prior;
        const float reliability = static_cast<float>(row.seen) / denom;
        for (const auto & c : row.retained) {
            const float conditional = (c.support + recipe_.spatial_prior * prior) / denom;
            scores[c.expert] += reliability * (conditional - prior) / (target - source);
            support[c.expert] = std::max(support[c.expert], c.support);
        }
    }
    Candidates candidates;
    for (std::size_t id = 0; id < scores.size(); ++id) {
        if (support[id] && scores[id] > 0) {
            candidates.push_back({static_cast<ExpertId>(id), prior + scores[id] / actual.size(), support[id]});
        }
    }
    rank(candidates, count);
    return candidates;
}

std::size_t TraditionalPredictor::memory_bytes() const {
    std::size_t bytes = sizeof(*this) + sites_.capacity() * sizeof(Site);
    for (const auto & state : sites_) {
        bytes += state.heat.capacity() * sizeof(float) + state.last.capacity() * sizeof(ExpertId);
        bytes += state.edges.capacity() * sizeof(std::vector<EdgeRow>);
        for (const auto & edge : state.edges) {
            bytes += edge.capacity() * sizeof(EdgeRow);
            for (const auto & row : edge) {
                bytes += row.retained.capacity() * sizeof(Candidate);
            }
        }
    }
    return bytes;
}

Candidates combine_candidates(const Candidates & neural, const Candidates & traditional,
                              std::size_t total, std::size_t additions,
                              float threshold, std::uint32_t min_support) {
    if (neural.size() > total || !std::isfinite(threshold)) {
        throw std::invalid_argument("neural candidates exceed the combination recipe");
    }
    Candidates combined;
    combined.reserve(neural.size() + std::min({total - neural.size(), additions, traditional.size()}));
    const auto contains = [&](ExpertId id) {
        return std::any_of(combined.begin(), combined.end(), [id](const auto & c) { return c.expert == id; });
    };
    for (const auto & candidate : neural) {
        if (candidate.expert < 0 || !std::isfinite(candidate.score) || contains(candidate.expert)) {
            throw std::invalid_argument("invalid neural candidate");
        }
        combined.push_back(candidate);
    }
    auto eligible = traditional;
    eligible.erase(std::remove_if(eligible.begin(), eligible.end(), [&](const auto & candidate) {
        return candidate.expert < 0 || !std::isfinite(candidate.score) ||
               candidate.score <= threshold || candidate.support < min_support;
    }), eligible.end());
    rank(eligible, eligible.size());
    for (const auto & candidate : eligible) {
        if (combined.size() == total || combined.size() - neural.size() == additions) {
            break;
        }
        if (!contains(candidate.expert)) {
            combined.push_back(candidate);
        }
    }
    return combined;
}

bool PlacementScope::operator<(const PlacementScope & other) const {
    return std::tie(stream, history, target, site, source) <
           std::tie(other.stream, other.history, other.target, other.site, other.source);
}

PlacementQueue::PlacementQueue(std::size_t max_scopes, std::size_t max_per_scope, PlacementOrder order)
    : max_scopes_(max_scopes), max_per_scope_(max_per_scope), order_(order) {
    if (!max_scopes_ || !max_per_scope_ || max_scopes_ > 16384 || max_per_scope_ > 1024) {
        throw std::invalid_argument("invalid placement queue bounds");
    }
}

bool PlacementQueue::replace(PlacementScope scope, std::uint64_t revision, std::vector<PlacementIntent> intents) {
    const auto cutoff = cutoffs_.find(scope.stream);
    if (cutoff != cutoffs_.end() &&
            (scope.history != cutoff->second.first || scope.target < cutoff->second.second)) {
        return false;
    }
    const auto old = scopes_.find(scope);
    if (old != scopes_.end() && revision <= old->second.revision) {
        return revision == old->second.revision;
    }
    if (intents.size() > max_per_scope_ || (old == scopes_.end() && scopes_.size() == max_scopes_)) {
        return false;
    }
    ExpertSet seen;
    for (const auto & intent : intents) {
        if (intent.expert < 0 || !std::isfinite(intent.confidence) ||
            std::find(seen.begin(), seen.end(), intent.expert) != seen.end()) {
            return false;
        }
        seen.push_back(intent.expert);
    }
    const auto tick = old == scopes_.end() ? ++tick_ : old->second.tick;
    scopes_.insert_or_assign(scope, Batch{revision, tick, std::move(intents)});
    emitted_.erase(scope);
    dirty_ = true;
    return true;
}

void PlacementQueue::expire(std::uint64_t stream, std::uint64_t history, std::uint64_t before_target) {
    const auto previous = cutoffs_.find(stream);
    if (previous != cutoffs_.end() && (history < previous->second.first ||
        (history == previous->second.first && before_target < previous->second.second))) {
        return;
    }
    if (previous == cutoffs_.end() && cutoffs_.size() == max_scopes_) {
        throw std::runtime_error("placement stream cutoff capacity exhausted");
    }
    cutoffs_.insert_or_assign(stream, std::make_pair(history, before_target));
    for (auto it = scopes_.begin(); it != scopes_.end();) {
        if (it->first.stream == stream && (it->first.history != history || it->first.target < before_target)) {
            emitted_.erase(it->first);
            it = scopes_.erase(it);
            dirty_ = true;
        } else {
            ++it;
        }
    }
}

void PlacementQueue::withdraw(std::uint64_t stream, std::uint64_t history, CandidateSource source) {
    for (auto & entry : scopes_) {
        if (entry.first.stream == stream && entry.first.history == history && entry.first.source == source) {
            entry.second.intents.clear(); // Keep the watermark so an old revision cannot return.
            dirty_ = true;
        }
    }
}

std::optional<PlacementItem> PlacementQueue::next(Capacity capacity) {
    if (capacity != Capacity::sufficient) {
        return std::nullopt;
    }
    if (dirty_) {
        ordered_.clear();
        for (const auto & [scope, batch] : scopes_) {
            for (const auto & intent : batch.intents) {
                const auto sent = emitted_.find(scope);
                if (sent == emitted_.end() || sent->second.first != batch.revision ||
                    std::find(sent->second.second.begin(), sent->second.second.end(), intent.expert) == sent->second.second.end()) {
                    ordered_.push_back({scope, batch.revision, intent, batch.tick});
                }
            }
        }
        std::sort(ordered_.begin(), ordered_.end(), [&](const auto & a, const auto & b) {
            if (order_ == PlacementOrder::confidence && a.intent.confidence != b.intent.confidence) {
                return a.intent.confidence > b.intent.confidence;
            }
            if (order_ == PlacementOrder::tick && a.tick != b.tick) {
                return a.tick < b.tick;
            }
            if (order_ == PlacementOrder::confirmed && a.intent.confirmed != b.intent.confirmed) {
                return a.intent.confirmed;
            }
            return std::tie(a.intent.urgency, a.scope, a.intent.expert) <
                   std::tie(b.intent.urgency, b.scope, b.intent.expert);
        });
        cursor_ = 0;
        ++sorts_;
        dirty_ = false;
    }
    if (cursor_ == ordered_.size()) {
        return std::nullopt;
    }
    const auto item = ordered_[cursor_++];
    auto & sent = emitted_[item.scope];
    sent.first = item.revision;
    sent.second.push_back(item.intent.expert);
    return item;
}

bool PlacementQueue::valid(const PlacementItem & item) const {
    const auto it = scopes_.find(item.scope);
    return it != scopes_.end() && it->second.revision == item.revision &&
           std::any_of(it->second.intents.begin(), it->second.intents.end(),
               [&](const auto & intent) { return intent.expert == item.intent.expert; });
}

ShadowState::ShadowState(ShadowRecipe recipe) : recipe_(recipe) {
    if (!recipe_.misses || !recipe_.recoveries || !(recipe_.minimum_recall > 0 && recipe_.minimum_recall <= 1)) {
        throw std::invalid_argument("invalid shadow recipe");
    }
}

void ShadowState::settle(const ExpertSet & actual, const Candidates & neural, const Candidates & traditional) {
    if (actual.empty() || neural.empty() || neural.size() != traditional.size()) {
        gap();
        return;
    }
    const auto n = hits(actual, neural);
    const auto t = hits(actual, traditional);
    if (!shadow_) {
        streak_ = n ? 0 : streak_ + 1;
        if (streak_ == recipe_.misses) {
            shadow_ = true;
            streak_ = 0;
            ++generation_;
        }
        return;
    }
    const bool qualified = n >= t && static_cast<float>(n) / actual.size() >= recipe_.minimum_recall;
    streak_ = qualified ? streak_ + 1 : 0;
    if (streak_ == recipe_.recoveries) {
        shadow_ = false;
        streak_ = 0;
        ++generation_;
    }
}

void ShadowState::gap() { streak_ = 0; }

} // namespace ppr
