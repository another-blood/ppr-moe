#include "replay_candidates.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <locale>
#include <stdexcept>

namespace ppr {
namespace {

std::ifstream read_input(const std::filesystem::path & path, std::uintmax_t maximum) {
    if (std::filesystem::file_size(path) > maximum) {
        throw std::invalid_argument("replay candidate input is too large");
    }
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("could not open replay candidates");
    }
    input.imbue(std::locale::classic());
    return input;
}

float read_float(std::istream & input) {
    float value = 0;
    if (!(input >> value) || !std::isfinite(value) || std::abs(value) > 1e6f) {
        throw std::invalid_argument("invalid replay MLP parameter");
    }
    return value;
}

std::vector<float> read_vector(std::istream & input, std::size_t count) {
    std::vector<float> values(count);
    for (auto & value : values) {
        value = read_float(input);
    }
    return values;
}

void check_end(std::istream & input) {
    input >> std::ws;
    if (!input.eof()) {
        throw std::invalid_argument("unexpected trailing replay candidate data");
    }
}

} // namespace

ReplayOracle::ReplayOracle(const std::filesystem::path & path, std::size_t positions, const RouteLayout & layout) {
    auto input = read_input(path, 64 * 1024 * 1024);
    if (positions > 32768) {
        throw std::invalid_argument("oracle replay position limit exceeded");
    }
    routes_.resize(positions);
    for (std::size_t p = 0; p < positions; ++p) {
        for (std::size_t layer = 0; layer < layout.experts.size(); ++layer) {
            std::size_t position, site;
            if (!(input >> position >> site) || position != p || site != layer) {
                throw std::invalid_argument("oracle requires ordered complete replay positions and layers");
            }
            ExpertSet ids;
            for (std::size_t i = 0; i < layout.top_k[layer]; ++i) {
                std::int32_t id;
                if (!(input >> id) || id < 0 || static_cast<std::size_t>(id) >= layout.experts[layer] ||
                        std::find(ids.begin(), ids.end(), id) != ids.end()) {
                    throw std::invalid_argument("invalid oracle expert ID");
                }
                ids.push_back(static_cast<ExpertId>(id));
            }
            routes_[p].push_back(std::move(ids));
        }
    }
    check_end(input);
}

const ExpertSet & ReplayOracle::actual(std::size_t position, std::size_t layer) const {
    return routes_.at(position).at(layer);
}

ReplayMlp::ReplayMlp(const std::filesystem::path & path, const RouteLayout & layout) {
    auto input = read_input(path, 192 * 1024 * 1024);
    std::string format, model;
    std::size_t layers;
    if (!(input >> format >> model >> layers >> experts_ >> top_k_ >> lookback_ >> hidden_) ||
            format != "PPRMLP1" || model != layout.model || layers != layout.experts.size() ||
            experts_ > 128 || top_k_ != 8 || experts_ <= top_k_ || layers > 64 ||
            lookback_ != 8 || hidden_ != 64 ||
            !std::all_of(layout.experts.begin(), layout.experts.end(), [&](auto n) { return n == experts_; }) ||
            !std::all_of(layout.top_k.begin(), layout.top_k.end(), [&](auto n) { return n == top_k_; })) {
        throw std::invalid_argument("replay MLP layout or model identity mismatch");
    }
    layers_.resize(layers);
    for (auto & layer : layers_) {
        layer.residual = read_float(input);
        layer.input = read_vector(input, lookback_ * experts_ * hidden_);
        layer.hidden_bias = read_vector(input, hidden_);
        layer.output = read_vector(input, hidden_ * experts_);
        layer.output_bias = read_vector(input, experts_);
    }
    check_end(input);
}

void ReplayMlp::observe(const RoutePosition & route) {
    if (!history_.empty() && route.position != history_.back().position + 1) {
        history_.clear();
    }
    if (history_.size() == lookback_) {
        history_.pop_front();
    }
    history_.push_back(route);
}

Candidates ReplayMlp::next(std::size_t site) const {
    if (history_.size() < lookback_) {
        return {};
    }
    const auto & layer = layers_.at(site);
    auto hidden = layer.hidden_bias;
    for (std::size_t i = 0; i < lookback_; ++i) {
        const auto & actual = history_[lookback_ - i - 1].sites.at(site);
        if (!actual) {
            return {};
        }
        for (auto expert : *actual) {
            const auto * weights = layer.input.data() + (i * experts_ + expert) * hidden_;
            for (std::size_t j = 0; j < hidden_; ++j) {
                hidden[j] += weights[j];
            }
        }
    }
    auto scores = layer.output_bias;
    for (std::size_t j = 0; j < hidden_; ++j) {
        const auto activation = std::tanh(hidden[j]);
        for (std::size_t expert = 0; expert < experts_; ++expert) {
            scores[expert] += activation * layer.output[j * experts_ + expert];
        }
    }
    const auto & last = *history_.back().sites.at(site);
    std::vector<bool> recent(experts_, false);
    Candidates out;
    for (auto expert : last) {
        recent[expert] = true;
        out.push_back({expert, scores[expert] + layer.residual});
    }
    std::sort(out.begin(), out.end(), [](const auto & a, const auto & b) {
        return a.score == b.score ? a.expert < b.expert : a.score > b.score;
    });
    out.resize(top_k_ - 1);
    Candidate novel{0, -1e30f};
    for (std::size_t expert = 0; expert < experts_; ++expert) {
        if (!recent[expert] && scores[expert] > novel.score) {
            novel = {static_cast<ExpertId>(expert), scores[expert]};
        }
    }
    out.push_back(novel);
    return out;
}

} // namespace ppr
