#pragma once

#include "ppr/prediction.hpp"

#include <deque>
#include <filesystem>

namespace ppr {

class ReplayOracle {
public:
    ReplayOracle(const std::filesystem::path & path, std::size_t positions, const RouteLayout & layout);
    const ExpertSet & actual(std::size_t position, std::size_t layer) const;

private:
    std::vector<std::vector<ExpertSet>> routes_;
};

class ReplayMlp {
public:
    ReplayMlp(const std::filesystem::path & path, const RouteLayout & layout);
    void observe(const RoutePosition & route);
    // Recent candidates in score order, followed by one candidate outside the last set.
    Candidates next(std::size_t layer) const;

private:
    struct Layer {
        std::vector<float> input, hidden_bias, output, output_bias;
        float residual = 0;
    };

    std::vector<Layer> layers_;
    std::deque<RoutePosition> history_;
    std::size_t experts_ = 0, top_k_ = 0, lookback_ = 0, hidden_ = 0;
};

} // namespace ppr
