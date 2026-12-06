#pragma once

#include "ppr/prediction.hpp"

#include <filesystem>
#include <memory>
#include <string_view>

namespace ppr {

struct GruSpec {
    RouteLayout routes;
    std::size_t embedding = 16;
    std::size_t hidden = 32;
    std::size_t horizon = 3;

    std::size_t parameters() const;
    bool operator==(const GruSpec & other) const;
};

struct GruTensor {
    const char * name;
    std::vector<std::size_t> shape;
    std::size_t offset;
    std::size_t count;
};

struct GruExample {
    std::size_t site;
    std::vector<ExpertSet> warmup;
    std::vector<ExpertSet> input;
    // One optional actual expert set per input position and horizon.
    std::vector<std::vector<std::optional<ExpertSet>>> targets;
};

struct GruGradient {
    double loss = 0;
    std::size_t targets = 0;
    std::vector<float> values;
};

class TinyGru {
public:
    TinyGru(GruSpec spec, std::uint64_t seed);
    TinyGru(GruSpec spec, std::vector<float> weights);

    const GruSpec & spec() const { return spec_; }
    const std::vector<float> & weights() const { return weights_; }
    const std::vector<GruTensor> & tensors() const { return tensors_; }

    std::vector<float> zero() const;
    std::vector<float> advance(std::size_t site, ExpertSet ids, const std::vector<float> & previous) const;
    std::vector<float> logits(std::size_t site, std::size_t horizon, ExpertSet ids,
                              const std::vector<float> & state) const;
    Candidates predict(std::size_t site, std::size_t horizon, const ExpertSet & ids,
                       const std::vector<float> & state, std::size_t count) const;
    GruGradient gradient(const std::vector<GruExample> & examples) const;
    bool sgd(const GruGradient & gradient, float learning_rate);

    void save(const std::filesystem::path & path) const;
    static TinyGru load(const std::filesystem::path & path, const GruSpec & expected);
    std::string identity() const;

private:
    struct Cell;
    Cell cell(std::size_t site, ExpertSet ids, const std::vector<float> & previous) const;
    std::vector<float> embed(std::size_t site, const ExpertSet & ids) const;
    std::vector<float> projection(const std::vector<float> & x, const std::vector<float> & h) const;
    std::vector<float> query(std::size_t horizon, const std::vector<float> & u) const;
    std::vector<float> scores(std::size_t site, const std::vector<float> & query) const;
    void backward_head(std::size_t site, std::size_t horizon, const ExpertSet & target,
                       const Cell & cell, double factor, double & loss, std::vector<float> & du,
                       std::vector<float> & dw) const;
    void backward_cell(std::size_t site, const Cell & cell, const std::vector<float> & du,
                       std::vector<float> & dh, std::vector<float> & dw) const;

    GruSpec spec_;
    std::vector<std::size_t> offsets_;
    std::vector<GruTensor> tensors_;
    std::vector<float> weights_;
};

} // namespace ppr
