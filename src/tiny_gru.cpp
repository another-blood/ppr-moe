#include "ppr/tiny_gru.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace ppr {
namespace {

enum Tensor { embedding, bias, input_weight, state_weight, input_bias, state_bias, skip, head, head_bias };

std::vector<GruTensor> layout(const GruSpec & spec) {
    spec.routes.validate();
    const auto d = spec.embedding, q = spec.hidden, k = spec.horizon;
    if (!d || d > 128 || !q || q > 256 || !k || k > 16) {
        throw std::invalid_argument("unsupported Tiny-GRU dimensions");
    }
    const auto n = std::accumulate(spec.routes.experts.begin(), spec.routes.experts.end(), std::size_t{0});
    std::vector<GruTensor> tensors;
    std::size_t offset = 0;
    const auto add = [&](const char * name, std::vector<std::size_t> shape) {
        const auto count = std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>{});
        if (count > 8 * 1024 * 1024 - offset) {
            throw std::invalid_argument("Tiny-GRU parameter limit exceeded");
        }
        tensors.push_back({name, std::move(shape), offset, count});
        offset += count;
    };
    add("expert_embedding", {n, d});
    add("expert_bias", {n});
    add("gru.weight_ih", {3 * q, d});
    add("gru.weight_hh", {3 * q, q});
    add("gru.bias_ih", {3 * q});
    add("gru.bias_hh", {3 * q});
    add("skip.weight", {q, d});
    add("head.weight", {k, d, q});
    add("head.bias", {k, d});
    return tensors;
}

float sigmoid(float x) {
    if (x >= 0) {
        return 1.0f / (1.0f + std::exp(-x));
    }
    const auto e = std::exp(x);
    return e / (1.0f + e);
}

float dot(const float * weight, const std::vector<float> & input) {
    return std::inner_product(input.begin(), input.end(), weight, 0.0f);
}

void transpose_add(const float * weight, float value, std::vector<float> & into) {
    for (std::size_t i = 0; i < into.size(); ++i) {
        into[i] += weight[i] * value;
    }
}

bool finite(const std::vector<float> & values) {
    return std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); });
}

} // namespace

std::size_t GruSpec::parameters() const {
    const auto tensors = layout(*this);
    return tensors.back().offset + tensors.back().count;
}

bool GruSpec::operator==(const GruSpec & other) const {
    return routes == other.routes && embedding == other.embedding && hidden == other.hidden &&
           horizon == other.horizon;
}

struct TinyGru::Cell {
    ExpertSet ids;
    std::vector<float> x, previous, r, z, n, nh, h, u;
};

TinyGru::TinyGru(GruSpec spec, std::vector<float> weights)
    : spec_(std::move(spec)), tensors_(layout(spec_)), weights_(std::move(weights)) {
    if (weights_.size() != tensors_.back().offset + tensors_.back().count || !finite(weights_)) {
        throw std::invalid_argument("invalid Tiny-GRU weights");
    }
    offsets_.reserve(spec_.routes.experts.size() + 1);
    offsets_.push_back(0);
    for (const auto count : spec_.routes.experts) {
        offsets_.push_back(offsets_.back() + count);
    }
}

TinyGru::TinyGru(GruSpec spec, std::uint64_t seed)
    : TinyGru(spec, std::vector<float>(spec.parameters(), 0.0f)) {
    // SplitMix64 plus a fixed 24-bit conversion, independent of stdlib distributions.
    for (const auto index : {embedding, input_weight, state_weight, skip, head}) {
        const auto & tensor = tensors_[index];
        const float scale = 1 / std::sqrt(static_cast<float>(tensor.shape.back()));
        for (std::size_t i = 0; i < tensor.count; ++i) {
            auto word = (seed += 0x9e3779b97f4a7c15ULL);
            word = (word ^ (word >> 30)) * 0xbf58476d1ce4e5b9ULL;
            word = (word ^ (word >> 27)) * 0x94d049bb133111ebULL;
            word ^= word >> 31;
            weights_[tensor.offset + i] = (static_cast<float>(word >> 40) / 8388608.0f - 1.0f) * scale;
        }
    }
}

std::vector<float> TinyGru::zero() const { return std::vector<float>(spec_.hidden); }

std::vector<float> TinyGru::embed(std::size_t site, const ExpertSet & ids) const {
    std::vector<float> x(spec_.embedding);
    for (const auto id : ids) {
        const auto base = (offsets_[site] + id) * spec_.embedding;
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] += weights_[base + i];
        }
    }
    for (auto & value : x) {
        value /= ids.size();
    }
    return x;
}

std::vector<float> TinyGru::projection(const std::vector<float> & x, const std::vector<float> & h) const {
    auto u = h;
    const auto * w = weights_.data() + tensors_[skip].offset;
    for (std::size_t j = 0; j < u.size(); ++j) {
        u[j] += dot(w + j * x.size(), x);
    }
    return u;
}

TinyGru::Cell TinyGru::cell(std::size_t site, ExpertSet ids, const std::vector<float> & previous) const {
    canonicalize(ids, spec_.routes.experts.at(site), spec_.routes.top_k[site]);
    const auto d = spec_.embedding, q = spec_.hidden;
    if (previous.size() != q || !finite(previous)) {
        throw std::invalid_argument("invalid previous Tiny-GRU state");
    }
    Cell c{std::move(ids), {}, previous, zero(), zero(), zero(), zero(), zero(), {}};
    c.x = embed(site, c.ids);
    const auto * wi = weights_.data() + tensors_[input_weight].offset;
    const auto * wh = weights_.data() + tensors_[state_weight].offset;
    const auto * bi = weights_.data() + tensors_[input_bias].offset;
    const auto * bh = weights_.data() + tensors_[state_bias].offset;
    for (std::size_t j = 0; j < q; ++j) {
        const auto ig = [&](std::size_t row) { return dot(wi + row * d, c.x) + bi[row]; };
        const auto hg = [&](std::size_t row) { return dot(wh + row * q, previous) + bh[row]; };
        c.r[j] = sigmoid(ig(j) + hg(j));
        c.z[j] = sigmoid(ig(q + j) + hg(q + j));
        c.nh[j] = hg(2 * q + j);
        c.n[j] = std::tanh(ig(2 * q + j) + c.r[j] * c.nh[j]);
        c.h[j] = (1 - c.z[j]) * c.n[j] + c.z[j] * previous[j];
    }
    c.u = projection(c.x, c.h);
    if (!finite(c.h) || !finite(c.u)) {
        throw std::runtime_error("nonfinite Tiny-GRU state");
    }
    return c;
}

std::vector<float> TinyGru::advance(std::size_t site, ExpertSet ids, const std::vector<float> & previous) const {
    return cell(site, std::move(ids), previous).h;
}

std::vector<float> TinyGru::query(std::size_t horizon, const std::vector<float> & u) const {
    if (horizon >= spec_.horizon) {
        throw std::out_of_range("Tiny-GRU horizon");
    }
    std::vector<float> result(spec_.embedding);
    const auto row = horizon * result.size();
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = dot(weights_.data() + tensors_[head].offset + (row + i) * u.size(), u) +
                    weights_[tensors_[head_bias].offset + row + i];
    }
    return result;
}

std::vector<float> TinyGru::scores(std::size_t site, const std::vector<float> & q) const {
    std::vector<float> result(spec_.routes.experts.at(site));
    for (std::size_t i = 0; i < result.size(); ++i) {
        const auto id = offsets_[site] + i;
        result[i] = dot(weights_.data() + id * q.size(), q) + weights_[tensors_[bias].offset + id];
    }
    if (!finite(result)) {
        throw std::runtime_error("nonfinite Tiny-GRU logits");
    }
    return result;
}

std::vector<float> TinyGru::logits(std::size_t site, std::size_t horizon, ExpertSet ids,
                                   const std::vector<float> & state) const {
    canonicalize(ids, spec_.routes.experts.at(site), spec_.routes.top_k[site]);
    if (state.size() != spec_.hidden || !finite(state)) {
        throw std::invalid_argument("invalid Tiny-GRU state for prediction");
    }
    return scores(site, query(horizon, projection(embed(site, ids), state)));
}

Candidates TinyGru::predict(std::size_t site, std::size_t horizon, const ExpertSet & ids,
                            const std::vector<float> & state, std::size_t count) const {
    const auto values = logits(site, horizon, ids, state);
    Candidates candidates;
    for (std::size_t i = 0; i < values.size(); ++i) {
        candidates.push_back({static_cast<ExpertId>(i), values[i]});
    }
    count = std::min(count, candidates.size());
    std::partial_sort(candidates.begin(), candidates.begin() + count, candidates.end(),
        [](const auto & a, const auto & b) { return a.score == b.score ? a.expert < b.expert : a.score > b.score; });
    candidates.resize(count);
    for (auto & candidate : candidates) {
        candidate.score = sigmoid(candidate.score);
    }
    return candidates;
}

void TinyGru::backward_head(std::size_t site, std::size_t horizon, const ExpertSet & target,
                            const Cell & c, double factor, double & loss, std::vector<float> & du,
                            std::vector<float> & dw) const {
    const auto q = query(horizon, c.u);
    const auto values = scores(site, q);
    std::vector<float> dq(q.size());
    factor /= values.size();
    for (std::size_t id = 0; id < values.size(); ++id) {
        const bool active = std::binary_search(target.begin(), target.end(), static_cast<ExpertId>(id));
        const double logit = values[id];
        loss += factor * (std::max(logit, 0.0) - logit * active + std::log1p(std::exp(-std::abs(logit))));
        const float dv = static_cast<float>(factor * (sigmoid(values[id]) - active));
        const auto flat = offsets_[site] + id;
        const auto offset = flat * q.size();
        dw[tensors_[bias].offset + flat] += dv;
        for (std::size_t i = 0; i < q.size(); ++i) {
            dw[offset + i] += q[i] * dv;
            dq[i] += weights_[offset + i] * dv;
        }
    }
    for (std::size_t i = 0; i < q.size(); ++i) {
        const auto row = horizon * q.size() + i;
        const auto offset = tensors_[head].offset + row * du.size();
        dw[tensors_[head_bias].offset + row] += dq[i];
        for (std::size_t j = 0; j < du.size(); ++j) {
            dw[offset + j] += c.u[j] * dq[i];
            du[j] += weights_[offset + j] * dq[i];
        }
    }
}

void TinyGru::backward_cell(std::size_t site, const Cell & c, const std::vector<float> & du,
                            std::vector<float> & dh, std::vector<float> & dw) const {
    const auto d = c.x.size(), q = dh.size();
    std::vector<float> dx(d), dprev(q);
    const auto gate = [&](std::size_t row, float di, float dr) {
        const auto wi = tensors_[input_weight].offset + row * d;
        const auto wh = tensors_[state_weight].offset + row * q;
        dw[tensors_[input_bias].offset + row] += di;
        dw[tensors_[state_bias].offset + row] += dr;
        for (std::size_t i = 0; i < d; ++i) {
            dw[wi + i] += di * c.x[i];
        }
        for (std::size_t j = 0; j < q; ++j) {
            dw[wh + j] += dr * c.previous[j];
        }
        transpose_add(weights_.data() + wi, di, dx);
        transpose_add(weights_.data() + wh, dr, dprev);
    };
    for (std::size_t j = 0; j < q; ++j) {
        const auto row = tensors_[skip].offset + j * d;
        for (std::size_t i = 0; i < d; ++i) {
            dw[row + i] += du[j] * c.x[i];
        }
        transpose_add(weights_.data() + row, du[j], dx);
        const float total = dh[j] + du[j];
        dprev[j] += total * c.z[j];
        const float dn = total * (1 - c.z[j]) * (1 - c.n[j] * c.n[j]);
        const float dz = total * (c.previous[j] - c.n[j]) * c.z[j] * (1 - c.z[j]);
        const float dr = dn * c.nh[j] * c.r[j] * (1 - c.r[j]);
        gate(j, dr, dr);
        gate(q + j, dz, dz);
        gate(2 * q + j, dn, dn * c.r[j]);
    }
    for (const auto id : c.ids) {
        const auto row = (offsets_[site] + id) * d;
        for (std::size_t i = 0; i < d; ++i) {
            dw[row + i] += dx[i] / c.ids.size();
        }
    }
    dh = std::move(dprev);
}

GruGradient TinyGru::gradient(const std::vector<GruExample> & examples) const {
    if (examples.size() > 256) {
        throw std::invalid_argument("too many Tiny-GRU examples per step");
    }
    GruGradient result;
    std::vector<std::size_t> counts(spec_.routes.experts.size());
    for (const auto & example : examples) {
        auto & count = counts.at(example.site);
        if (example.input.size() > 128 || example.warmup.size() > 128 ||
            example.input.size() != example.targets.size()) {
            throw std::invalid_argument("invalid Tiny-GRU window size");
        }
        for (const auto & row : example.targets) {
            if (row.size() != spec_.horizon) {
                throw std::invalid_argument("invalid Tiny-GRU target horizon");
            }
            for (const auto & target : row) {
                count += target.has_value();
                result.targets += target.has_value();
            }
        }
    }
    if (!result.targets) {
        return result;
    }
    const auto sites = std::count_if(counts.begin(), counts.end(), [](auto count) { return count != 0; });
    result.values.resize(weights_.size());
    for (const auto & example : examples) {
        if (counts[example.site] == 0) {
            continue;
        }
        auto h = zero();
        for (const auto & ids : example.warmup) {
            h = advance(example.site, ids, h);
        }
        std::vector<Cell> cells;
        cells.reserve(example.input.size());
        for (const auto & ids : example.input) {
            cells.push_back(cell(example.site, ids, h));
            h = cells.back().h;
        }
        auto dh = zero();
        const double factor = 1.0 / sites / counts[example.site];
        for (std::size_t t = cells.size(); t-- > 0;) {
            auto du = zero();
            for (std::size_t a = 0; a < spec_.horizon; ++a) {
                if (example.targets[t][a]) {
                    auto target = *example.targets[t][a];
                    canonicalize(target, spec_.routes.experts[example.site], spec_.routes.top_k[example.site]);
                    backward_head(example.site, a, target, cells[t], factor, result.loss, du, result.values);
                }
            }
            backward_cell(example.site, cells[t], du, dh, result.values);
        }
    }
    if (!std::isfinite(result.loss) || !finite(result.values)) {
        throw std::runtime_error("nonfinite Tiny-GRU gradient");
    }
    return result;
}

bool TinyGru::sgd(const GruGradient & gradient, float learning_rate) {
    if (!gradient.targets) {
        return false;
    }
    if (!std::isfinite(learning_rate) || learning_rate <= 0 || gradient.values.size() != weights_.size()) {
        throw std::invalid_argument("invalid Tiny-GRU SGD step");
    }
    for (std::size_t i = 0; i < weights_.size(); ++i) {
        if (!std::isfinite(weights_[i] - learning_rate * gradient.values[i])) {
            throw std::runtime_error("nonfinite Tiny-GRU weight update");
        }
    }
    for (std::size_t i = 0; i < weights_.size(); ++i) {
        weights_[i] -= learning_rate * gradient.values[i];
    }
    return true;
}

} // namespace ppr
