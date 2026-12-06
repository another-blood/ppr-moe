#include "ppr/linear_predictor.hpp"
#include "ppr/expert_source.hpp"

#include "gguf.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <unistd.h>
#include <utility>

namespace ppr {
namespace {

bool read_exact(std::ifstream & in, void * dst, std::size_t nbytes) {
    in.read(static_cast<char *>(dst), static_cast<std::streamsize>(nbytes));
    return static_cast<std::size_t>(in.gcount()) == nbytes && !in.fail();
}

void check_finite_f32(const std::vector<float> & v, const char * label) {
    for (float x : v) {
        if (!std::isfinite(x)) {
            throw Error(Failure::invalid_payload, std::string("non-finite weight in ") + label);
        }
    }
}

void check_finite_f16(const std::vector<ggml_fp16_t> & v, const char * label) {
    for (ggml_fp16_t h : v) {
        const float x = ggml_fp16_to_fp32(h);
        if (!std::isfinite(x)) {
            throw Error(Failure::invalid_payload, std::string("non-finite FP16 weight in ") + label);
        }
    }
}

} // namespace

LinearPredictor::~LinearPredictor() {
    close_embd_fd();
}

LinearPredictor::LinearPredictor(LinearPredictor && other) noexcept
    : loaded_(other.loaded_),
      fp16_storage_(other.fp16_storage_),
      dist_(other.dist_),
      layers_(other.layers_),
      experts_(other.experts_),
      embd_dim_(other.embd_dim_),
      rank_(other.rank_),
      disk_bytes_(other.disk_bytes_),
      resident_bytes_(other.resident_bytes_),
      embd_mean_(std::move(other.embd_mean_)),
      embd_proj_f32_(std::move(other.embd_proj_f32_)),
      embd_proj_f16_(std::move(other.embd_proj_f16_)),
      w0_f32_(std::move(other.w0_f32_)),
      w0_f16_(std::move(other.w0_f16_)),
      b0_(std::move(other.b0_)),
      w_f32_(std::move(other.w_f32_)),
      w_f16_(std::move(other.w_f16_)),
      b_(std::move(other.b_)),
      embd_fd_(std::exchange(other.embd_fd_, -1)),
      embd_data_offset_(other.embd_data_offset_),
      embd_type_(other.embd_type_),
      embd_vocab_(other.embd_vocab_),
      embd_row_bytes_(other.embd_row_bytes_),
      embd_traits_(other.embd_traits_) {
    other.loaded_ = false;
}

LinearPredictor & LinearPredictor::operator=(LinearPredictor && other) noexcept {
    if (this != &other) {
        close_embd_fd();
        loaded_ = other.loaded_;
        fp16_storage_ = other.fp16_storage_;
        dist_ = other.dist_;
        layers_ = other.layers_;
        experts_ = other.experts_;
        embd_dim_ = other.embd_dim_;
        rank_ = other.rank_;
        disk_bytes_ = other.disk_bytes_;
        resident_bytes_ = other.resident_bytes_;
        embd_mean_ = std::move(other.embd_mean_);
        embd_proj_f32_ = std::move(other.embd_proj_f32_);
        embd_proj_f16_ = std::move(other.embd_proj_f16_);
        w0_f32_ = std::move(other.w0_f32_);
        w0_f16_ = std::move(other.w0_f16_);
        b0_ = std::move(other.b0_);
        w_f32_ = std::move(other.w_f32_);
        w_f16_ = std::move(other.w_f16_);
        b_ = std::move(other.b_);
        embd_fd_ = std::exchange(other.embd_fd_, -1);
        embd_data_offset_ = other.embd_data_offset_;
        embd_type_ = other.embd_type_;
        embd_vocab_ = other.embd_vocab_;
        embd_row_bytes_ = other.embd_row_bytes_;
        embd_traits_ = other.embd_traits_;
        other.loaded_ = false;
    }
    return *this;
}

void LinearPredictor::close_embd_fd() noexcept {
    if (embd_fd_ >= 0) {
        ::close(embd_fd_);
        embd_fd_ = -1;
    }
}

void LinearPredictor::load_weights(const std::string & path,
                                   std::size_t expected_layers,
                                   std::size_t expected_experts,
                                   std::size_t expected_embd_dim) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        throw Error(Failure::io, "cannot open linear predictor weights: " + path);
    }
    const auto file_pos = f.tellg();
    if (file_pos < 32) {
        throw Error(Failure::invalid_payload, "linear predictor weights file is truncated: " + path);
    }
    const auto file_size = static_cast<std::size_t>(file_pos);
    f.seekg(0, std::ios::beg);

    char magic[8]{};
    std::uint32_t hdr[6]{};
    if (!read_exact(f, magic, sizeof(magic)) || !read_exact(f, hdr, sizeof(hdr))) {
        throw Error(Failure::invalid_payload, "failed reading linear predictor header");
    }
    const bool is_f32 = std::memcmp(magic, "PPRF12L1", 8) == 0;
    const bool is_f16 = std::memcmp(magic, "PPRF12L2", 8) == 0;
    if (!is_f32 && !is_f16) {
        throw Error(Failure::invalid_payload, "invalid linear predictor magic (expected PPRF12L2 or PPRF12L1)");
    }
    const std::uint32_t dist = hdr[0];
    const std::uint32_t layers = hdr[1];
    const std::uint32_t experts = hdr[2];
    const std::uint32_t embd_dim = hdr[3];
    const std::uint32_t rank = hdr[4];
    const std::uint32_t reserved = hdr[5];

    if (reserved != 0 || dist < 1 || dist > 3 || layers == 0 || dist >= layers ||
        experts == 0 || experts > 1024 || embd_dim == 0 || embd_dim > 16384 ||
        rank == 0 || rank > max_rank) {
        throw Error(Failure::invalid_metadata, "linear predictor header dimensions out of bounds");
    }
    if (expected_layers != 0 && layers != expected_layers) {
        throw Error(Failure::invalid_metadata, "linear predictor layers mismatch model");
    }
    if (expected_experts != 0 && experts != expected_experts) {
        throw Error(Failure::invalid_metadata, "linear predictor experts mismatch model");
    }
    if (expected_embd_dim != 0 && embd_dim != expected_embd_dim) {
        throw Error(Failure::invalid_metadata, "linear predictor embd_dim mismatch model");
    }

    const std::size_t in_dim = static_cast<std::size_t>(2U) * experts + rank;
    const std::size_t elem_bytes = is_f16 ? sizeof(ggml_fp16_t) : sizeof(float);
    const std::size_t n_pred_layers = layers - dist;

    const std::size_t mean_bytes = static_cast<std::size_t>(embd_dim) * sizeof(float);
    const std::size_t proj_bytes = static_cast<std::size_t>(embd_dim) * rank * elem_bytes;
    const std::size_t w0_bytes = static_cast<std::size_t>(rank) * experts * elem_bytes;
    const std::size_t b0_bytes = static_cast<std::size_t>(experts) * sizeof(float);
    const std::size_t wl_bytes = static_cast<std::size_t>(experts) * in_dim * elem_bytes;
    const std::size_t bl_bytes = static_cast<std::size_t>(experts) * sizeof(float);
    const std::size_t payload_bytes =
        mean_bytes + proj_bytes + w0_bytes + b0_bytes + n_pred_layers * (wl_bytes + bl_bytes);
    const std::size_t expected_file_size = 32 + payload_bytes;

    const std::size_t decoded_bytes =
        mean_bytes +
        static_cast<std::size_t>(embd_dim) * rank * sizeof(float) +
        static_cast<std::size_t>(rank) * experts * sizeof(float) +
        b0_bytes +
        n_pred_layers * (static_cast<std::size_t>(experts) * in_dim * sizeof(float) + bl_bytes);
    if (payload_bytes > max_resident_bytes || decoded_bytes > max_resident_bytes) {
        throw Error(Failure::insufficient_budget,
                    "linear predictor payload exceeds 32 MiB resident cap");
    }
    if (file_size != expected_file_size) {
        throw Error(Failure::invalid_payload,
                    "linear predictor file size mismatch (expected " +
                    std::to_string(expected_file_size) + ", got " + std::to_string(file_size) + ")");
    }

    std::vector<float> embd_mean(embd_dim);
    std::vector<float> embd_proj_f32(static_cast<std::size_t>(embd_dim) * rank);
    std::vector<float> w0_f32(static_cast<std::size_t>(rank) * experts);
    std::vector<float> b0(experts);
    std::vector<std::vector<float>> w_f32(layers);
    std::vector<std::vector<float>> b(layers);

    if (!read_exact(f, embd_mean.data(), mean_bytes)) {
        throw Error(Failure::invalid_payload, "truncated embd_mean");
    }
    check_finite_f32(embd_mean, "embd_mean");

    if (is_f16) {
        std::vector<ggml_fp16_t> tmp_proj(static_cast<std::size_t>(embd_dim) * rank);
        std::vector<ggml_fp16_t> tmp_w0(static_cast<std::size_t>(rank) * experts);
        if (!read_exact(f, tmp_proj.data(), proj_bytes) ||
            !read_exact(f, tmp_w0.data(), w0_bytes) ||
            !read_exact(f, b0.data(), b0_bytes)) {
            throw Error(Failure::invalid_payload, "truncated FP16 embd/L0 weights");
        }
        check_finite_f16(tmp_proj, "embd_proj");
        check_finite_f16(tmp_w0, "W0");
        check_finite_f32(b0, "b0");
        ggml_fp16_to_fp32_row(tmp_proj.data(), embd_proj_f32.data(), static_cast<std::int64_t>(tmp_proj.size()));
        ggml_fp16_to_fp32_row(tmp_w0.data(), w0_f32.data(), static_cast<std::int64_t>(tmp_w0.size()));

        std::vector<ggml_fp16_t> tmp_wl(static_cast<std::size_t>(experts) * in_dim);
        for (std::uint32_t l = dist; l < layers; ++l) {
            w_f32[l].resize(tmp_wl.size());
            b[l].resize(experts);
            if (!read_exact(f, tmp_wl.data(), wl_bytes) ||
                !read_exact(f, b[l].data(), bl_bytes)) {
                throw Error(Failure::invalid_payload, "truncated FP16 layer weights");
            }
            check_finite_f16(tmp_wl, "Wl");
            check_finite_f32(b[l], "bl");
            ggml_fp16_to_fp32_row(tmp_wl.data(), w_f32[l].data(), static_cast<std::int64_t>(tmp_wl.size()));
        }
    } else {
        if (!read_exact(f, embd_proj_f32.data(), proj_bytes) ||
            !read_exact(f, w0_f32.data(), w0_bytes) ||
            !read_exact(f, b0.data(), b0_bytes)) {
            throw Error(Failure::invalid_payload, "truncated FP32 embd/L0 weights");
        }
        check_finite_f32(embd_proj_f32, "embd_proj");
        check_finite_f32(w0_f32, "W0");
        check_finite_f32(b0, "b0");
        for (std::uint32_t l = dist; l < layers; ++l) {
            w_f32[l].resize(static_cast<std::size_t>(experts) * in_dim);
            b[l].resize(experts);
            if (!read_exact(f, w_f32[l].data(), wl_bytes) ||
                !read_exact(f, b[l].data(), bl_bytes)) {
                throw Error(Failure::invalid_payload, "truncated FP32 layer weights");
            }
            check_finite_f32(w_f32[l], "Wl");
            check_finite_f32(b[l], "bl");
        }
    }

    loaded_ = true;
    fp16_storage_ = is_f16;
    dist_ = dist;
    layers_ = layers;
    experts_ = experts;
    embd_dim_ = embd_dim;
    rank_ = rank;
    disk_bytes_ = payload_bytes;
    resident_bytes_ = decoded_bytes;
    embd_mean_ = std::move(embd_mean);
    embd_proj_f32_ = std::move(embd_proj_f32);
    embd_proj_f16_.clear();
    w0_f32_ = std::move(w0_f32);
    w0_f16_.clear();
    b0_ = std::move(b0);
    w_f32_ = std::move(w_f32);
    w_f16_.clear();
    b_ = std::move(b);
}

void LinearPredictor::open_model_embeddings(const std::string & model_path) {
    close_embd_fd();

    // Support both single-file and multi-shard GGUF ("...-00001-of-0000N.gguf").
    std::vector<std::string> candidates;
    candidates.push_back(model_path);
    const auto of_pos = model_path.rfind("-of-");
    const auto ext_pos = model_path.rfind(".gguf");
    if (of_pos != std::string::npos && ext_pos != std::string::npos && of_pos >= 6 &&
        ext_pos > of_pos + 4 && model_path[of_pos - 6] == '-') {
        const std::string total_str = model_path.substr(of_pos + 4, ext_pos - (of_pos + 4));
        const std::string prefix = model_path.substr(0, of_pos - 5);
        const std::string suffix = model_path.substr(of_pos);
        try {
            const int total_shards = std::stoi(total_str);
            if (total_shards > 1 && total_shards <= 256) {
                for (int s = 1; s <= total_shards; ++s) {
                    std::ostringstream oss;
                    oss << prefix << std::setw(5) << std::setfill('0') << s << suffix;
                    const std::string sp = oss.str();
                    if (sp != model_path) {
                        candidates.push_back(sp);
                    }
                }
            }
        } catch (...) {
        }
    }

    std::string found_path;
    std::uint64_t data_off = 0;
    ggml_type ttype = GGML_TYPE_COUNT;
    std::int64_t ne0 = 0;
    std::int64_t ne1 = 0;
    std::size_t row_bytes = 0;
    const ggml_type_traits * traits = nullptr;

    for (const auto & cand_path : candidates) {
        ggml_context * meta_ctx = nullptr;
        gguf_init_params params{/*no_alloc=*/true, &meta_ctx};
        gguf_context * gguf = gguf_init_from_file(cand_path.c_str(), params);
        if (!gguf || !meta_ctx) {
            if (meta_ctx) ggml_free(meta_ctx);
            if (gguf) gguf_free(gguf);
            if (cand_path == model_path) {
                throw Error(Failure::io, "LinearPredictor: gguf_init_from_file failed for " + model_path);
            }
            continue;
        }
        const std::int64_t tid = gguf_find_tensor(gguf, "token_embd.weight");
        const ggml_tensor * tensor = tid >= 0 ? ggml_get_tensor(meta_ctx, "token_embd.weight") : nullptr;
        if (tensor) {
            found_path = cand_path;
            data_off = gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, tid);
            ttype = tensor->type;
            ne0 = tensor->ne[0];
            ne1 = tensor->ne[1];
            row_bytes = ggml_row_size(ttype, ne0);
            traits = ggml_get_type_traits(ttype);
            ggml_free(meta_ctx);
            gguf_free(gguf);
            break;
        }
        ggml_free(meta_ctx);
        gguf_free(gguf);
    }

    if (found_path.empty()) {
        throw Error(Failure::invalid_metadata, "LinearPredictor: token_embd.weight not found in GGUF");
    }

    if (ne0 <= 0 || ne1 <= 0 || (loaded_ && static_cast<std::uint32_t>(ne0) != embd_dim_) ||
        (!traits || (!traits->to_float && ttype != GGML_TYPE_F32))) {
        throw Error(Failure::unsupported, "LinearPredictor: unsupported token_embd.weight layout");
    }
    const int fd = ::open(found_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw Error(Failure::io, "LinearPredictor: cannot open model file for token_embd", 0, errno);
    }
    embd_fd_ = fd;
    embd_data_offset_ = data_off;
    embd_type_ = ttype;
    embd_vocab_ = ne1;
    embd_row_bytes_ = row_bytes;
    embd_traits_ = traits;
    embd_raw_buf_.resize(row_bytes);
    embd_row_buf_.resize(static_cast<std::size_t>(ne0));
}

bool LinearPredictor::project_token(std::int32_t token_id, float * out_z) const {
    if (!loaded_) {
        return false;
    }
    if (embd_fd_ < 0 || token_id < 0 || token_id >= embd_vocab_) {
        std::fill_n(out_z, rank_, 0.0f);
        return false;
    }
    if (embd_raw_buf_.size() < embd_row_bytes_) {
        embd_raw_buf_.resize(embd_row_bytes_);
    }
    if (embd_row_buf_.size() < embd_dim_) {
        embd_row_buf_.resize(embd_dim_);
    }
    const std::uint64_t off = embd_data_offset_ + static_cast<std::uint64_t>(token_id) * embd_row_bytes_;
    std::size_t done = 0;
    while (done < embd_row_bytes_) {
        const ssize_t n = ::pread(embd_fd_, embd_raw_buf_.data() + done, embd_row_bytes_ - done,
                                  static_cast<off_t>(off + done));
        if (n > 0) {
            done += static_cast<std::size_t>(n);
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            break;
        }
    }
    if (done != embd_row_bytes_) {
        std::fill_n(out_z, rank_, 0.0f);
        return false;
    }
    if (embd_type_ == GGML_TYPE_F32) {
        std::memcpy(embd_row_buf_.data(), embd_raw_buf_.data(), embd_row_bytes_);
    } else {
        embd_traits_->to_float(embd_raw_buf_.data(), embd_row_buf_.data(), static_cast<std::int64_t>(embd_dim_));
    }
    project_embedding_row(embd_row_buf_.data(), out_z);
    return true;
}

void LinearPredictor::project_embedding_row(const float * row, float * out_z) const {
    std::fill_n(out_z, rank_, 0.0f);
    if (!loaded_) {
        return;
    }
    for (std::uint32_t i = 0; i < embd_dim_; ++i) {
        const float d = row[i] - embd_mean_[i];
        const float * p = embd_proj_f32_.data() + static_cast<std::size_t>(i) * rank_;
        for (std::uint32_t r = 0; r < rank_; ++r) {
            out_z[r] += d * p[r];
        }
    }
}

void LinearPredictor::standardize_logits(const float * raw, float * out, std::size_t n) noexcept {
    if (n == 0) {
        return;
    }
    float sum = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        sum += raw[i];
    }
    const float mu = sum / static_cast<float>(n);
    float var = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        const float d = raw[i] - mu;
        var += d * d;
    }
    const float inv_sd = 1.0f / std::max(std::sqrt(var / static_cast<float>(n)), 1e-4f);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = (raw[i] - mu) * inv_sd;
    }
}

void LinearPredictor::predict_l0(const float * z_embd, float * out_logits) const {
    if (!loaded_) {
        return;
    }
    std::memcpy(out_logits, b0_.data(), static_cast<std::size_t>(experts_) * sizeof(float));
    for (std::uint32_t r = 0; r < rank_; ++r) {
        const float v = z_embd[r];
        const float * w = w0_f32_.data() + static_cast<std::size_t>(r) * experts_;
        for (std::uint32_t e = 0; e < experts_; ++e) {
            out_logits[e] += v * w[e];
        }
    }
}

void LinearPredictor::predict_layer(std::size_t target_layer, const float * x_in, float * out_logits) const {
    if (!loaded_ || target_layer < dist_ || target_layer >= layers_) {
        throw Error(Failure::out_of_range, "linear predictor target_layer out of range");
    }
    const std::size_t in_dim = input_dim();
    const auto & bl = b_[target_layer];
    const auto * wbase = w_f32_[target_layer].data();
    for (std::uint32_t e = 0; e < experts_; ++e) {
        const float * w = wbase + static_cast<std::size_t>(e) * in_dim;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        std::size_t j = 0;
        for (; j + 4 <= in_dim; j += 4) {
            s0 += w[j] * x_in[j];
            s1 += w[j + 1] * x_in[j + 1];
            s2 += w[j + 2] * x_in[j + 2];
            s3 += w[j + 3] * x_in[j + 3];
        }
        float acc = bl[e] + (s0 + s1) + (s2 + s3);
        for (; j < in_dim; ++j) {
            acc += w[j] * x_in[j];
        }
        out_logits[e] = acc;
    }
}

std::size_t LinearPredictor::select_top_above(const float * logits, std::size_t experts,
                                              float logit_tau, std::size_t max_per_layer,
                                              std::int32_t * out_ids) {
    if (experts == 0 || max_per_layer == 0) {
        return 0;
    }
    auto cmp = [](const std::pair<float, std::int32_t> & a, const std::pair<float, std::int32_t> & b) {
        return a.first != b.first ? (a.first > b.first) : (a.second < b.second);
    };
    if (experts <= 1024) {
        std::array<std::pair<float, std::int32_t>, 1024> buf{};
        std::size_t n_cand = 0;
        for (std::size_t e = 0; e < experts; ++e) {
            if (logits[e] >= logit_tau) {
                buf[n_cand++] = {logits[e], static_cast<std::int32_t>(e)};
            }
        }
        if (n_cand == 0) {
            return 0;
        }
        const std::size_t take = std::min(n_cand, max_per_layer);
        std::partial_sort(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(take),
                          buf.begin() + static_cast<std::ptrdiff_t>(n_cand), cmp);
        for (std::size_t i = 0; i < take; ++i) {
            out_ids[i] = buf[i].second;
        }
        return take;
    }
    std::vector<std::pair<float, std::int32_t>> scored;
    scored.reserve(std::min<std::size_t>(experts, 32));
    for (std::size_t e = 0; e < experts; ++e) {
        if (logits[e] >= logit_tau) {
            scored.emplace_back(logits[e], static_cast<std::int32_t>(e));
        }
    }
    if (scored.empty()) {
        return 0;
    }
    const std::size_t take = std::min(scored.size(), max_per_layer);
    std::partial_sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(take), scored.end(), cmp);
    for (std::size_t i = 0; i < take; ++i) {
        out_ids[i] = scored[i].second;
    }
    return take;
}

// ---------------- PrefetchGateController ----------------

PrefetchGateController::PrefetchGateController(PrefetchGateConfig config) : cfg_(config) {
    if (cfg_.distance == 0) {
        cfg_.distance = 1;
    }
    if (cfg_.eval_steps < 4) {
        cfg_.eval_steps = 4;
    }
    if (cfg_.default_p2_expert_ms <= 0.0) {
        cfg_.default_p2_expert_ms = 1.2;
    }
}

void PrefetchGateController::record_transition(std::size_t kv_len, bool next_active,
                                               std::string reason, double hit_rate) {
    if (next_active == active_) {
        return;
    }
    const double eff_comp = (cfg_.comp_cap_ms > 0.0) ? std::min(ema_comp_ms_, cfg_.comp_cap_ms) : ema_comp_ms_;
    const double win_ms = static_cast<double>(cfg_.distance) * (ema_attn_ms_ + eff_comp);
    const double total_l = ema_attn_ms_ + ema_comp_ms_ + ema_wait_ms_;
    const double io_sh = total_l > 1e-6 ? (ema_wait_ms_ / total_l) : 0.0;
    transitions_.push_back({
        total_steps_, kv_len, active_, next_active, std::move(reason),
        win_ms, cfg_.default_p2_expert_ms, io_sh, hit_rate
    });
    if (!active_ && next_active) {
        need_eval_base_reset_ = true;
        steps_since_eval_ = 0;
    }
    active_ = next_active;
}

bool PrefetchGateController::evaluate_conditions(std::size_t kv_len, bool currently_active,
                                                 std::string & reason_out) const {
    if (cfg_.min_ctx > 0 && kv_len < cfg_.min_ctx) {
        reason_out = "below_min_ctx";
        return false;
    }
    if (!has_timing_) {
        reason_out = "warmup_pending";
        return false;
    }
    const double eff_comp = (cfg_.comp_cap_ms > 0.0) ? std::min(ema_comp_ms_, cfg_.comp_cap_ms) : ema_comp_ms_;
    const double win_ms = static_cast<double>(cfg_.distance) * (ema_attn_ms_ + eff_comp);
    const double total_l = ema_attn_ms_ + ema_comp_ms_ + ema_wait_ms_;
    const double io_share = total_l > 1e-6 ? (ema_wait_ms_ / total_l) : 0.0;

    const double win_thresh = (currently_active ? 0.75 : 1.0) * cfg_.window_ratio * cfg_.default_p2_expert_ms;
    const double io_thresh = (currently_active ? 0.60 : 1.0) * cfg_.min_io_share;

    if (win_ms < win_thresh) {
        reason_out = "narrow_compute_window";
        return false;
    }
    if (io_share < io_thresh) {
        reason_out = "low_io_share";
        return false;
    }
    reason_out = currently_active ? "steady_on" : "window_and_io_ready";
    return true;
}

bool PrefetchGateController::wants_layer_timing(std::size_t kv_len) const noexcept {
    if (cfg_.mode == LinearPredictorGateMode::always_off) {
        return false;
    }
    if (cfg_.min_ctx > 0 && kv_len < cfg_.min_ctx) {
        return false;
    }
    if (active_ || cfg_.mode == LinearPredictorGateMode::always_on) {
        return true;
    }
    if (circuit_tripped_ && !(trip_kv_len_ > 0 && kv_len >= 2 * trip_kv_len_)) {
        return false;
    }
    if (steps_in_turn_ < cfg_.warmup_steps) {
        return true;
    }
    return (steps_since_eval_ + 1) >= cfg_.eval_steps;
}

bool PrefetchGateController::begin_turn_decode(std::size_t kv_len) {
    ++turn_count_;
    steps_in_turn_ = 0;
    steps_since_eval_ = 0;
    // Turn boundary releases prior-turn circuit breaker cooldown.
    circuit_tripped_ = false;
    circuit_reason_.clear();

    if (cfg_.mode == LinearPredictorGateMode::always_off) {
        record_transition(kv_len, false, "mode_off", -1.0);
        return active_;
    }
    if (cfg_.mode == LinearPredictorGateMode::always_on) {
        record_transition(kv_len, true, "mode_on", -1.0);
        return active_;
    }
    // auto_gate mode
    if (cfg_.min_ctx > 0 && kv_len < cfg_.min_ctx) {
        record_transition(kv_len, false, "below_min_ctx", -1.0);
        return active_;
    }
    if (!has_timing_) {
        // Cold first turn: stay OFF for warmup_steps to measure real attn/comp/wait on this host.
        record_transition(kv_len, false, "turn_warmup", -1.0);
        return active_;
    }
    std::string reason;
    const bool want = evaluate_conditions(kv_len, active_, reason);
    record_transition(kv_len, want, "turn_" + reason, -1.0);
    return active_;
}

bool PrefetchGateController::observe_decode_token(std::size_t kv_len,
                                                  double attn_ms_per_layer,
                                                  double comp_ms_per_layer,
                                                  double wait_ms_per_layer,
                                                  std::uint64_t total_pf_admitted,
                                                  std::uint64_t total_pf_hit_blocks,
                                                  bool attn_measured) {
    ++total_steps_;
    ++steps_in_turn_;
    if (active_) {
        ++active_steps_;
        if (need_eval_base_reset_) {
            eval_base_admitted_ = total_pf_admitted;
            eval_base_hit_blocks_ = total_pf_hit_blocks;
            need_eval_base_reset_ = false;
        }
    }
    if (attn_measured) {
        const double alpha = has_timing_ ? 0.20 : 1.0;
        ema_attn_ms_ = has_timing_ ? (1.0 - alpha) * ema_attn_ms_ + alpha * attn_ms_per_layer : attn_ms_per_layer;
        ema_comp_ms_ = has_timing_ ? (1.0 - alpha) * ema_comp_ms_ + alpha * comp_ms_per_layer : comp_ms_per_layer;
        ema_wait_ms_ = has_timing_ ? (1.0 - alpha) * ema_wait_ms_ + alpha * wait_ms_per_layer : wait_ms_per_layer;
        has_timing_ = true;
    } else if (has_timing_) {
        const double alpha = 0.20;
        ema_comp_ms_ = (1.0 - alpha) * ema_comp_ms_ + alpha * comp_ms_per_layer;
        ema_wait_ms_ = (1.0 - alpha) * ema_wait_ms_ + alpha * wait_ms_per_layer;
    }

    if (cfg_.mode == LinearPredictorGateMode::always_off) {
        return false;
    }
    if (cfg_.mode == LinearPredictorGateMode::always_on) {
        record_transition(kv_len, true, "mode_on", -1.0);
        return active_;
    }

    // Check warmup completion on first turn (or after context jump)
    if (!active_ && !circuit_tripped_ && steps_in_turn_ == cfg_.warmup_steps) {
        std::string reason;
        const bool want = evaluate_conditions(kv_len, false, reason);
        if (want) {
            record_transition(kv_len, true, "post_warmup_" + reason, -1.0);
            eval_base_admitted_ = total_pf_admitted;
            eval_base_hit_blocks_ = total_pf_hit_blocks;
            steps_since_eval_ = 0;
        }
        return active_;
    }

    // Circuit breaker cooldown auto-release if KV doubles within a very long generation
    if (circuit_tripped_ && trip_kv_len_ > 0 && kv_len >= 2 * trip_kv_len_) {
        circuit_tripped_ = false;
    }

    ++steps_since_eval_;
    if (steps_since_eval_ < cfg_.eval_steps) {
        return active_;
    }
    steps_since_eval_ = 0;

    const std::uint64_t d_adm = total_pf_admitted >= eval_base_admitted_
        ? (total_pf_admitted - eval_base_admitted_) : 0;
    const std::uint64_t d_hit_blk = total_pf_hit_blocks >= eval_base_hit_blocks_
        ? (total_pf_hit_blocks - eval_base_hit_blocks_) : 0;
    eval_base_admitted_ = total_pf_admitted;
    eval_base_hit_blocks_ = total_pf_hit_blocks;

    // Condition B: circuit breaker when active & enough samples accumulated
    if (active_ && d_adm >= 16) {
        const double hit_rate = (static_cast<double>(d_hit_blk) / 3.0) / static_cast<double>(d_adm);
        if (hit_rate < cfg_.min_hit_rate) {
            circuit_tripped_ = true;
            circuit_reason_ = "circuit_breaker_low_hit_rate";
            trip_kv_len_ = kv_len;
            record_transition(kv_len, false, "circuit_breaker_low_hit_rate", hit_rate);
            return active_;
        }
    }

    if (circuit_tripped_) {
        return false;
    }
    std::string reason;
    const bool want = evaluate_conditions(kv_len, active_, reason);
    record_transition(kv_len, want, "step_" + reason, -1.0);
    return active_;
}

bool PrefetchGateController::observe_hetero_decode_token(std::size_t kv_len,
                                                         double residency_ratio,
                                                         double step_miss_rate,
                                                         double layer_exec_ms,
                                                         double p0_nvme_ms_per_expert,
                                                         double io_share,
                                                         std::uint64_t total_pf_completed,
                                                         std::uint64_t total_pf_effective_hits) {
    ++total_steps_;
    ++steps_in_turn_;
    if (active_) {
        ++active_steps_;
        if (need_eval_base_reset_) {
            eval_base_admitted_ = total_pf_completed;
            eval_base_hit_blocks_ = total_pf_effective_hits;
            need_eval_base_reset_ = false;
        }
    }

    const double alpha = has_hetero_metrics_ ? 0.20 : 1.0;
    ema_comp_ms_ = has_hetero_metrics_
        ? (1.0 - alpha) * ema_comp_ms_ + alpha * layer_exec_ms
        : layer_exec_ms;
    ema_miss_rate_ = has_hetero_metrics_
        ? (1.0 - alpha) * ema_miss_rate_ + alpha * step_miss_rate
        : step_miss_rate;
    ema_io_share_ = has_hetero_metrics_
        ? (1.0 - alpha) * ema_io_share_ + alpha * io_share
        : io_share;
    has_hetero_metrics_ = true;
    has_timing_ = true;

    if (p0_nvme_ms_per_expert > 0.0) {
        ema_p0_io_ms_ = (ema_p0_io_ms_ > 0.0)
            ? (0.80 * ema_p0_io_ms_ + 0.20 * p0_nvme_ms_per_expert)
            : p0_nvme_ms_per_expert;
        if (!active_) {
            ++baseline_p0_samples_;
            baseline_p0_io_ms_ = (baseline_p0_samples_ == 1)
                ? p0_nvme_ms_per_expert
                : (0.80 * baseline_p0_io_ms_ + 0.20 * p0_nvme_ms_per_expert);
        } else {
            ++active_p0_samples_;
            active_p0_io_ms_ = (active_p0_samples_ == 1)
                ? p0_nvme_ms_per_expert
                : (0.80 * active_p0_io_ms_ + 0.20 * p0_nvme_ms_per_expert);
        }
    }

    if (cfg_.mode == LinearPredictorGateMode::always_off) {
        return false;
    }
    if (cfg_.mode == LinearPredictorGateMode::always_on) {
        record_transition(kv_len, true, "mode_on", -1.0);
        return active_;
    }

    const auto eval_hetero_conditions = [&](bool currently_active, std::string & reason_out) -> bool {
        if (cfg_.min_ctx > 0 && kv_len < cfg_.min_ctx) {
            reason_out = "below_min_ctx";
            return false;
        }
        // Calibrated sweet-spot residency bounds:
        // Upper exit (>= 40%): long-tail regime (e.g. 96 GiB RAM / 235B) -> stay OFF.
        // Lower exit (< 15%): P0 saturates NVMe bandwidth -> stay OFF.
        if (cfg_.max_residency_ratio < 1.0 && residency_ratio >= cfg_.max_residency_ratio) {
            reason_out = "residency_above_sweet_spot";
            return false;
        }
        if (cfg_.min_residency_ratio > 0.0 && residency_ratio < cfg_.min_residency_ratio) {
            reason_out = "residency_below_sweet_spot";
            return false;
        }
        const double miss_floor = currently_active ? (cfg_.min_miss_rate * 0.75) : cfg_.min_miss_rate;
        if (miss_floor > 0.0 && ema_miss_rate_ < miss_floor) {
            reason_out = "miss_rate_below_sweet_spot";
            return false;
        }
        const double io_floor = currently_active ? (cfg_.min_io_share * 0.75) : cfg_.min_io_share;
        if (io_floor > 0.0 && ema_io_share_ < io_floor) {
            reason_out = "io_share_too_low";
            return false;
        }
        const double p2_est_ms = (ema_p0_io_ms_ > 0.05) ? ema_p0_io_ms_ : cfg_.default_p2_expert_ms;
        const double window_ms = static_cast<double>(cfg_.distance) * ema_comp_ms_;
        const double ratio_req = currently_active ? (cfg_.window_ratio * 0.85) : cfg_.window_ratio;
        if (window_ms < ratio_req * p2_est_ms) {
            reason_out = "window_too_narrow";
            return false;
        }
        reason_out = currently_active ? "steady_on" : "sweet_spot_ready";
        return true;
    };

    // Immediate upper/lower residency exit on warmup completion
    if (!active_ && !circuit_tripped_ && steps_in_turn_ == cfg_.warmup_steps) {
        std::string reason;
        const bool want = eval_hetero_conditions(false, reason);
        if (want) {
            record_transition(kv_len, true, "post_warmup_" + reason, -1.0);
            eval_base_admitted_ = total_pf_completed;
            eval_base_hit_blocks_ = total_pf_effective_hits;
            active_p0_samples_ = 0;
            active_p0_io_ms_ = 0.0;
            steps_since_eval_ = 0;
        } else {
            record_transition(kv_len, false, "post_warmup_" + reason, -1.0);
        }
        return active_;
    }

    if (circuit_tripped_ && trip_kv_len_ > 0 && kv_len >= 2 * trip_kv_len_) {
        circuit_tripped_ = false;
        circuit_reason_.clear();
    }

    ++steps_since_eval_;
    if (steps_since_eval_ < cfg_.eval_steps) {
        return active_;
    }
    steps_since_eval_ = 0;

    const std::uint64_t d_comp = total_pf_completed >= eval_base_admitted_
        ? (total_pf_completed - eval_base_admitted_) : 0;
    const std::uint64_t d_hits = total_pf_effective_hits >= eval_base_hit_blocks_
        ? (total_pf_effective_hits - eval_base_hit_blocks_) : 0;
    eval_base_admitted_ = total_pf_completed;
    eval_base_hit_blocks_ = total_pf_effective_hits;

    // Dual Condition B circuit breaker:
    // B1: Rolling effective precision (timely_hits + late_adopted) / completed < min_hit_rate
    if (active_ && d_comp >= 16) {
        const double eff_prec = static_cast<double>(d_hits) / static_cast<double>(d_comp);
        if (eff_prec < cfg_.min_hit_rate) {
            circuit_tripped_ = true;
            circuit_reason_ = "circuit_breaker_low_hit_rate";
            trip_kv_len_ = kv_len;
            record_transition(kv_len, false, circuit_reason_, eff_prec);
            return active_;
        }
    }
    // B2: Active P0 NVMe per-expert latency EMA degradation > max_p0_latency_degradation vs baseline
    if (active_ && cfg_.max_p0_latency_degradation > 0.0 &&
        baseline_p0_samples_ >= 4 && active_p0_samples_ >= 8 &&
        baseline_p0_io_ms_ > 0.2) {
        const double limit_ms = baseline_p0_io_ms_ * (1.0 + cfg_.max_p0_latency_degradation);
        if (active_p0_io_ms_ > limit_ms) {
            circuit_tripped_ = true;
            circuit_reason_ = "circuit_breaker_p0_degradation";
            trip_kv_len_ = kv_len;
            record_transition(kv_len, false, circuit_reason_, -1.0);
            return active_;
        }
    }

    if (circuit_tripped_) {
        return false;
    }
    std::string reason;
    const bool want = eval_hetero_conditions(active_, reason);
    if (want && !active_) {
        active_p0_samples_ = 0;
        active_p0_io_ms_ = 0.0;
    }
    record_transition(kv_len, want, "step_" + reason, -1.0);
    return active_;
}

std::string PrefetchGateController::stats_json() const {
    std::ostringstream out;
    out << std::fixed << std::setprecision(4);
    out << "{\"mode\":\"" << linear_predictor_gate_name(cfg_.mode) << "\""
        << ",\"distance\":" << cfg_.distance
        << ",\"min_ctx\":" << cfg_.min_ctx
        << ",\"window_ratio\":" << cfg_.window_ratio
        << ",\"min_io_share\":" << cfg_.min_io_share
        << ",\"eval_steps\":" << cfg_.eval_steps
        << ",\"min_hit_rate\":" << cfg_.min_hit_rate
        << ",\"warmup_steps\":" << cfg_.warmup_steps
        << ",\"default_p2_expert_ms\":" << cfg_.default_p2_expert_ms
        << ",\"final_active\":" << (active_ ? "true" : "false")
        << ",\"circuit_tripped\":" << (circuit_tripped_ ? "true" : "false")
        << ",\"turns\":" << turn_count_
        << ",\"total_decode_steps\":" << total_steps_
        << ",\"active_decode_steps\":" << active_steps_
        << ",\"ema_attn_ms_per_layer\":" << ema_attn_ms_
        << ",\"ema_comp_ms_per_layer\":" << ema_comp_ms_
        << ",\"ema_wait_ms_per_layer\":" << ema_wait_ms_
        << ",\"transitions\":[";
    for (std::size_t i = 0; i < transitions_.size(); ++i) {
        const auto & t = transitions_[i];
        if (i) out << ',';
        out << "{\"step\":" << t.decode_step
            << ",\"kv_len\":" << t.kv_len
            << ",\"from\":" << (t.from_active ? "true" : "false")
            << ",\"to\":" << (t.to_active ? "true" : "false")
            << ",\"reason\":\"" << t.reason << "\""
            << ",\"window_ms\":" << t.window_ms
            << ",\"p2_ms\":" << t.p2_ms
            << ",\"io_share\":" << t.io_share
            << ",\"hit_rate\":" << t.hit_rate << "}";
    }
    out << "]}";
    return out.str();
}

} // namespace ppr
