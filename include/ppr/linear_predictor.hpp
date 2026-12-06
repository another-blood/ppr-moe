#pragma once

#include "ppr/runtime_config.hpp"

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ppr {

// Stage C v1 full-rank single-layer linear predictor (F12_g12e_lin + L0):
// - Compact FP16 on-disk weights (~3.33-3.47 MiB for Qwen3-30B-A3B: L=48, E=128, H=2048, r=32),
//   decoded to contiguous FP32 in RAM (~6.62-6.91 MiB, strictly <= 32 MiB cap) at load time.
//   Supports both PPRF12L2 (FP16 on-disk) and PPRF12L1 (FP32 on-disk) binary artifacts.
// - Input at layer l (predicting l + d): [zscore(g_l), zscore(g_{l-1}), z_embd(32)].
// - Layer 0 head predicts layer 0 before layer 0 runs from token_embd PCA projection.
// - Strictly fail-closed on malformed magic/dims/file-size/non-finite weights or >32 MiB cap.
class LinearPredictor {
public:
    static constexpr std::size_t max_resident_bytes = 32ULL * 1024ULL * 1024ULL;
    static constexpr std::uint32_t max_rank = 128;

    LinearPredictor() = default;
    ~LinearPredictor();
    LinearPredictor(const LinearPredictor &) = delete;
    LinearPredictor & operator=(const LinearPredictor &) = delete;
    LinearPredictor(LinearPredictor && other) noexcept;
    LinearPredictor & operator=(LinearPredictor && other) noexcept;

    void load_weights(const std::string & path,
                      std::size_t expected_layers,
                      std::size_t expected_experts,
                      std::size_t expected_embd_dim = 0);
    void open_model_embeddings(const std::string & model_path);

    bool loaded() const noexcept { return loaded_; }
    bool fp16_storage() const noexcept { return fp16_storage_; }
    std::uint32_t distance() const noexcept { return dist_; }
    std::uint32_t layers() const noexcept { return layers_; }
    std::uint32_t experts() const noexcept { return experts_; }
    std::uint32_t embd_dim() const noexcept { return embd_dim_; }
    std::uint32_t rank() const noexcept { return rank_; }
    std::uint32_t input_dim() const noexcept { return 2U * experts_ + rank_; }
    std::size_t disk_bytes() const noexcept { return disk_bytes_; }
    std::size_t resident_bytes() const noexcept { return resident_bytes_; }

    // Reads & projects one token_embd row into z_embd[rank()].
    // Returns false if model embeddings are not opened (fills zeros).
    bool project_token(std::int32_t token_id, float * out_z) const;
    void project_embedding_row(const float * row, float * out_z) const;

    // Zero-mean, unit-std standardization of raw 128-dim router logits.
    static void standardize_logits(const float * raw, float * out, std::size_t n) noexcept;

    // Folded linear + Platt logits (higher = higher missing-expert probability).
    void predict_l0(const float * z_embd, float * out_logits) const;
    void predict_layer(std::size_t target_layer, const float * x_in, float * out_logits) const;

    // Selects up to max_per_layer expert IDs with logit >= logit_tau, ordered descending.
    static std::size_t select_top_above(const float * logits, std::size_t experts,
                                        float logit_tau, std::size_t max_per_layer,
                                        std::int32_t * out_ids);

private:
    void close_embd_fd() noexcept;

    bool loaded_ = false;
    bool fp16_storage_ = false;
    std::uint32_t dist_ = 0;
    std::uint32_t layers_ = 0;
    std::uint32_t experts_ = 0;
    std::uint32_t embd_dim_ = 0;
    std::uint32_t rank_ = 0;
    std::size_t disk_bytes_ = 0;
    std::size_t resident_bytes_ = 0;

    std::vector<float> embd_mean_;      // [embd_dim]
    std::vector<float> embd_proj_f32_;  // [embd_dim * rank] (when FP32)
    std::vector<ggml_fp16_t> embd_proj_f16_;
    std::vector<float> w0_f32_;         // [rank * experts]
    std::vector<ggml_fp16_t> w0_f16_;
    std::vector<float> b0_;             // [experts]

    // Per target layer l in [dist .. layers-1], row-major [experts, 2*experts + rank]
    std::vector<std::vector<float>> w_f32_;
    std::vector<std::vector<ggml_fp16_t>> w_f16_;
    std::vector<std::vector<float>> b_;

    // Optional on-demand single-row GGUF token_embd.weight reader
    int embd_fd_ = -1;
    std::uint64_t embd_data_offset_ = 0;
    ggml_type embd_type_ = GGML_TYPE_F32;
    std::int64_t embd_vocab_ = 0;
    std::size_t embd_row_bytes_ = 0;
    const ggml_type_traits * embd_traits_ = nullptr;
    mutable std::vector<std::uint8_t> embd_raw_buf_;
    mutable std::vector<float> embd_row_buf_;
};

struct PrefetchGateConfig {
    LinearPredictorGateMode mode = LinearPredictorGateMode::auto_gate;
    std::uint32_t distance = 3;
    std::size_t min_ctx = 1024;
    double window_ratio = 2.2;      // ON when d * (attn + clamped_comp) >= window_ratio * p2_ms
    double comp_cap_ms = 0.60;      // clamp MoE comp/layer in Condition A1 against page-reclaim stalls
    double min_io_share = 0.10;     // ON when wait / (attn + comp + wait) >= min_io_share
    std::size_t eval_steps = 64;    // periodic inter-token check & Condition B window
    double min_hit_rate = 0.55;     // Condition B circuit-breaker floor
    std::size_t warmup_steps = 8;   // cold-start measurement steps before auto ON
    double default_p2_expert_ms = 1.2; // 1.2 ms for O_DIRECT, 4.4 ms for buffered pread
    // Hetero SS -> HS extensions (calibrated residency sweet-spot bounds; 0 = disabled on legacy CPU)
    double max_p0_latency_degradation = 0.0; // e.g. 0.15 => trip OFF if active P0 EMA > 1.15x baseline
    double min_residency_ratio = 0.0;        // lower exit line (0.15 on hetero: below => P0 saturates NVMe)
    double max_residency_ratio = 1.0;        // upper exit line (0.40 on hetero: above => long-tail regime)
    double min_miss_rate = 0.0;              // steady-state NVMe miss rate floor (0.08 on hetero)

    static PrefetchGateConfig hetero_defaults(std::uint32_t dist = 2) noexcept {
        PrefetchGateConfig cfg;
        cfg.mode = LinearPredictorGateMode::auto_gate;
        cfg.distance = dist;
        cfg.min_ctx = 0;
        cfg.window_ratio = 1.2;
        cfg.comp_cap_ms = 1.0e6;
        cfg.min_io_share = 0.15;
        cfg.eval_steps = 32;
        cfg.min_hit_rate = 0.65;
        cfg.warmup_steps = 8;
        cfg.default_p2_expert_ms = 4.0;
        cfg.max_p0_latency_degradation = 0.15;
        cfg.min_residency_ratio = 0.15;
        cfg.max_residency_ratio = 0.40;
        cfg.min_miss_rate = 0.08;
        return cfg;
    }
};

struct PrefetchGateTransition {
    std::uint64_t decode_step = 0;
    std::size_t kv_len = 0;
    bool from_active = false;
    bool to_active = false;
    std::string reason;
    double window_ms = 0.0;
    double p2_ms = 0.0;
    double io_share = 0.0;
    double hit_rate = -1.0;
};

// Dynamic Turn-boundary + inter-token Step-boundary prefetch gate controller:
// - Condition A1 (Compute-window width with hysteresis): d * (attn/L + comp/L) vs window_ratio * p2_ms
// - Condition A2 (I/O share with hysteresis): p0_wait/L / (attn/L + comp/L + p0_wait/L) vs min_io_share
// - Condition B (Circuit breaker): rolling timely hit rate < min_hit_rate trips OFF with cooldown
//   until next Turn or >= 2x KV growth.
// - Transitions occur strictly at Turn boundaries or between Decode tokens (never mid-token).
class PrefetchGateController {
public:
    explicit PrefetchGateController(PrefetchGateConfig config);

    // Call once after Prefill finishes and before a Turn's Decode begins.
    // Returns whether prefetch should be active on token 0 of this Turn.
    bool begin_turn_decode(std::size_t kv_len);

    // Returns whether cb_eval graph-split timing/prediction is needed on this decode token.
    // Returns false on always_off, below min_ctx, cooldown, and non-probe OFF auto steps
    // so ggml avoids unnecessary per-layer ranged computes and replans (ISSUE-02).
    bool wants_layer_timing(std::size_t kv_len) const noexcept;

    // Call at a clean inter-token boundary after one Decode token finishes.
    // Updates timing EMAs and evaluates warmup/step/Condition-B transitions.
    bool observe_decode_token(std::size_t kv_len,
                              double attn_ms_per_layer,
                              double comp_ms_per_layer,
                              double wait_ms_per_layer,
                              std::uint64_t total_pf_admitted,
                              std::uint64_t total_pf_hit_blocks,
                              bool attn_measured = true);

    // Inter-token boundary update for heterogeneous SS -> HS prefetch (zero cb_eval timing).
    // Evaluates residency/miss-rate bounds, Condition A1/A2, and dual Condition B
    // circuit breakers (rolling effective precision < min_hit_rate OR P0 NVMe latency EMA
    // degradation > max_p0_latency_degradation vs baseline).
    bool observe_hetero_decode_token(std::size_t kv_len,
                                     double residency_ratio,
                                     double step_miss_rate,
                                     double layer_exec_ms,
                                     double p0_nvme_ms_per_expert,
                                     double io_share,
                                     std::uint64_t total_pf_completed,
                                     std::uint64_t total_pf_effective_hits);

    bool active() const noexcept { return active_; }
    bool circuit_tripped() const noexcept { return circuit_tripped_; }
    const std::string & circuit_reason() const noexcept { return circuit_reason_; }
    std::uint64_t total_decode_steps() const noexcept { return total_steps_; }
    std::uint64_t active_decode_steps() const noexcept { return active_steps_; }
    std::uint64_t turn_count() const noexcept { return turn_count_; }
    double ema_attn_ms() const noexcept { return ema_attn_ms_; }
    double ema_comp_ms() const noexcept { return ema_comp_ms_; }
    double ema_wait_ms() const noexcept { return ema_wait_ms_; }
    double ema_p0_io_ms() const noexcept { return ema_p0_io_ms_; }
    double baseline_p0_io_ms() const noexcept { return baseline_p0_io_ms_; }
    double ema_miss_rate() const noexcept { return ema_miss_rate_; }
    const std::vector<PrefetchGateTransition> & transitions() const noexcept { return transitions_; }

    std::string stats_json() const;

private:
    void record_transition(std::size_t kv_len, bool next_active, std::string reason,
                           double hit_rate);
    bool evaluate_conditions(std::size_t kv_len, bool currently_active, std::string & reason_out) const;

    PrefetchGateConfig cfg_;
    bool active_ = false;
    bool has_timing_ = false;
    bool circuit_tripped_ = false;
    bool need_eval_base_reset_ = false;
    std::size_t trip_kv_len_ = 0;
    std::uint64_t turn_count_ = 0;
    std::uint64_t total_steps_ = 0;
    std::uint64_t active_steps_ = 0;
    std::uint64_t steps_in_turn_ = 0;
    std::uint64_t steps_since_eval_ = 0;
    std::uint64_t eval_base_admitted_ = 0;
    std::uint64_t eval_base_hit_blocks_ = 0;

    double ema_attn_ms_ = 0.0;
    double ema_comp_ms_ = 0.0;
    double ema_wait_ms_ = 0.0;
    double ema_p0_io_ms_ = 0.0;
    double baseline_p0_io_ms_ = 0.0;
    double active_p0_io_ms_ = 0.0;
    std::uint64_t baseline_p0_samples_ = 0;
    std::uint64_t active_p0_samples_ = 0;
    double ema_miss_rate_ = 0.0;
    double ema_io_share_ = 0.0;
    bool has_hetero_metrics_ = false;
    std::string circuit_reason_;
    std::vector<PrefetchGateTransition> transitions_;
};

} // namespace ppr
