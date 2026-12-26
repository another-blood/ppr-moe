#include "ppr/kv_streaming_pool.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace ppr {

namespace {

inline std::uint32_t ctz32(std::uint32_t v) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<std::uint32_t>(__builtin_ctz(v));
#elif defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, v);
    return static_cast<std::uint32_t>(idx);
#else
    std::uint32_t c = 0u;
    while ((v & 1u) == 0u) { v >>= 1u; ++c; }
    return c;
#endif
}

inline std::uint32_t ctz64(std::uint64_t v) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<std::uint32_t>(__builtin_ctzll(v));
#elif defined(_MSC_VER) && defined(_M_X64)
    unsigned long idx = 0;
    _BitScanForward64(&idx, v);
    return static_cast<std::uint32_t>(idx);
#else
    std::uint32_t c = 0u;
    while ((v & 1ULL) == 0ULL) { v >>= 1ULL; ++c; }
    return c;
#endif
}

inline std::uint32_t popcnt32(std::uint32_t v) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<std::uint32_t>(__builtin_popcount(v));
#elif defined(_MSC_VER)
    return static_cast<std::uint32_t>(__popcnt(v));
#else
    std::uint32_t c = 0u;
    while (v != 0u) { v &= (v - 1u); ++c; }
    return c;
#endif
}

thread_local const KvStreamingConfig * g_active_streaming_kv_cfg = nullptr;

using SteadyClock = std::chrono::steady_clock;

constexpr std::uint16_t kF16Zero   = 0x0000u;
constexpr std::uint16_t kF16Zero4[4] = { 0x0000u, 0x0000u, 0x0000u, 0x0000u };
constexpr std::uint16_t kF16NegInf = 0xFC00u;
constexpr std::uint32_t kAttentionSinkPages = 4u; // Protect initial system/sink pages in Protected queue.
constexpr std::uint32_t kMaxSecondChanceRotations = 16u;

std::string to_lower_ascii(const char * s) {
    std::string out;
    if (!s) {
        return out;
    }
    while (*s != '\0') {
        char c = *s++;
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
            out.push_back(c);
        }
    }
    return out;
}

bool parse_bool_env(const char * name, bool allow_auto_true = false) noexcept {
    const char * v = std::getenv(name);
    if (!v || v[0] == '\0') {
        return false;
    }
    const std::string low = to_lower_ascii(v);
    return low == "1" || low == "on" || low == "true" || low == "yes" ||
           (allow_auto_true && low == "auto");
}

std::uint32_t align_up_u32(std::uint32_t v, std::uint32_t a) noexcept {
    if (a <= 1u) {
        return v;
    }
    const std::uint64_t rem = v % a;
    if (rem == 0u) {
        return v;
    }
    const std::uint64_t res = static_cast<std::uint64_t>(v) + (a - rem);
    return res > UINT32_MAX ? UINT32_MAX : static_cast<std::uint32_t>(res);
}

} // namespace

// kv_streaming_granularity_name(), kv_streaming_granularity_tokens(), and
// parse_kv_streaming_granularity() live in runtime_config.cpp.

std::uint32_t min_streaming_single_query_slots(
    std::uint32_t native_block_tokens,
    std::uint32_t indexer_top_k) noexcept {
    const std::uint64_t kpool = std::max<std::uint64_t>(1ULL, native_block_tokens);
    const std::uint64_t n_top_blocks = std::max<std::uint64_t>(
        1ULL, (static_cast<std::uint64_t>(indexer_top_k) + kpool - 1ULL) / kpool);
    const std::uint64_t need = n_top_blocks + 1ULL;
    return need > UINT32_MAX ? UINT32_MAX : static_cast<std::uint32_t>(need);
}

KvStreamingGranularity resolve_feasible_streaming_granularity(
    KvStreamingGranularity requested,
    std::uint32_t cs_size,
    std::uint32_t native_block_tokens,
    std::uint32_t indexer_top_k,
    bool * clamped_out,
    bool * feasible_out) noexcept {
    if (clamped_out) {
        *clamped_out = false;
    }
    if (feasible_out) {
        *feasible_out = true;
    }
    const std::uint32_t kpool = std::max<std::uint32_t>(1u, native_block_tokens);
    const std::uint64_t n_top_blocks = std::max<std::uint64_t>(
        1ULL, (static_cast<std::uint64_t>(indexer_top_k) + kpool - 1ULL) / kpool);
    const std::uint64_t min_single_slots = min_streaming_single_query_slots(kpool, indexer_top_k);
    const std::uint64_t min_safe_slots = n_top_blocks + 256ULL;

    auto is_feasible = [&](KvStreamingGranularity g) -> bool {
        const std::uint32_t G = kv_streaming_granularity_tokens(g);
        if (G < kpool || (G % kpool) != 0u) {
            return false;
        }
        const std::uint64_t slots = cs_size / G;
        if (g == KvStreamingGranularity::low) {
            return slots >= min_single_slots;
        }
        return slots >= min_safe_slots;
    };

    if (is_feasible(requested)) {
        return requested;
    }
    if (clamped_out) {
        *clamped_out = true;
    }
    // Try remaining supported granularities in descending-efficiency / divisibility-safe order.
    constexpr KvStreamingGranularity kOrderHigh[2]   = { KvStreamingGranularity::medium, KvStreamingGranularity::low };
    constexpr KvStreamingGranularity kOrderMedium[2] = { KvStreamingGranularity::low,    KvStreamingGranularity::high };
    constexpr KvStreamingGranularity kOrderLow[2]    = { KvStreamingGranularity::medium, KvStreamingGranularity::high };
    const KvStreamingGranularity * fallbacks = (requested == KvStreamingGranularity::high)
        ? kOrderHigh
        : (requested == KvStreamingGranularity::medium ? kOrderMedium : kOrderLow);
    for (int i = 0; i < 2; ++i) {
        if (is_feasible(fallbacks[i])) {
            return fallbacks[i];
        }
    }
    // Last-chance check for medium/high at exact single-query minimum when low cannot divide kpool (e.g. kpool=8/16/32).
    for (KvStreamingGranularity g : { KvStreamingGranularity::low, KvStreamingGranularity::medium, KvStreamingGranularity::high }) {
        const std::uint32_t G = kv_streaming_granularity_tokens(g);
        if (G >= kpool && (G % kpool) == 0u && (cs_size / G) >= min_single_slots) {
            return g;
        }
    }
    if (feasible_out) {
        *feasible_out = false;
    }
    return KvStreamingGranularity::low;
}

KvStreamingEnvConfig parse_kv_streaming_env() noexcept {
    KvStreamingEnvConfig out{};
    out.enabled = parse_bool_env("PPR_KV_STREAMING", /*allow_auto_true=*/true);
    if (const char * g = std::getenv("PPR_KV_STREAMING_GRANULARITY"); g && g[0] != '\0') {
        out.granularity = parse_kv_streaming_granularity(g, &out.granularity_valid);
    }
    if (const char * cs = std::getenv("PPR_KV_STREAMING_CS_TOKENS"); cs && cs[0] != '\0') {
        const char * p = cs;
        while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p))) {
            ++p;
        }
        if (*p != '-' && *p != '+') {
            char * endp = nullptr;
            errno = 0;
            const unsigned long long v = std::strtoull(p, &endp, 10);
            while (endp && *endp != '\0' && std::isspace(static_cast<unsigned char>(*endp))) {
                ++endp;
            }
            if (errno == 0 && endp && endp != p && *endp == '\0' && v <= UINT32_MAX) {
                if (v == 0ULL) {
                    out.cs_tokens = 32768u;
                    out.cs_tokens_explicit = false;
                } else {
                    out.cs_tokens = static_cast<std::uint32_t>(v);
                    out.cs_tokens_explicit = true;
                }
            } else {
                std::fprintf(stderr,
                             "[ppr-stream-kv] warning: ignoring invalid PPR_KV_STREAMING_CS_TOKENS='%s' "
                             "(expected non-negative integer token count without suffix)\n",
                             cs);
            }
        } else {
            std::fprintf(stderr,
                         "[ppr-stream-kv] warning: ignoring invalid PPR_KV_STREAMING_CS_TOKENS='%s' "
                         "(expected non-negative integer token count)\n",
                         cs);
        }
    }
    if (const char * r = std::getenv("PPR_KV_STREAMING_CS_RATIO"); r && r[0] != '\0') {
        char * endp = nullptr;
        const double v = std::strtod(r, &endp);
        while (endp && *endp != '\0' && std::isspace(static_cast<unsigned char>(*endp))) {
            ++endp;
        }
        if (endp && endp != r && *endp == '\0' && std::isfinite(v) && v > 0.0 && v <= 1.0) {
            out.cs_ratio = v;
            out.cs_ratio_explicit = true;
        } else {
            std::fprintf(stderr,
                         "[ppr-stream-kv] warning: ignoring invalid PPR_KV_STREAMING_CS_RATIO='%s' "
                         "(expected numeric value in (0.0, 1.0])\n",
                         r);
        }
    }
    return out;
}

KvStreamingEnvConfig streaming_env_from_runtime_config(const ResolvedRuntimeConfig & rt) noexcept {
    KvStreamingEnvConfig out{};
    out.enabled = rt.kv_streaming;
    out.granularity = rt.kv_streaming_granularity;
    out.granularity_valid = true;

    const bool tokens_set = (rt.sources.kv_streaming_cs_tokens != ConfigSource::default_value);
    const bool ratio_set  = (rt.sources.kv_streaming_cs_ratio != ConfigSource::default_value);
    const int tokens_prio = tokens_set ? static_cast<int>(rt.sources.kv_streaming_cs_tokens) : -1;
    const int ratio_prio  = ratio_set  ? static_cast<int>(rt.sources.kv_streaming_cs_ratio)  : -1;

    out.cs_tokens = (rt.kv_streaming_cs_tokens == 0u) ? 32768u : rt.kv_streaming_cs_tokens;
    out.cs_ratio  = rt.kv_streaming_cs_ratio;

    if (tokens_set && rt.kv_streaming_cs_tokens == 0u) {
        // Explicit 0 means "auto / use cs_ratio" rather than a fixed token cap.
        out.cs_tokens_explicit = false;
        out.cs_ratio_explicit  = ratio_set && (rt.kv_streaming_cs_ratio > 0.0);
    } else if (ratio_set && tokens_set) {
        if (ratio_prio > tokens_prio) {
            // Higher-precedence cs_ratio overrides lower-precedence cs_tokens (e.g. file/CLI ratio vs env tokens).
            out.cs_tokens_explicit = false;
            out.cs_ratio_explicit  = (rt.kv_streaming_cs_ratio > 0.0);
        } else if (tokens_prio > ratio_prio) {
            out.cs_tokens_explicit = true;
            out.cs_ratio_explicit  = false;
        } else {
            // Same precedence layer: preserve historic cs_tokens-wins-over-cs_ratio behavior.
            out.cs_tokens_explicit = true;
            out.cs_ratio_explicit  = (rt.kv_streaming_cs_ratio > 0.0);
        }
    } else {
        out.cs_tokens_explicit = tokens_set;
        out.cs_ratio_explicit  = ratio_set && (rt.kv_streaming_cs_ratio > 0.0);
    }
    return out;
}

std::uint32_t compute_streaming_cs_size(
    std::uint32_t kv_size,
    const KvStreamingEnvConfig & env,
    std::uint32_t native_block_tokens,
    std::uint32_t indexer_top_k,
    KvStreamingGranularity * resolved_gran_out,
    bool * gran_clamped_out) noexcept {
    const std::uint32_t kpool = std::max<std::uint32_t>(1u, native_block_tokens);
    // Find smallest supported granularity G in {4, 16, 32} divisible by native_block_tokens.
    std::uint32_t min_divisible_G = 0u;
    for (KvStreamingGranularity g : { KvStreamingGranularity::low, KvStreamingGranularity::medium, KvStreamingGranularity::high }) {
        const std::uint32_t G = kv_streaming_granularity_tokens(g);
        if (G >= kpool && (G % kpool) == 0u) {
            min_divisible_G = G;
            break;
        }
    }
    if (min_divisible_G == 0u) {
        if (resolved_gran_out) {
            *resolved_gran_out = env.granularity;
        }
        if (gran_clamped_out) {
            *gran_clamped_out = false;
        }
        return kv_size;
    }

    const std::uint32_t min_single_slots = min_streaming_single_query_slots(kpool, indexer_top_k);
    // P1-9: Account for 50% stride-2 alternating-token seq_rm fragmentation (halving occupancy of
    // min_divisible_G so top_k tokens span ceil(top_k / (G/2)) + 1 = 1025 slots -> CS >= 4352 at G=4).
    const std::uint64_t half_page_tokens = std::max<std::uint64_t>(1ULL, static_cast<std::uint64_t>(min_divisible_G / 2u));
    const std::uint64_t stride2_frag_slots =
        ((static_cast<std::uint64_t>(indexer_top_k) + half_page_tokens - 1ULL) / half_page_tokens) + 1ULL;
    const std::uint64_t req_min_slots = std::max<std::uint64_t>(min_single_slots, stride2_frag_slots);
    const std::uint64_t min_tokens_u64 = std::max<std::uint64_t>(
        4096ULL,
        std::max<std::uint64_t>(
            static_cast<std::uint64_t>(indexer_top_k) + 256ULL,
            req_min_slots * static_cast<std::uint64_t>(min_divisible_G)));
    const std::uint32_t align_min = std::max<std::uint32_t>(256u, min_divisible_G);
    const std::uint64_t aligned_min_u64 = ((min_tokens_u64 + align_min - 1ULL) / align_min) * align_min;
    if (aligned_min_u64 >= static_cast<std::uint64_t>(kv_size)) {
        if (resolved_gran_out) {
            *resolved_gran_out = env.granularity;
        }
        if (gran_clamped_out) {
            *gran_clamped_out = false;
        }
        return kv_size;
    }
    const std::uint32_t min_cs_tokens = static_cast<std::uint32_t>(aligned_min_u64);

    std::uint32_t raw_cs = env.cs_tokens;
    if (env.cs_ratio_explicit && !env.cs_tokens_explicit) {
        const double scaled = std::ceil(static_cast<double>(kv_size) * env.cs_ratio);
        raw_cs = (scaled >= static_cast<double>(kv_size))
            ? kv_size
            : static_cast<std::uint32_t>(std::max<double>(static_cast<double>(min_cs_tokens), scaled));
    }
    raw_cs = std::max<std::uint32_t>(raw_cs, min_cs_tokens);
    if (raw_cs >= kv_size) {
        if (resolved_gran_out) {
            *resolved_gran_out = env.granularity;
        }
        if (gran_clamped_out) {
            *gran_clamped_out = false;
        }
        return kv_size;
    }

    bool feasible = false;
    const KvStreamingGranularity eff_gran = resolve_feasible_streaming_granularity(
        env.granularity, raw_cs, kpool, indexer_top_k, gran_clamped_out, &feasible);
    if (resolved_gran_out) {
        *resolved_gran_out = eff_gran;
    }
    if (!feasible) {
        return kv_size;
    }
    const std::uint32_t G = kv_streaming_granularity_tokens(eff_gran);
    const std::uint32_t align = std::max<std::uint32_t>(256u, G);
    std::uint32_t aligned = align_up_u32(raw_cs, align);
    if (aligned >= kv_size || (aligned / G) < min_single_slots) {
        return kv_size;
    }
    return aligned;
}

StreamingKvCtorScope::StreamingKvCtorScope(const KvStreamingConfig * cfg) noexcept
    : prev_(g_active_streaming_kv_cfg) {
    g_active_streaming_kv_cfg = cfg;
}

StreamingKvCtorScope::~StreamingKvCtorScope() noexcept {
    g_active_streaming_kv_cfg = prev_;
}

const KvStreamingConfig * active_streaming_kv_config() noexcept {
    return g_active_streaming_kv_cfg;
}

StreamingKvPool::StreamingKvPool(const KvStreamingConfig & cfg,
                                 const std::vector<KvStreamingLayerDesc> & layers)
    : cfg_(cfg) {
    if (cfg_.kv_size == 0 || cfg_.cs_size == 0 || cfg_.cs_size >= cfg_.kv_size ||
        cfg_.page_tokens == 0 || cfg_.page_tokens > 32u ||
        cfg_.native_block_tokens == 0 ||
        (cfg_.page_tokens % cfg_.native_block_tokens) != 0u ||
        (cfg_.cs_size % cfg_.page_tokens) != 0u || layers.empty()) {
        init_error_ = "invalid StreamingKvConfig geometry";
        return;
    }

    cs_slots_ = cfg_.cs_size / cfg_.page_tokens;
    const std::uint32_t min_req_slots = min_streaming_single_query_slots(
        cfg_.native_block_tokens, cfg_.indexer_top_k);
    if (cs_slots_ < min_req_slots) {
        init_error_ = "StreamingKvConfig cs_slots (" + std::to_string(cs_slots_) +
                      ") < worst-case single-query requirement (" + std::to_string(min_req_slots) + ")";
        cs_slots_ = 0;
        return;
    }
    prob_target_slots_ = std::max<std::uint32_t>(1u, cs_slots_ / 4u); // 25% Probation / 75% Protected (S3-FIFO/2Q)
    total_pages_ = (cfg_.kv_size + cfg_.page_tokens - 1u) / cfg_.page_tokens;
    subblocks_per_page_ = cfg_.page_tokens / std::max<std::uint32_t>(1u, cfg_.native_block_tokens);
    non_tail_fragmented_ = cfg_.multi_seq;

    std::uint64_t total_hs_bytes = 0ULL;
    for (const auto & ld : layers) {
        if (ld.il < 0 || ld.k_row_bytes == 0 || ld.v_row_bytes == 0) {
            init_error_ = "invalid StreamingKvLayerDesc";
            return;
        }
        max_k_row_bytes_ = std::max(max_k_row_bytes_, ld.k_row_bytes);
        max_v_row_bytes_ = std::max(max_v_row_bytes_, ld.v_row_bytes);
        const std::uint64_t layer_bytes =
            static_cast<std::uint64_t>(cfg_.kv_size) * (ld.k_row_bytes + ld.v_row_bytes);
        total_hs_bytes += layer_bytes;
    }

    layers_.resize(layers.size());
    try {
        for (std::size_t i = 0; i < layers.size(); ++i) {
            auto & ls = layers_[i];
            ls.il = layers[i].il;
            ls.k_row_bytes = layers[i].k_row_bytes;
            ls.v_row_bytes = layers[i].v_row_bytes;
            ls.cs_k = layers[i].cs_k;
            ls.cs_v = layers[i].cs_v;

            ls.host_k.resize(static_cast<std::size_t>(cfg_.kv_size) * static_cast<std::size_t>(ls.k_row_bytes), 0u);
            ls.host_v.resize(static_cast<std::size_t>(cfg_.kv_size) * static_cast<std::size_t>(ls.v_row_bytes), 0u);

            ls.page_to_slot.assign(total_pages_, -1);
            ls.slot_to_page.assign(cs_slots_, -1);
            ls.slot_row_valid_mask.assign(cs_slots_, 0u);
            ls.slot_pin_gen.assign(cs_slots_, 0ULL);
            ls.slot_lookahead_gen.assign(cs_slots_, 0ULL);
            ls.slot_epoch.assign(cs_slots_, 0ULL);

            ls.q_prev.assign(cs_slots_, -1);
            ls.q_next.assign(cs_slots_, -1);
            ls.slot_queue.assign(cs_slots_, QueueId::none);
            ls.slot_freq.assign(cs_slots_, 0u);
            ls.scratch_page_seen.assign(total_pages_, 0u);
            ls.scratch_pages.reserve(std::min<std::size_t>(cs_slots_, 4096u));
            ls.scratch_missing.reserve(4096u);
            ls.scratch_missing_sb_mask.assign(cs_slots_, 0u);
            ls.scratch_missing_slots.reserve(std::min<std::size_t>(cs_slots_, 4096u));
            ls.scratch_cells.reserve(8192u);
            ls.scratch_tail_cells.reserve(64u);
            ls.scratch_tok_off.reserve(64u);
            ls.scratch_step_miss_mask.assign(cs_slots_, 0u);
            ls.scratch_step_miss_slots.reserve(std::min<std::size_t>(cs_slots_, 4096u));
            ls.scratch_group_pids.reserve(4096u);
            ls.scratch_group_rows.reserve(4096u);
            ls.scratch_group_counts.reserve(4096u);
            ls.scratch_group_pid_off.reserve(16u);
            ls.scratch_ranked.reserve(2048u);
            ls.scratch_la_seen.assign(total_pages_, 0u);
            for (auto & cb : ls.cb_ring) {
                cb.inplace_wr_rows.assign(1u, static_cast<std::int64_t>(cfg_.cs_size));
                cb.valid = false;
            }

            queue_reset(ls);
            il_to_dense_[ls.il] = i;
        }
    } catch (const std::exception & e) {
        layers_.clear();
        il_to_dense_.clear();
        init_error_ = std::string("StreamingKvPool Host HS allocation failed: ") + e.what();
        return;
    }

    host_hs_reserved_bytes_ = total_hs_bytes;
    ahead_seen_epoch_.assign(total_pages_, 0u);
    ahead_seen_sb_.assign(total_pages_, 0u);
    ahead_entries_.reserve(4096u);
    profile_enabled_ = cfg_.profile_explicit
        ? cfg_.profile_enabled
        : (cfg_.profile_enabled || parse_bool_env("PPR_STREAM_KV_PROFILE"));
    const unsigned hw = std::thread::hardware_concurrency();
    max_worker_threads_ = (hw >= 16u) ? 7u : ((hw >= 8u) ? 3u : ((hw >= 4u) ? 1u : 0u));
    valid_ = true;
    stream_move_ops_ = make_builtin_kv_stream_move_ops("direct_merged_copy");
}

void StreamingKvPool::release_gpu_staging() noexcept {
    drain_ahead_pack();
    gpu_scatter_ready_ = false;
    stage_cap_rows_ = 0;
    wr_cap_rows_ = 0;
    gpu_stage_k_ = nullptr;
    gpu_stage_v_ = nullptr;
    gpu_wr_k_ = nullptr;
    gpu_wr_v_ = nullptr;
    gpu_wr_seq_idxs_ = nullptr;
    gpu_wr_k_f16_alias_ = nullptr;
    gpu_wr_v_f16_alias_ = nullptr;
    pinned_k_ptr_[0] = nullptr;
    pinned_k_ptr_[1] = nullptr;
    pinned_v_ptr_[0] = nullptr;
    pinned_v_ptr_[1] = nullptr;
    now_pinned_idx_ = 0u;
    for (auto & ls : layers_) {
        ls.cs_k_f16_alias = nullptr;
        ls.cs_v_f16_alias = nullptr;
    }
    if (gpu_stage_buf_) {
        ggml_backend_buffer_free(gpu_stage_buf_);
        gpu_stage_buf_ = nullptr;
    }
    if (pinned_stage_buf_) {
        ggml_backend_buffer_free(pinned_stage_buf_);
        pinned_stage_buf_ = nullptr;
    }
    if (stage_ctx_) {
        ggml_free(stage_ctx_);
        stage_ctx_ = nullptr;
    }
    if (alias_ctx_) {
        ggml_free(alias_ctx_);
        alias_ctx_ = nullptr;
    }
    fallback_stage_k_[0].clear();
    fallback_stage_k_[1].clear();
    fallback_stage_v_[0].clear();
    fallback_stage_v_[1].clear();
}

StreamingKvPool::~StreamingKvPool() {
    drain_ahead_pack();
    drain_predecode();
    stop_workers();
    if (valid_ && sync_steps_.load(std::memory_order_relaxed) > 0ULL) {
        log_summary();
    }
    release_gpu_staging();
}

std::uint32_t StreamingKvPool::safe_prefill_ubatch_limit(std::uint64_t device_free_vram_bytes,
                                                         std::uint64_t device_total_vram_bytes,
                                                         bool fused_kv_rows,
                                                         std::uint32_t sel_group) const noexcept {
    const std::uint64_t free_b  = device_free_vram_bytes  > 0ULL ? device_free_vram_bytes  : bound_dev_free_vram_bytes_;
    const std::uint64_t total_b = device_total_vram_bytes > 0ULL ? device_total_vram_bytes : bound_dev_total_vram_bytes_;

    const std::uint32_t q_sub = safe_attn_q_subchunk(fused_kv_rows ? sel_group : 0u);
    if (!valid_ || q_sub == 0u) {
        return 0u;
    }
    const std::uint64_t kpool = std::max<std::uint64_t>(1ULL, cfg_.native_block_tokens);
    const std::uint64_t n_pool = std::max<std::uint64_t>(1ULL, static_cast<std::uint64_t>(cfg_.kv_size) / kpool);
    const std::uint64_t mask_bytes = fused_kv_rows
        ? 0ULL
        : static_cast<std::uint64_t>(cfg_.cs_size) * static_cast<std::uint64_t>(q_sub) * 2ULL;

    // Keep Prefill indexer + activation compute workspace within a small fraction of device VRAM
    // so large -c (e.g. 512K) never steals excessive MoE residency on any discrete or integrated GPU.
    std::uint64_t ws_budget = 0ULL;
    if (total_b > 0ULL && free_b > 0ULL) {
        ws_budget = std::min<std::uint64_t>(total_b / 32ULL, free_b / 16ULL);
    } else if (total_b > 0ULL) {
        ws_budget = total_b / 32ULL;
    } else if (free_b > 0ULL) {
        ws_budget = free_b / 16ULL;
    }

    constexpr std::uint32_t kMaxSubchunks = 64u;
    constexpr std::uint32_t kCandidates[4] = { 512u, 256u, 128u, 64u };
    for (std::uint32_t cand : kCandidates) {
        const std::uint32_t subchunks = (cand + q_sub - 1u) / std::max<std::uint32_t>(1u, q_sub);
        if (subchunks > kMaxSubchunks) {
            continue;
        }
        if (ws_budget > 0ULL) {
            // Indexer score(F32 4B) + pool_mask(F16 2B) + top_k/sort scratch(~6B) + ~256 KiB/tok activations.
            const std::uint64_t est_ws = n_pool * static_cast<std::uint64_t>(cand) * 12ULL +
                                         static_cast<std::uint64_t>(cand) * (256ULL << 10) +
                                         mask_bytes;
            if (est_ws > ws_budget) {
                continue;
            }
        }
        return cand;
    }
    return 64u;
}

std::uint32_t StreamingKvPool::safe_attn_q_subchunk(std::uint32_t sel_group) const noexcept {
    if (!valid_) {
        return 0u;
    }
    const std::uint32_t base_slots = min_streaming_single_query_slots(
        cfg_.native_block_tokens, cfg_.indexer_top_k);
    // After non-tail seq_rm, a kpool-cell pool can straddle up to kpool management pages (especially at G=4).
    const std::uint32_t frag_mult = non_tail_fragmented_
        ? std::max<std::uint32_t>(1u, std::min<std::uint32_t>(cfg_.native_block_tokens, 2u + (cfg_.page_tokens <= cfg_.native_block_tokens ? 2u : 0u)))
        : 1u;
    const std::uint32_t max_pages_per_tok =
        (base_slots > 1u ? (base_slots - 1u) * frag_mult : 1u) + 1u;
    if (cs_slots_ < max_pages_per_tok) {
        return (cs_slots_ >= base_slots) ? 1u : 0u;
    }
    std::uint32_t raw = cs_slots_ / max_pages_per_tok;
    if (sel_group > 1u && raw >= sel_group) {
        raw = (raw / sel_group) * sel_group;
    }
    return raw;
}

bool StreamingKvPool::has_layer(std::int32_t il) const noexcept {
    return il_to_dense_.find(il) != il_to_dense_.end();
}

void StreamingKvPool::bind_layer_tensors(std::int32_t il, ggml_tensor * cs_k, ggml_tensor * cs_v) {
    const auto it = il_to_dense_.find(il);
    if (it == il_to_dense_.end()) {
        return;
    }
    layers_[it->second].cs_k = cs_k;
    layers_[it->second].cs_v = cs_v;
}

void StreamingKvPool::bind_upload_backend(ggml_backend_t backend, std::uint32_t max_wr_rows) {
    release_gpu_staging();
    upload_backend_ = backend;
    bound_dev_free_vram_bytes_ = 0;
    bound_dev_total_vram_bytes_ = 0;
    if (!backend || !valid_ || layers_.empty()) {
        return;
    }
    if (auto * dev = ggml_backend_get_device(backend)) {
        std::size_t f_b = 0, t_b = 0;
        ggml_backend_dev_memory(dev, &f_b, &t_b);
        bound_dev_free_vram_bytes_  = static_cast<std::uint64_t>(f_b);
        bound_dev_total_vram_bytes_ = static_cast<std::uint64_t>(t_b);
    }

    auto * default_buft = ggml_backend_get_default_buffer_type(backend);
    if (!default_buft) {
        if (!stream_move_ops_frozen_) {
            stream_move_ops_ = make_builtin_kv_stream_move_ops("direct_merged_copy");
            stream_move_ops_frozen_ = true;
        }
        return;
    }

    // Verify all QSA layers share compatible GPU buffers, even byte widths (F16 raw-byte scatter),
    // uniform row bytes & K/V types/widths, and the +1 dump row at index cs_size.
    const ggml_type wr_type_k = layers_.front().cs_k ? layers_.front().cs_k->type : GGML_TYPE_COUNT;
    const ggml_type wr_type_v = layers_.front().cs_v ? layers_.front().cs_v->type : GGML_TYPE_COUNT;
    const std::int64_t wr_embd_k = layers_.front().cs_k ? layers_.front().cs_k->ne[0] : 0;
    const std::int64_t wr_embd_v = layers_.front().cs_v ? layers_.front().cs_v->ne[0] : 0;
    // Vulkan's set_rows_f16_f16_i64 shader (copy_to_quant.comp) executes float16_t(float(src)),
    // canonicalizing FP16 NaN bit patterns (0x7C01..0x7FFF / 0xFC01..0xFFFF) and flushing subnormals,
    // which silently corrupts raw Q8_0 / Q4_0 / BF16 bytes aliased as F16. Restrict F16 raw-byte alias
    // scatter on Vulkan strictly to native GGML_TYPE_F16 K/V (other types fall back cleanly to direct
    // coalesced upload_range + typed set_rows).
    const char * be_name = ggml_backend_name(backend);
    const bool is_vulkan_backend = (be_name != nullptr) &&
        (std::strncmp(be_name, "Vulkan", 6) == 0 || std::strncmp(be_name, "vulkan", 6) == 0);
    const bool is_metal_backend = (be_name != nullptr) &&
        (std::strncmp(be_name, "Metal", 5) == 0 || std::strncmp(be_name, "metal", 5) == 0);
    auto freeze_direct_fallback = [&]() noexcept {
        if (!stream_move_ops_frozen_) {
            stream_move_ops_ = make_builtin_kv_stream_move_ops(
                is_metal_backend ? "metal_shared_direct" : "direct_merged_copy");
            stream_move_ops_frozen_ = true;
        }
    };
    if (is_vulkan_backend && (wr_type_k != GGML_TYPE_F16 || wr_type_v != GGML_TYPE_F16)) {
        freeze_direct_fallback();
        return;
    }
    for (const auto & ls : layers_) {
        if (!ls.cs_k || !ls.cs_v || !ls.cs_k->buffer || !ls.cs_v->buffer ||
            !ls.cs_k->data || !ls.cs_v->data) {
            freeze_direct_fallback();
            return;
        }
        if ((ls.k_row_bytes % 2u) != 0u || (ls.v_row_bytes % 2u) != 0u ||
            ls.k_row_bytes != max_k_row_bytes_ || ls.v_row_bytes != max_v_row_bytes_) {
            freeze_direct_fallback();
            return;
        }
        if (ls.cs_k->type != wr_type_k || ls.cs_v->type != wr_type_v ||
            ls.cs_k->ne[0] != wr_embd_k || ls.cs_v->ne[0] != wr_embd_v ||
            wr_embd_k <= 0 || wr_embd_v <= 0) {
            freeze_direct_fallback();
            return;
        }
        if (ls.cs_k->ne[1] < static_cast<std::int64_t>(cfg_.cs_size) + 1 ||
            ls.cs_v->ne[1] < static_cast<std::int64_t>(cfg_.cs_size) + 1) {
            freeze_direct_fallback();
            return;
        }
        if (ggml_backend_buffer_get_type(ls.cs_k->buffer) != default_buft ||
            ggml_backend_buffer_get_type(ls.cs_v->buffer) != default_buft) {
            freeze_direct_fallback();
            return;
        }
    }

    const std::uint32_t q_sub = safe_attn_q_subchunk(8u);
    const std::uint32_t per_tok_bound = cfg_.indexer_top_k + std::max<std::uint32_t>(4u, cfg_.native_block_tokens);
    const std::uint32_t wanted_cap = std::max<std::uint32_t>(2304u, q_sub * per_tok_bound);
    stage_cap_rows_ = std::min<std::uint32_t>(cfg_.cs_size, std::min<std::uint32_t>(8192u, wanted_cap));
    wr_cap_rows_ = std::max<std::uint32_t>(512u, max_wr_rows);

    const std::int64_t k_halfs = static_cast<std::int64_t>(max_k_row_bytes_ / 2u);
    const std::int64_t v_halfs = static_cast<std::int64_t>(max_v_row_bytes_ / 2u);

    // 1. Allocate shared GPU staging + fused write scratch tensors (reused sequentially across QSA layers).
    {
        ggml_init_params p{ ggml_tensor_overhead() * 8 + 4096, nullptr, true };
        stage_ctx_ = ggml_init(p);
        if (!stage_ctx_) {
            release_gpu_staging();
            return;
        }
        gpu_stage_k_ = ggml_new_tensor_2d(stage_ctx_, GGML_TYPE_F16, k_halfs, stage_cap_rows_);
        gpu_stage_v_ = ggml_new_tensor_2d(stage_ctx_, GGML_TYPE_F16, v_halfs, stage_cap_rows_);
        gpu_wr_k_ = ggml_new_tensor_2d(stage_ctx_, wr_type_k, wr_embd_k, wr_cap_rows_);
        gpu_wr_v_ = ggml_new_tensor_2d(stage_ctx_, wr_type_v, wr_embd_v, wr_cap_rows_);
        gpu_wr_seq_idxs_ = ggml_new_tensor_1d(stage_ctx_, GGML_TYPE_I64, wr_cap_rows_);
        ggml_set_name(gpu_stage_k_, "ppr_stream_stage_k");
        ggml_set_name(gpu_stage_v_, "ppr_stream_stage_v");
        ggml_set_name(gpu_wr_k_, "ppr_stream_wr_k");
        ggml_set_name(gpu_wr_v_, "ppr_stream_wr_v");
        ggml_set_name(gpu_wr_seq_idxs_, "ppr_stream_wr_idxs");
        gpu_stage_buf_ = ggml_backend_alloc_ctx_tensors(stage_ctx_, backend);
        if (!gpu_stage_buf_) {
            release_gpu_staging();
            return;
        }
        std::vector<std::int64_t> seq_vals(wr_cap_rows_);
        for (std::uint32_t i = 0; i < wr_cap_rows_; ++i) {
            seq_vals[i] = static_cast<std::int64_t>(i);
        }
        ggml_backend_tensor_set(
            gpu_wr_seq_idxs_, seq_vals.data(), 0, seq_vals.size() * sizeof(std::int64_t));
    }

    // 2. Create F16 raw-byte alias headers pointing directly to each layer's GPU CS K/V buffer
    //    and the shared fused write scratch buffers (enables exact raw-byte decode in-place copy).
    {
        ggml_init_params p{ ggml_tensor_overhead() * (layers_.size() * 2 + 8) + 4096, nullptr, true };
        alias_ctx_ = ggml_init(p);
        if (!alias_ctx_) {
            release_gpu_staging();
            return;
        }
        const std::int64_t alloc_rows = static_cast<std::int64_t>(cfg_.cs_size) + 1;
        for (auto & ls : layers_) {
            ls.cs_k_f16_alias = ggml_new_tensor_2d(alias_ctx_, GGML_TYPE_F16, k_halfs, alloc_rows);
            ls.cs_v_f16_alias = ggml_new_tensor_2d(alias_ctx_, GGML_TYPE_F16, v_halfs, alloc_rows);
            ls.cs_k_f16_alias->buffer = ls.cs_k->buffer;
            ls.cs_k_f16_alias->data   = ls.cs_k->data;
            ls.cs_v_f16_alias->buffer = ls.cs_v->buffer;
            ls.cs_v_f16_alias->data   = ls.cs_v->data;
            ggml_format_name(ls.cs_k_f16_alias, "ppr_stream_cs_k_f16_l%d", ls.il);
            ggml_format_name(ls.cs_v_f16_alias, "ppr_stream_cs_v_f16_l%d", ls.il);
        }
        gpu_wr_k_f16_alias_ = ggml_new_tensor_2d(alias_ctx_, GGML_TYPE_F16, k_halfs, wr_cap_rows_);
        gpu_wr_v_f16_alias_ = ggml_new_tensor_2d(alias_ctx_, GGML_TYPE_F16, v_halfs, wr_cap_rows_);
        gpu_wr_k_f16_alias_->buffer = gpu_wr_k_->buffer;
        gpu_wr_k_f16_alias_->data   = gpu_wr_k_->data;
        gpu_wr_v_f16_alias_->buffer = gpu_wr_v_->buffer;
        gpu_wr_v_f16_alias_->data   = gpu_wr_v_->data;
        ggml_set_name(gpu_wr_k_f16_alias_, "ppr_stream_wr_k_f16");
        ggml_set_name(gpu_wr_v_f16_alias_, "ppr_stream_wr_v_f16");
    }

    // 3. Allocate Double-Buffered Pinned Host Staging (ping-pong NOW/AHEAD, zero extra VRAM).
    const std::size_t stage_k_bytes = static_cast<std::size_t>(stage_cap_rows_) * static_cast<std::size_t>(max_k_row_bytes_);
    const std::size_t stage_v_bytes = static_cast<std::size_t>(stage_cap_rows_) * static_cast<std::size_t>(max_v_row_bytes_);
    const std::size_t wr_bytes =
        static_cast<std::size_t>(wr_cap_rows_) * static_cast<std::size_t>(max_k_row_bytes_ + max_v_row_bytes_) +
        static_cast<std::size_t>(wr_cap_rows_) * sizeof(std::int64_t);
    const std::size_t stage_k_aligned = (stage_k_bytes + 4095u) & ~static_cast<std::size_t>(4095u);
    const std::size_t stage_v_aligned = (stage_v_bytes + 4095u) & ~static_cast<std::size_t>(4095u);
    const std::size_t single_stage_bytes = stage_k_aligned + stage_v_aligned;
    const std::size_t total_pinned = 2u * single_stage_bytes;
    bool pinned_ok = false;
    if (auto * dev = ggml_backend_get_device(backend)) {
        if (auto * host_buft = ggml_backend_dev_host_buffer_type(dev)) {
            pinned_stage_buf_ = ggml_backend_buft_alloc_buffer(host_buft, total_pinned);
            if (pinned_stage_buf_ && ggml_backend_buffer_get_base(pinned_stage_buf_)) {
                auto * base = static_cast<std::uint8_t *>(ggml_backend_buffer_get_base(pinned_stage_buf_));
                pinned_k_ptr_[0] = base;
                pinned_v_ptr_[0] = base + stage_k_aligned;
                pinned_k_ptr_[1] = base + single_stage_bytes;
                pinned_v_ptr_[1] = base + single_stage_bytes + stage_k_aligned;
                pinned_ok = true;
            }
        }
    }
    if (!pinned_ok) {
        if (pinned_stage_buf_) {
            ggml_backend_buffer_free(pinned_stage_buf_);
            pinned_stage_buf_ = nullptr;
        }
        for (int b = 0; b < 2; ++b) {
            fallback_stage_k_[b].resize(stage_k_bytes, 0u);
            fallback_stage_v_[b].resize(stage_v_bytes, 0u);
            pinned_k_ptr_[b] = fallback_stage_k_[b].data();
            pinned_v_ptr_[b] = fallback_stage_v_[b].data();
        }
    }
    now_pinned_idx_ = 0u;

    gpu_scatter_ready_ = true;
    if (!stream_move_ops_frozen_) {
        stream_move_ops_ = make_builtin_kv_stream_move_ops("packed_h2d_gpu_scatter");
        stream_move_ops_frozen_ = true;
    }
    std::fprintf(stderr,
                 "[ppr-stream-kv] packed_h2d_scatter=on pinned_host=%d stage_rows=%u wr_rows=%u stage_vram=%.2f MiB\n",
                 pinned_ok ? 1 : 0,
                 stage_cap_rows_,
                 wr_cap_rows_,
                 static_cast<double>(stage_k_bytes + stage_v_bytes + wr_bytes) / (1024.0 * 1024.0));
}

std::uint32_t StreamingKvPool::scatter_rows_for_subchunk(std::uint32_t cnt, std::uint32_t n_sel) const noexcept {
    if (stream_move_ops_.compute_scatter_rows != nullptr) {
        return stream_move_ops_.compute_scatter_rows(&stream_move_ops_, stage_cap_rows_, cnt, n_sel);
    }
    if (!gpu_scatter_ready_ || stage_cap_rows_ == 0u) {
        return 0u;
    }
    const std::uint32_t eff_cnt = std::max<std::uint32_t>(1u, cnt);
    const std::uint32_t per_tok = align_up_u32(std::max<std::uint32_t>(n_sel, 256u), 256u);
    const std::uint64_t want = static_cast<std::uint64_t>(eff_cnt) * static_cast<std::uint64_t>(per_tok);
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(stage_cap_rows_, want));
}

ggml_tensor * StreamingKvPool::layer_cs_k_f16_alias(std::int32_t il) const noexcept {
    const auto it = il_to_dense_.find(il);
    return (it == il_to_dense_.end()) ? nullptr : layers_[it->second].cs_k_f16_alias;
}

ggml_tensor * StreamingKvPool::layer_cs_v_f16_alias(std::int32_t il) const noexcept {
    const auto it = il_to_dense_.find(il);
    return (it == il_to_dense_.end()) ? nullptr : layers_[it->second].cs_v_f16_alias;
}

std::uint64_t StreamingKvPool::layer_k_row_bytes(std::int32_t il) const noexcept {
    const auto it = il_to_dense_.find(il);
    return (it == il_to_dense_.end()) ? 0ULL : layers_[it->second].k_row_bytes;
}

std::uint64_t StreamingKvPool::layer_v_row_bytes(std::int32_t il) const noexcept {
    const auto it = il_to_dense_.find(il);
    return (it == il_to_dense_.end()) ? 0ULL : layers_[it->second].v_row_bytes;
}

void StreamingKvPool::queue_reset(LayerState & ls) noexcept {
    ls.free_slots.clear();
    ls.free_slots.reserve(cs_slots_);
    // Push in reverse so pop_back() yields slots 0, 1, 2, ... linearly (identity mapping for n_kv <= cs_size).
    for (std::int32_t s = static_cast<std::int32_t>(cs_slots_) - 1; s >= 0; --s) {
        ls.free_slots.push_back(s);
    }
    std::fill(ls.page_to_slot.begin(), ls.page_to_slot.end(), -1);
    std::fill(ls.slot_to_page.begin(), ls.slot_to_page.end(), -1);
    std::fill(ls.slot_row_valid_mask.begin(), ls.slot_row_valid_mask.end(), 0u);
    std::fill(ls.slot_pin_gen.begin(), ls.slot_pin_gen.end(), 0ULL);
    std::fill(ls.slot_lookahead_gen.begin(), ls.slot_lookahead_gen.end(), 0ULL);
    std::fill(ls.q_prev.begin(), ls.q_prev.end(), -1);
    std::fill(ls.q_next.begin(), ls.q_next.end(), -1);
    std::fill(ls.slot_queue.begin(), ls.slot_queue.end(), QueueId::none);
    std::fill(ls.slot_freq.begin(), ls.slot_freq.end(), 0u);
    ls.prob_head = -1;
    ls.prob_tail = -1;
    ls.prob_size = 0;
    ls.prot_head = -1;
    ls.prot_tail = -1;
    ls.prot_size = 0;
}

void StreamingKvPool::queue_detach(LayerState & ls, std::int32_t slot) noexcept {
    const QueueId q = ls.slot_queue[slot];
    if (q == QueueId::none) {
        return;
    }
    std::int32_t & head = (q == QueueId::probation) ? ls.prob_head : ls.prot_head;
    std::int32_t & tail = (q == QueueId::probation) ? ls.prob_tail : ls.prot_tail;
    std::uint32_t & sz  = (q == QueueId::probation) ? ls.prob_size : ls.prot_size;

    const std::int32_t p = ls.q_prev[slot];
    const std::int32_t n = ls.q_next[slot];
    if (p >= 0) {
        ls.q_next[p] = n;
    } else if (head == slot) {
        head = n;
    }
    if (n >= 0) {
        ls.q_prev[n] = p;
    } else if (tail == slot) {
        tail = p;
    }
    ls.q_prev[slot] = -1;
    ls.q_next[slot] = -1;
    ls.slot_queue[slot] = QueueId::none;
    if (sz > 0u) {
        --sz;
    }
}

void StreamingKvPool::queue_push_front(LayerState & ls, std::int32_t slot, QueueId q) noexcept {
    std::int32_t & head = (q == QueueId::probation) ? ls.prob_head : ls.prot_head;
    std::int32_t & tail = (q == QueueId::probation) ? ls.prob_tail : ls.prot_tail;
    std::uint32_t & sz  = (q == QueueId::probation) ? ls.prob_size : ls.prot_size;

    ls.q_prev[slot] = -1;
    ls.q_next[slot] = head;
    if (head >= 0) {
        ls.q_prev[head] = slot;
    } else {
        tail = slot;
    }
    head = slot;
    ls.slot_queue[slot] = q;
    ++sz;
}

void StreamingKvPool::queue_touch_hit(LayerState & ls,
                                      std::int32_t slot,
                                      std::uint32_t logical_page,
                                      std::uint64_t & local_promotions) noexcept {
    const bool is_sink = (logical_page < kAttentionSinkPages);
    if (ls.slot_queue[slot] == QueueId::probation) {
        // S3-FIFO / 2Q: a second access promotes out of Probation directly into Protected!
        queue_detach(ls, slot);
        ls.slot_freq[slot] = is_sink ? 3u : 1u;
        queue_push_front(ls, slot, QueueId::protected_q);
        ++local_promotions;
        return;
    }
    if (is_sink) {
        ls.slot_freq[slot] = 3u;
    } else if (ls.slot_freq[slot] < 3u) {
        ++ls.slot_freq[slot];
    }
    if (ls.slot_queue[slot] == QueueId::protected_q && ls.prot_head == slot) {
        return;
    }
    queue_detach(ls, slot);
    queue_push_front(ls, slot, QueueId::protected_q);
}

std::int32_t StreamingKvPool::pick_victim_from_queue(
    LayerState & ls,
    QueueId q,
    bool allow_lookahead,
    std::uint32_t max_rotations,
    EvictCursors & ec) noexcept {
    if (!allow_lookahead) {
        std::int32_t & cur_ref = (q == QueueId::probation) ? ec.prob_no_la : ec.prot_no_la;
        std::int32_t & rev_ref = (q == QueueId::probation) ? ec.prob_revive_no_la : ec.prot_revive_no_la;
        if (cur_ref < 0 && rev_ref >= 0) {
            cur_ref = rev_ref;
            rev_ref = -1;
        }
        std::int32_t cur = cur_ref;
        std::uint32_t rotations = 0u;
        while (cur >= 0) {
            const std::int32_t prev = ls.q_prev[cur];
            if (ls.slot_pin_gen[cur] == ls.step_gen) {
                cur = prev;
                continue;
            }
            if (ls.slot_lookahead_gen[cur] == ls.step_gen) {
                ++ec.local_la_avoids;
                cur = prev;
                continue;
            }
            if (rotations < max_rotations && ls.slot_freq[cur] > 0u) {
                ++rotations;
                ec.la_inited = false;
                if (q == QueueId::probation) {
                    queue_detach(ls, cur);
                    ls.slot_freq[cur] = 0u;
                    queue_push_front(ls, cur, QueueId::protected_q);
                    ++ec.local_promotions;
                    if (ec.prot_no_la < 0 && ec.prot_revive_no_la < 0) {
                        ec.prot_revive_no_la = cur;
                    }
                } else {
                    --ls.slot_freq[cur];
                    queue_detach(ls, cur);
                    queue_push_front(ls, cur, QueueId::protected_q);
                    if (prev < 0 && ec.prot_revive_no_la < 0) {
                        ec.prot_revive_no_la = cur;
                    }
                }
                cur = prev;
                continue;
            }
            cur_ref = prev;
            ec.la_inited = false;
            return cur;
        }
        cur_ref = -1;
        return -1;
    }

    // Pass B (allow_lookahead == true, max_rotations == 0): lazy O(N) tail cursor.
    if (!ec.la_inited) {
        ec.prob_la = ls.prob_tail;
        ec.prot_la = ls.prot_tail;
        ec.la_inited = true;
    }
    std::int32_t & cur_ref = (q == QueueId::probation) ? ec.prob_la : ec.prot_la;
    std::int32_t cur = cur_ref;
    std::uint32_t rotations = 0u;
    while (cur >= 0) {
        const std::int32_t prev = ls.q_prev[cur];
        if (ls.slot_pin_gen[cur] == ls.step_gen) {
            cur = prev;
            continue;
        }
        if (rotations < max_rotations && ls.slot_freq[cur] > 0u) {
            ++rotations;
            if (q == QueueId::probation) {
                queue_detach(ls, cur);
                ls.slot_freq[cur] = 0u;
                queue_push_front(ls, cur, QueueId::protected_q);
                ++ec.local_promotions;
            } else {
                --ls.slot_freq[cur];
                queue_detach(ls, cur);
                queue_push_front(ls, cur, QueueId::protected_q);
            }
            cur = prev;
            continue;
        }
        cur_ref = prev;
        if (ec.prob_revive_no_la == cur) {
            ec.prob_revive_no_la = -1;
        }
        if (ec.prot_revive_no_la == cur) {
            ec.prot_revive_no_la = -1;
        }
        return cur;
    }
    cur_ref = -1;
    return -1;
}

std::int32_t StreamingKvPool::alloc_or_evict_slot(LayerState & ls,
                                                  std::uint32_t logical_page,
                                                  EvictCursors & ec,
                                                  bool & evicted_out) noexcept {
    evicted_out = false;
    std::int32_t slot = -1;
    if (!ls.free_slots.empty()) {
        slot = ls.free_slots.back();
        ls.free_slots.pop_back();
    } else {
        // S3-FIFO / 2Q + ubatch lookahead protection:
        //   Pass A: avoid evicting any slot needed by upcoming tokens in this ubatch.
        //   Pass B: fallback if all unpinned slots are marked lookahead (never evict step-pinned slots).
        const QueueId first_q = (ls.prob_size >= prob_target_slots_ || ls.prot_size == 0u)
            ? QueueId::probation
            : QueueId::protected_q;
        const QueueId second_q = (first_q == QueueId::probation) ? QueueId::protected_q : QueueId::probation;

        for (int pass = 0; pass < 2 && slot < 0; ++pass) {
            const bool allow_la = (pass == 1);
            const std::uint32_t rot_budget = (pass == 0) ? kMaxSecondChanceRotations : 0u;
            slot = pick_victim_from_queue(ls, first_q, allow_la, rot_budget, ec);
            if (slot < 0) {
                slot = pick_victim_from_queue(ls, second_q, allow_la, rot_budget, ec);
            }
            // P3-3: If first_q was protected_q (exhausted) and second_q (probation) promoted a
            // non-lookahead slot into protected_q (setting ec.prot_revive_no_la), retry protected_q
            // in Pass 0 before falling back to evicting lookahead-protected pages in Pass 1.
            if (slot < 0 && !allow_la && first_q == QueueId::protected_q && ec.prot_revive_no_la >= 0) {
                slot = pick_victim_from_queue(ls, QueueId::protected_q, false, rot_budget, ec);
            }
        }
        if (slot < 0) {
            return -1; // All CS slots are pinned in this step (overflow!)
        }
        queue_detach(ls, slot);
        const std::int32_t old_page = ls.slot_to_page[slot];
        if (old_page >= 0 && static_cast<std::uint32_t>(old_page) < total_pages_) {
            ls.page_to_slot[old_page] = -1;
        }
        evicted_out = true;
    }

    const bool is_sink = (logical_page < kAttentionSinkPages);
    ls.slot_to_page[slot] = static_cast<std::int32_t>(logical_page);
    ls.page_to_slot[logical_page] = slot;
    ls.slot_row_valid_mask[slot] = 0u;
    ls.slot_pin_gen[slot] = ls.step_gen;
    ls.slot_freq[slot] = is_sink ? 3u : 0u;
    ++ls.slot_epoch[slot];
    // Attention sink pages enter Protected directly; ordinary scan/new pages enter Probation.
    queue_push_front(ls, slot, is_sink ? QueueId::protected_q : QueueId::probation);
    return slot;
}

void StreamingKvPool::clear_all(bool zero_host_data) noexcept {
    drain_ahead_pack();
    drain_predecode();
    for (auto & ls : layers_) {
        queue_reset(ls);
        ++ls.slot_gen;
        for (auto & cb : ls.cb_ring) {
            cb.valid = false;
        }
        if (zero_host_data) {
            ++ls.host_ver;
            if (!ls.host_k.empty()) {
                std::memset(ls.host_k.data(), 0, ls.host_k.size());
            }
            if (!ls.host_v.empty()) {
                std::memset(ls.host_v.data(), 0, ls.host_v.size());
            }
        }
    }
    max_written_cell_ = 0;
    non_tail_fragmented_ = cfg_.multi_seq;
    step_error_.store(false, std::memory_order_relaxed);
    clear_step_data();
}

void StreamingKvPool::drain_workers() noexcept {
    drain_ahead_pack();
    drain_predecode();
}

void StreamingKvPool::zero_host_cell_range(std::int32_t il, std::uint32_t c_begin, std::uint32_t c_end) noexcept {
    drain_workers();
    const auto it = il_to_dense_.find(il);
    if (it == il_to_dense_.end() || c_begin >= cfg_.kv_size || c_begin >= c_end) {
        return;
    }
    auto & ls = layers_[it->second];
    ++ls.host_ver;
    const std::uint32_t end_clamped = std::min<std::uint32_t>(c_end, cfg_.kv_size);
    const std::size_t n_cells = static_cast<std::size_t>(end_clamped - c_begin);
    std::memset(ls.host_k.data() + static_cast<std::size_t>(c_begin) * static_cast<std::size_t>(ls.k_row_bytes),
                0, n_cells * static_cast<std::size_t>(ls.k_row_bytes));
    std::memset(ls.host_v.data() + static_cast<std::size_t>(c_begin) * static_cast<std::size_t>(ls.v_row_bytes),
                0, n_cells * static_cast<std::size_t>(ls.v_row_bytes));
}

void StreamingKvPool::zero_host_cells(std::int32_t il, const std::uint32_t * cells, std::size_t n_cells) noexcept {
    drain_workers();
    const auto it = il_to_dense_.find(il);
    if (it == il_to_dense_.end() || !cells || n_cells == 0u) {
        return;
    }
    auto & ls = layers_[it->second];
    ++ls.host_ver;
    for (std::size_t i = 0; i < n_cells; ++i) {
        const std::uint32_t c = cells[i];
        if (c >= cfg_.kv_size) {
            continue;
        }
        std::memset(ls.host_k.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(ls.k_row_bytes),
                    0, static_cast<std::size_t>(ls.k_row_bytes));
        std::memset(ls.host_v.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(ls.v_row_bytes),
                    0, static_cast<std::size_t>(ls.v_row_bytes));
    }
}

bool StreamingKvPool::read_host_k_range(std::int32_t il, std::uint32_t cell_begin, std::uint32_t n_cells,
                                        const std::uint8_t *& ptr_out, std::size_t & bytes_out) const noexcept {
    ptr_out = nullptr;
    bytes_out = 0;
    const auto it = il_to_dense_.find(il);
    if (it == il_to_dense_.end() || cell_begin > cfg_.kv_size || n_cells > cfg_.kv_size - cell_begin) {
        return false;
    }
    const auto & ls = layers_[it->second];
    bytes_out = static_cast<std::size_t>(n_cells) * static_cast<std::size_t>(ls.k_row_bytes);
    ptr_out = ls.host_k.data() + static_cast<std::size_t>(cell_begin) * static_cast<std::size_t>(ls.k_row_bytes);
    return true;
}

bool StreamingKvPool::read_host_v_range(std::int32_t il, std::uint32_t cell_begin, std::uint32_t n_cells,
                                        const std::uint8_t *& ptr_out, std::size_t & bytes_out) const noexcept {
    ptr_out = nullptr;
    bytes_out = 0;
    const auto it = il_to_dense_.find(il);
    if (it == il_to_dense_.end() || cell_begin > cfg_.kv_size || n_cells > cfg_.kv_size - cell_begin) {
        return false;
    }
    const auto & ls = layers_[it->second];
    bytes_out = static_cast<std::size_t>(n_cells) * static_cast<std::size_t>(ls.v_row_bytes);
    ptr_out = ls.host_v.data() + static_cast<std::size_t>(cell_begin) * static_cast<std::size_t>(ls.v_row_bytes);
    return true;
}

bool StreamingKvPool::write_host_k_range(std::int32_t il, std::uint32_t cell_begin, std::uint32_t n_cells,
                                         std::uint8_t *& ptr_out, std::size_t & bytes_out) noexcept {
    drain_workers();
    ptr_out = nullptr;
    bytes_out = 0;
    const auto it = il_to_dense_.find(il);
    if (it == il_to_dense_.end() || cell_begin > cfg_.kv_size || n_cells > cfg_.kv_size - cell_begin) {
        return false;
    }
    auto & ls = layers_[it->second];
    ++ls.host_ver;
    bytes_out = static_cast<std::size_t>(n_cells) * static_cast<std::size_t>(ls.k_row_bytes);
    ptr_out = ls.host_k.data() + static_cast<std::size_t>(cell_begin) * static_cast<std::size_t>(ls.k_row_bytes);
    return true;
}

bool StreamingKvPool::write_host_v_range(std::int32_t il, std::uint32_t cell_begin, std::uint32_t n_cells,
                                         std::uint8_t *& ptr_out, std::size_t & bytes_out) noexcept {
    drain_workers();
    ptr_out = nullptr;
    bytes_out = 0;
    const auto it = il_to_dense_.find(il);
    if (it == il_to_dense_.end() || cell_begin > cfg_.kv_size || n_cells > cfg_.kv_size - cell_begin) {
        return false;
    }
    auto & ls = layers_[it->second];
    ++ls.host_ver;
    bytes_out = static_cast<std::size_t>(n_cells) * static_cast<std::size_t>(ls.v_row_bytes);
    ptr_out = ls.host_v.data() + static_cast<std::size_t>(cell_begin) * static_cast<std::size_t>(ls.v_row_bytes);
    return true;
}

void StreamingKvPool::invalidate_cell_range(std::uint32_t c_begin, std::uint32_t c_end) noexcept {
    drain_workers();
    if (c_begin >= cfg_.kv_size || c_begin >= c_end) {
        return;
    }
    const std::uint32_t end_clamped = std::min<std::uint32_t>(c_end, cfg_.kv_size);
    if (end_clamped >= max_written_cell_) {
        max_written_cell_ = std::min<std::uint32_t>(max_written_cell_, c_begin);
    } else {
        non_tail_fragmented_ = true;
    }
    const std::uint32_t G = cfg_.page_tokens;
    for (auto & ls : layers_) {
        ++ls.slot_gen;
        for (std::uint32_t c = c_begin; c < end_clamped; ++c) {
            const std::uint32_t p = c / G;
            const std::uint32_t off = c % G;
            const std::int32_t s = ls.page_to_slot[p];
            if (s >= 0) {
                ls.slot_row_valid_mask[s] &= ~(1u << off);
            }
        }
    }
    seq_rm_invalidated_cells_.fetch_add(end_clamped - c_begin, std::memory_order_relaxed);
}

void StreamingKvPool::invalidate_cells(const std::uint32_t * cells, std::size_t n_cells) noexcept {
    drain_workers();
    if (!cells || n_cells == 0u) {
        return;
    }
    const std::uint32_t G = cfg_.page_tokens;
    std::uint64_t valid_cnt = 0;
    std::uint32_t min_c = UINT32_MAX;
    std::uint32_t max_c = 0u;
    std::uint32_t prev_c = 0u;
    bool is_strictly_contig_asc = true;
    for (auto & ls : layers_) {
        ++ls.slot_gen;
    }
    for (std::size_t i = 0; i < n_cells; ++i) {
        const std::uint32_t c = cells[i];
        if (c >= cfg_.kv_size) {
            continue;
        }
        if (valid_cnt == 0u) {
            min_c = c;
            max_c = c;
        } else {
            if (c != prev_c + 1u) {
                is_strictly_contig_asc = false;
            }
            if (c < min_c) min_c = c;
            if (c > max_c) max_c = c;
        }
        prev_c = c;
        ++valid_cnt;
        const std::uint32_t p = c / G;
        const std::uint32_t off = c % G;
        const std::uint32_t bit = ~(1u << off);
        for (auto & ls : layers_) {
            const std::int32_t s = ls.page_to_slot[p];
            if (s >= 0) {
                ls.slot_row_valid_mask[s] &= bit;
            }
        }
    }
    if (valid_cnt > 0u) {
        // P2-4: Distinguish contiguous tail truncation (e.g., prefix-cache trim > 32 tokens or
        // speculative rollback) from interior non-tail holes so normal tail truncation shrinks
        // max_written_cell_ instead of permanently locking non_tail_fragmented_ = true.
        bool is_contig_tail = false;
        if (max_written_cell_ == 0u) {
            is_contig_tail = true;
        } else if (min_c >= max_written_cell_) {
            is_contig_tail = true;
        } else if (max_c + 1u >= max_written_cell_) {
            const std::uint32_t need_tail = max_written_cell_ - min_c;
            if (is_strictly_contig_asc && valid_cnt >= static_cast<std::uint64_t>(need_tail)) {
                is_contig_tail = true;
            } else if (valid_cnt >= static_cast<std::uint64_t>(need_tail)) {
                try {
                    std::vector<std::uint8_t> covered(need_tail, 0u);
                    std::uint32_t cov_cnt = 0u;
                    for (std::size_t i = 0; i < n_cells; ++i) {
                        const std::uint32_t c = cells[i];
                        if (c >= min_c && c < max_written_cell_) {
                            const std::uint32_t idx = c - min_c;
                            if (covered[idx] == 0u) {
                                covered[idx] = 1u;
                                ++cov_cnt;
                            }
                        }
                    }
                    is_contig_tail = (cov_cnt == need_tail);
                } catch (...) {
                    is_contig_tail = false;
                }
            }
        }
        if (is_contig_tail) {
            if (min_c < max_written_cell_) {
                max_written_cell_ = min_c;
            }
        } else {
            non_tail_fragmented_ = true;
        }
        seq_rm_invalidated_cells_.fetch_add(valid_cnt, std::memory_order_relaxed);
    }
}

void StreamingKvPool::clear_step_data() noexcept {
    drain_ahead_pack();
    drain_predecode();
    step_has_write_ = false;
    step_has_kpool_ = false;
    ++step_meta_gen_;
    step_write_cells_.clear();
    step_pid_layout_.clear();
}

void StreamingKvPool::set_step_write_cells(const std::int64_t * cells, std::uint32_t n_tokens) {
    step_write_cells_.clear();
    if (!cells || n_tokens == 0) {
        step_has_write_ = false;
        return;
    }
    step_write_cells_.assign(cells, cells + n_tokens);
    for (std::uint32_t i = 0; i < n_tokens; ++i) {
        if (cells[i] >= 0) {
            const auto cu = static_cast<std::uint32_t>(cells[i]);
            if (cu + 1u > max_written_cell_) {
                max_written_cell_ = cu + 1u;
            }
        }
    }
    step_has_write_ = true;
}

void StreamingKvPool::set_step_kpool_meta(const std::int32_t * pool_idxs,
                                          std::uint32_t kpool,
                                          std::uint32_t n_pool,
                                          const std::int32_t * tail_idxs,
                                          std::uint32_t n_tail,
                                          std::uint32_t n_tokens,
                                          std::uint32_t n_kv) {
    drain_ahead_pack();
    drain_predecode();
    ++step_meta_gen_;
    step_kpool_ = kpool;
    step_n_pool_ = n_pool;
    step_n_tail_ = n_tail;
    step_n_tokens_ = n_tokens;
    step_n_kv_ = n_kv;
    if (pool_idxs && kpool > 0 && n_pool > 0) {
        step_pool_idxs_.assign(pool_idxs, pool_idxs + static_cast<std::size_t>(kpool) * n_pool);
        step_pid_layout_.resize(n_pool);
        const std::uint32_t G = std::max<std::uint32_t>(1u, cfg_.page_tokens);
        const std::uint32_t B = std::max<std::uint32_t>(1u, cfg_.native_block_tokens);
        const std::uint32_t eff_n_kv = std::min<std::uint32_t>(n_kv, cfg_.kv_size);
        const bool kpool_can_fast = (kpool > 0u && kpool <= 32u && kpool == B);
        const std::uint32_t base_mask = (kpool >= 32u) ? 0xFFFFFFFFu : ((1u << kpool) - 1u);
        for (std::uint32_t pid = 0u; pid < n_pool; ++pid) {
            const std::int32_t * members = step_pool_idxs_.data() + static_cast<std::size_t>(pid) * kpool;
            PidLayout pl{};
            const std::int32_t c0_i32 = members[0];
            if (c0_i32 >= 0 && static_cast<std::uint32_t>(c0_i32) < eff_n_kv) {
                const std::uint32_t c0 = static_cast<std::uint32_t>(c0_i32);
                const std::uint32_t p0 = c0 / G;
                pl.has_c0 = 1u;
                pl.c0_page = p0;
                if (kpool_can_fast &&
                    static_cast<std::uint64_t>(c0) + kpool <= eff_n_kv) {
                    const std::uint32_t off0 = c0 % G;
                    if ((off0 + kpool <= G) && ((off0 % B) == 0u)) {
                        bool contig = true;
                        for (std::uint32_t m = 1u; m < kpool; ++m) {
                            if (members[m] != c0_i32 + static_cast<std::int32_t>(m)) {
                                contig = false;
                                break;
                            }
                        }
                        if (contig) {
                            pl.fast_contig = 1u;
                            pl.page = p0;
                            pl.off0 = static_cast<std::uint8_t>(off0);
                            pl.subblock = static_cast<std::uint8_t>(off0 / B);
                            pl.row_mask = base_mask << off0;
                        }
                    }
                }
            }
            step_pid_layout_[pid] = pl;
        }
    } else {
        step_pool_idxs_.clear();
        step_pid_layout_.clear();
    }
    if (tail_idxs && n_tail > 0 && n_tokens > 0) {
        step_tail_idxs_.assign(tail_idxs, tail_idxs + static_cast<std::size_t>(n_tail) * n_tokens);
    } else {
        step_tail_idxs_.clear();
    }
    step_has_kpool_ = (n_tokens > 0 && n_kv > 0);
}

StreamingKvPool::LayerOpContext * StreamingKvPool::layer_op_ctx(
    std::int32_t il,
    ExecMode mode,
    std::uint32_t n_group,
    std::uint32_t n_res,
    std::uint32_t tok_begin,
    std::uint32_t tok_count,
    bool commit_writes,
    std::uint32_t scatter_n,
    bool inplace_decode_wr) {
    const auto it = il_to_dense_.find(il);
    if (it == il_to_dense_.end()) {
        return nullptr;
    }
    const std::uint32_t eff_ng = std::max<std::uint32_t>(1u, n_group);
    // Composite 64-bit hash key prevents aliasing across pp/tg/sub-chunks/scatter_n/inplace modes.
    std::uint64_t key = 14695981039346656037ULL;
    auto mix = [&](std::uint64_t v) {
        key ^= v;
        key *= 1099511628211ULL;
    };
    mix(static_cast<std::uint64_t>(mode));
    mix(static_cast<std::uint64_t>(eff_ng));
    mix(static_cast<std::uint64_t>(n_res));
    mix(static_cast<std::uint64_t>(tok_begin));
    mix(static_cast<std::uint64_t>(tok_count));
    mix(static_cast<std::uint64_t>(commit_writes ? 1u : 0u));
    mix(static_cast<std::uint64_t>(scatter_n));
    mix(static_cast<std::uint64_t>(inplace_decode_wr ? 1u : 0u));

    auto & slot = layers_[it->second].op_ctxs[key];
    if (!slot) {
        slot = std::make_unique<LayerOpContext>();
    }
    slot->pool = this;
    slot->il = il;
    slot->mode = mode;
    slot->n_group = eff_ng;
    slot->n_res = n_res;
    slot->tok_begin = tok_begin;
    slot->tok_count = tok_count;
    slot->commit_writes = commit_writes;
    slot->scatter_n = scatter_n;
    slot->inplace_decode_wr = inplace_decode_wr;
    return slot.get();
}

void StreamingKvPool::upload_range(const LayerState & ls,
                                   std::uint32_t cs_row_begin,
                                   std::uint32_t logical_row_begin,
                                   std::uint32_t n_rows,
                                   bool use_async) {
    if (n_rows == 0 || !ls.cs_k || !ls.cs_v) {
        return;
    }
    const std::size_t k_bytes = static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(ls.k_row_bytes);
    const std::size_t v_bytes = static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(ls.v_row_bytes);
    const std::size_t k_dst_off = static_cast<std::size_t>(cs_row_begin) * static_cast<std::size_t>(ls.k_row_bytes);
    const std::size_t v_dst_off = static_cast<std::size_t>(cs_row_begin) * static_cast<std::size_t>(ls.v_row_bytes);
    const std::size_t k_src_off = static_cast<std::size_t>(logical_row_begin) * static_cast<std::size_t>(ls.k_row_bytes);
    const std::size_t v_src_off = static_cast<std::size_t>(logical_row_begin) * static_cast<std::size_t>(ls.v_row_bytes);

    if (use_async && upload_backend_) {
        ggml_backend_tensor_set_async(upload_backend_, ls.cs_k, ls.host_k.data() + k_src_off, k_dst_off, k_bytes);
        ggml_backend_tensor_set_async(upload_backend_, ls.cs_v, ls.host_v.data() + v_src_off, v_dst_off, v_bytes);
    } else {
        ggml_backend_tensor_set(ls.cs_k, ls.host_k.data() + k_src_off, k_dst_off, k_bytes);
        ggml_backend_tensor_set(ls.cs_v, ls.host_v.data() + v_src_off, v_dst_off, v_bytes);
    }
}

void StreamingKvPool::ensure_workers_started() {
    if (workers_started_ || max_worker_threads_ == 0u) {
        return;
    }
    workers_stop_ = false;
    worker_scratch_.resize(max_worker_threads_);
    for (auto & ws : worker_scratch_) {
        ws.page_seen.assign(total_pages_, 0u);
        ws.la_seen.assign(total_pages_, 0u);
        ws.page_epoch = 0u;
        ws.la_epoch = 0u;
        ws.pool_dedup_epoch = 0u;
    }
    pd_slots_.resize(kPredecodeWindow);
    for (auto & sp : pd_slots_) {
        sp = std::make_unique<PredecodeSlot>();
        sp->pages.reserve(4096u);
        sp->la_c0_pages.reserve(4096u);
        sp->group_pids.reserve(4096u);
        sp->group_rows.reserve(4096u);
        sp->group_counts.reserve(4096u);
        sp->group_pid_off.reserve(8u);
        sp->tail_cells.reserve(64u);
    }
    workers_.reserve(max_worker_threads_);
    try {
        for (std::uint32_t i = 0u; i < max_worker_threads_; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i + 1u); });
        }
    } catch (...) {
        stop_workers();
        throw;
    }
    workers_started_ = true;
}

void StreamingKvPool::stop_workers() noexcept {
    if (!workers_started_ && workers_.empty()) {
        worker_scratch_.clear();
        pd_slots_.clear();
        return;
    }
    {
        std::lock_guard<std::mutex> lk(work_mtx_);
        workers_stop_ = true;
        pd_active_ = false;
        pd_cancel_ = true;
        ahead_cancel_ = true;
        ahead_scan_pending_ = false;
        ahead_copy_active_ = false;
        ahead_ready_ = false;
        ahead_copy_next_.store(ahead_copy_total_, std::memory_order_relaxed);
        ++pack_gen_;
    }
    work_cv_.notify_all();
    for (auto & th : workers_) {
        if (th.joinable()) {
            th.join();
        }
    }
    workers_.clear();
    worker_scratch_.clear();
    pd_slots_.clear();
    workers_started_ = false;
}

void StreamingKvPool::run_pack_slice(const PackJob & job,
                                     std::uint32_t tid,
                                     std::uint32_t n_threads) const noexcept {
    const std::size_t beg = (job.n_blocks * tid) / n_threads;
    const std::size_t end = (job.n_blocks * (tid + 1u)) / n_threads;
    for (std::size_t i = beg; i < end; ++i) {
        const auto & ms = job.missing[i];
        const std::uint32_t packed = job.row_offs[i];
        const std::uint32_t n_rows = job.row_cnts[i];
        const std::uint32_t cs_row_start = ms.cs_slot * job.G + ms.subblock * job.B;
        const std::uint32_t log_row_start = ms.logical_page * job.G + ms.subblock * job.B;
        std::memcpy(job.pk + static_cast<std::size_t>(packed) * job.k_rb,
                    job.hk + static_cast<std::size_t>(log_row_start) * job.k_rb,
                    static_cast<std::size_t>(n_rows) * job.k_rb);
        std::memcpy(job.pv + static_cast<std::size_t>(packed) * job.v_rb,
                    job.hv + static_cast<std::size_t>(log_row_start) * job.v_rb,
                    static_cast<std::size_t>(n_rows) * job.v_rb);
        for (std::uint32_t r = 0u; r < n_rows; ++r) {
            job.sc[packed + r] = static_cast<std::int64_t>(cs_row_start + r);
        }
    }
}

void StreamingKvPool::execute_parallel_pack(std::uint32_t n_threads) {
    if (n_threads <= 1u) {
        run_pack_slice(pack_job_, 0u, 1u);
        return;
    }
    ensure_workers_started();
    if (!workers_started_) {
        run_pack_slice(pack_job_, 0u, 1u);
        return;
    }
    const std::uint32_t eff_n = std::min<std::uint32_t>(n_threads, static_cast<std::uint32_t>(workers_.size()) + 1u);
    {
        std::lock_guard<std::mutex> lk(work_mtx_);
        pack_active_n_ = eff_n;
        pack_done_cnt_ = 0u;
        ++pack_gen_;
    }
    work_cv_.notify_all();
    run_pack_slice(pack_job_, 0u, eff_n);
    std::unique_lock<std::mutex> lk(work_mtx_);
    done_cv_.wait(lk, [&]() { return pack_done_cnt_ == eff_n - 1u; });
}

void StreamingKvPool::decode_grouped_chunk(WorkerScratch & ws,
                                           const std::int32_t * top_k_data,
                                           const float * top_score_data,
                                           std::uint32_t n_top_pool,
                                           std::uint32_t n_group,
                                           std::uint32_t tok_begin,
                                           std::uint32_t n_tokens,
                                           PredecodeSlot & out) const {
    const std::uint32_t G = cfg_.page_tokens;
    const std::uint32_t n_kv = std::min<std::uint32_t>(step_n_kv_, cfg_.kv_size);
    const std::uint32_t n_pool_avail = static_cast<std::uint32_t>(step_pid_layout_.size());
    const PidLayout * pid_layouts = step_pid_layout_.data();
    const std::uint32_t n_grp = (n_tokens + n_group - 1u) / n_group;

    if (ws.page_seen.size() < total_pages_) {
        ws.page_seen.assign(total_pages_, 0u);
        ws.page_epoch = 0u;
    }
    if (ws.la_seen.size() < total_pages_) {
        ws.la_seen.assign(total_pages_, 0u);
        ws.la_epoch = 0u;
    }
    if (ws.pool_epoch.size() < step_n_pool_) {
        ws.pool_epoch.assign(step_n_pool_, 0u);
        ws.pool_rows.assign(step_n_pool_, 0u);
        ws.pool_count.assign(step_n_pool_, 0u);
        ws.pool_dedup_epoch = 0u;
    }
    const std::size_t n_words = (static_cast<std::size_t>(step_n_pool_) + 63u) / 64u;
    const std::size_t n_l1 = (n_words + 63u) / 64u;
    if (ws.pid_bits.size() < n_words) {
        ws.pid_bits.assign(n_words, 0ULL);
    }
    if (ws.pid_l1.size() < n_l1) {
        ws.pid_l1.assign(n_l1, 0ULL);
    }

    if (++ws.page_epoch == 0u) {
        std::fill(ws.page_seen.begin(), ws.page_seen.end(), 0u);
        ws.page_epoch = 1u;
    }
    if (++ws.la_epoch == 0u) {
        std::fill(ws.la_seen.begin(), ws.la_seen.end(), 0u);
        ws.la_epoch = 1u;
    }
    const std::uint32_t pep = ws.page_epoch;
    const std::uint32_t lep = ws.la_epoch;

    out.pages.clear();
    out.la_c0_pages.clear();
    out.group_pids.clear();
    out.group_rows.clear();
    out.group_counts.clear();
    out.group_pid_off.resize(n_grp + 1u);
    out.tail_cells.clear();

    for (std::uint32_t g = 0u; g < n_grp; ++g) {
        out.group_pid_off[g] = static_cast<std::uint32_t>(out.group_pids.size());
        if (++ws.pool_dedup_epoch == 0u) {
            std::fill(ws.pool_epoch.begin(), ws.pool_epoch.end(), 0u);
            ws.pool_dedup_epoch = 1u;
        }
        const std::uint32_t ep = ws.pool_dedup_epoch;
        const std::uint32_t t0 = g * n_group;
        const std::uint32_t t1 = std::min<std::uint32_t>(n_tokens, t0 + n_group);
        const std::uint32_t g_cnt = t1 - t0;

        for (std::uint32_t j = 0u; j < g_cnt; ++j) {
            const std::uint32_t t = tok_begin + t0 + j;
            const std::int32_t * tk_row = top_k_data + static_cast<std::size_t>(t) * n_top_pool;
            const float * ts_row = top_score_data + static_cast<std::size_t>(t) * n_top_pool;
            const std::uint32_t qbit = (1u << j);

            for (std::uint32_t k = 0u; k < n_top_pool; ++k) {
                const float sc = ts_row[k];
                if (!(sc > -std::numeric_limits<float>::infinity())) {
                    continue;
                }
                const std::int32_t pid = tk_row[k];
                if (pid < 0 || static_cast<std::uint32_t>(pid) >= n_pool_avail) {
                    continue;
                }
                const std::uint32_t upid = static_cast<std::uint32_t>(pid);
                const PidLayout & pl = pid_layouts[upid];
                if (pl.fast_contig) {
                    const std::uint32_t p = pl.page;
                    if (ws.page_seen[p] != pep) {
                        ws.page_seen[p] = pep;
                        out.pages.push_back(p);
                    }
                    if (ws.la_seen[p] != lep) {
                        ws.la_seen[p] = lep;
                        out.la_c0_pages.push_back(p);
                    }
                } else {
                    if (pl.has_c0) {
                        const std::uint32_t cp = pl.c0_page;
                        if (ws.la_seen[cp] != lep) {
                            ws.la_seen[cp] = lep;
                            out.la_c0_pages.push_back(cp);
                        }
                    }
                    const std::int32_t * members =
                        step_pool_idxs_.data() + static_cast<std::size_t>(upid) * step_kpool_;
                    for (std::uint32_t m = 0u; m < step_kpool_; ++m) {
                        const std::int32_t c = members[m];
                        if (c >= 0 && static_cast<std::uint32_t>(c) < n_kv) {
                            const std::uint32_t p = static_cast<std::uint32_t>(c) / G;
                            if (ws.page_seen[p] != pep) {
                                ws.page_seen[p] = pep;
                                out.pages.push_back(p);
                            }
                        }
                    }
                }

                if (ws.pool_epoch[upid] != ep) {
                    ws.pool_epoch[upid] = ep;
                    ws.pool_rows[upid] = qbit;
                    ws.pool_count[upid] = 1u;
                    const std::size_t w = upid >> 6;
                    ws.pid_bits[w] |= (1ULL << (upid & 63u));
                    ws.pid_l1[w >> 6] |= (1ULL << (w & 63u));
                } else {
                    ws.pool_rows[upid] |= qbit;
                    ++ws.pool_count[upid];
                }
            }

            if (t < step_n_tokens_ && step_n_tail_ > 0u && !step_tail_idxs_.empty()) {
                const std::int32_t * tail_row =
                    step_tail_idxs_.data() + static_cast<std::size_t>(t) * step_n_tail_;
                for (std::uint32_t m = 0u; m < step_n_tail_; ++m) {
                    const std::int32_t c = tail_row[m];
                    if (c >= 0 && static_cast<std::uint32_t>(c) < n_kv) {
                        out.tail_cells.push_back(c);
                        const std::uint32_t p = static_cast<std::uint32_t>(c) / G;
                        if (ws.page_seen[p] != pep) {
                            ws.page_seen[p] = pep;
                            out.pages.push_back(p);
                        }
                    }
                }
            }
        }

        for (std::size_t l1 = 0u; l1 < n_l1; ++l1) {
            std::uint64_t m1 = ws.pid_l1[l1];
            if (m1 == 0ULL) {
                continue;
            }
            ws.pid_l1[l1] = 0ULL;
            const std::size_t w_base = l1 << 6;
            while (m1 != 0ULL) {
                const std::uint32_t b1 = ctz64(m1);
                m1 &= (m1 - 1ULL);
                const std::size_t w = w_base + b1;
                std::uint64_t m0 = ws.pid_bits[w];
                ws.pid_bits[w] = 0ULL;
                const std::uint32_t pid_base = static_cast<std::uint32_t>(w << 6);
                while (m0 != 0ULL) {
                    const std::uint32_t b0 = ctz64(m0);
                    m0 &= (m0 - 1ULL);
                    const std::uint32_t upid = pid_base + b0;
                    out.group_pids.push_back(upid);
                    out.group_rows.push_back(ws.pool_rows[upid]);
                    out.group_counts.push_back(ws.pool_count[upid]);
                }
            }
        }
    }
    out.group_pid_off[n_grp] = static_cast<std::uint32_t>(out.group_pids.size());
}

const StreamingKvPool::LayerState::CallbackPayload * StreamingKvPool::find_cb_payload(
    const LayerState & ls,
    std::uint32_t tok_begin) const noexcept {
    if (tok_begin == UINT32_MAX) {
        const auto & cb = ls.cb_ring[ls.cb_last_idx % LayerState::kCallbackSlots];
        return cb.valid ? &cb : nullptr;
    }
    const std::uint64_t want_gen = step_meta_gen_;
    for (std::uint32_t off = 0u; off < LayerState::kCallbackSlots; ++off) {
        const std::uint32_t idx = (ls.cb_last_idx + LayerState::kCallbackSlots - off) % LayerState::kCallbackSlots;
        const auto & cb = ls.cb_ring[idx];
        if (cb.valid && cb.ubatch_gen == want_gen && cb.tok_begin == tok_begin) {
            return &cb;
        }
    }
    if (!has_step_data()) {
        const auto & cb = ls.cb_ring[ls.cb_last_idx % LayerState::kCallbackSlots];
        return cb.valid ? &cb : nullptr;
    }
    return nullptr;
}

void StreamingKvPool::start_ahead_pack(std::int32_t il,
                                       std::size_t dense_idx,
                                       std::uint64_t session_id,
                                       std::uint32_t target_chunk,
                                       std::uint32_t scatter_n,
                                       std::uint32_t buf_idx,
                                       std::uint64_t layout_ver,
                                       std::uint64_t host_ver,
                                       std::uint64_t slot_gen) {
    drain_ahead_pack();
    if (stage_cap_rows_ > 0u && scatter_n > stage_cap_rows_) {
        scatter_n = stage_cap_rows_;
    }
    if (!workers_started_ || pd_slots_.empty() || scatter_n == 0u ||
        pinned_k_ptr_[buf_idx] == nullptr || pinned_v_ptr_[buf_idx] == nullptr) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(work_mtx_);
        if (!pd_active_ || pd_cancel_ || pd_session_id_ != session_id || target_chunk >= pd_n_chunks_) {
            return;
        }
        ahead_il_ = il;
        ahead_dense_idx_ = dense_idx;
        ahead_session_id_ = session_id;
        ahead_chunk_idx_ = target_chunk;
        ahead_scatter_n_ = scatter_n;
        ahead_buf_idx_ = buf_idx;
        ahead_layout_ver_ = layout_ver;
        ahead_host_ver_ = host_ver;
        ahead_slot_gen_ = slot_gen;
        ahead_total_rows_ = 0u;
        ahead_copy_total_ = 0u;
        ahead_copy_next_.store(0u, std::memory_order_relaxed);
        ahead_cancel_ = false;
        ahead_ready_ = false;
        ahead_copy_active_ = false;
        ahead_scan_pending_ = true;
    }
    work_cv_.notify_all();
}

void StreamingKvPool::wait_or_drain_ahead_pack(bool cancel_if_pending) noexcept {
    if (!workers_started_) {
        ahead_ready_ = false;
        return;
    }
    std::unique_lock<std::mutex> lk(work_mtx_);
    if (cancel_if_pending || !pd_active_ || pd_cancel_) {
        ahead_cancel_ = true;
        ahead_scan_pending_ = false;
        ahead_copy_active_ = false;
        ahead_ready_ = false;
        ahead_copy_next_.store(ahead_copy_total_, std::memory_order_relaxed);
    } else if (ahead_scan_pending_) {
        // Worker has not even started scanning yet when main thread arrived: cancel immediately
        // before Pass 1/2 so main thread never blocks on scan and falls back cleanly to Phase 2B.
        ahead_cancel_ = true;
        ahead_scan_pending_ = false;
        ahead_ready_ = false;
    }
    done_cv_.wait(lk, [&]() {
        return !ahead_scan_pending_ && !ahead_copy_active_ && ahead_workers_active_ == 0u;
    });
}

void StreamingKvPool::drain_ahead_pack() noexcept {
    wait_or_drain_ahead_pack(/*cancel_if_pending=*/true);
}

void StreamingKvPool::scan_ahead_candidates() {
    // Runs on a single background worker while GPU executes Scatter(k) + FA(k).
    // Strictly READ-ONLY on ls.page_to_slot, ls.slot_row_valid_mask, pd_slots_, step_pid_layout_, step_pool_idxs_.
    // NEVER mutates S3-FIFO, page_to_slot, slot_epoch, or GPU CS!
    const auto & ls = layers_[ahead_dense_idx_];
    const std::uint32_t win = static_cast<std::uint32_t>(pd_slots_.size());
    const PredecodeSlot & slot = *pd_slots_[ahead_chunk_idx_ % win];
    const std::uint32_t G = cfg_.page_tokens;
    const std::uint32_t B = std::max<std::uint32_t>(1u, cfg_.native_block_tokens);
    const std::uint32_t n_kv = std::min<std::uint32_t>(step_n_kv_, cfg_.kv_size);
    const PidLayout * pid_layouts = step_pid_layout_.data();

    if (++ahead_epoch_ == 0u) {
        std::fill(ahead_seen_epoch_.begin(), ahead_seen_epoch_.end(), 0u);
        ahead_epoch_ = 1u;
    }
    const std::uint32_t aep = ahead_epoch_;
    ahead_entries_.clear();
    std::uint32_t packed = 0u;

    auto try_add_sb = [&](std::uint32_t p, std::uint32_t sb) {
        const std::uint32_t sb_bit = (1u << sb);
        if (ahead_seen_epoch_[p] != aep) {
            ahead_seen_epoch_[p] = aep;
            ahead_seen_sb_[p] = sb_bit;
        } else {
            if ((ahead_seen_sb_[p] & sb_bit) != 0u) {
                return;
            }
            ahead_seen_sb_[p] |= sb_bit;
        }
        const std::uint32_t log_row_start = p * G + sb * B;
        if (log_row_start >= cfg_.kv_size) {
            return;
        }
        const std::uint32_t n_rows = std::min<std::uint32_t>(B, cfg_.kv_size - log_row_start);
        if (packed + n_rows > ahead_scatter_n_) {
            return;
        }
        ahead_entries_.push_back({p, sb, packed, n_rows});
        packed += n_rows;
    };

    for (std::uint32_t upid : slot.group_pids) {
        const PidLayout & pl = pid_layouts[upid];
        if (pl.fast_contig) {
            const std::int32_t s = ls.page_to_slot[pl.page];
            if (s < 0 || (ls.slot_row_valid_mask[s] & pl.row_mask) != pl.row_mask) {
                try_add_sb(pl.page, pl.subblock);
            }
        } else {
            const std::int32_t * members =
                step_pool_idxs_.data() + static_cast<std::size_t>(upid) * step_kpool_;
            for (std::uint32_t m = 0u; m < step_kpool_; ++m) {
                const std::int32_t c = members[m];
                if (c >= 0 && static_cast<std::uint32_t>(c) < n_kv) {
                    const std::uint32_t uc = static_cast<std::uint32_t>(c);
                    const std::uint32_t p = uc / G;
                    const std::uint32_t off = uc % G;
                    const std::int32_t s = ls.page_to_slot[p];
                    if (s < 0 || (ls.slot_row_valid_mask[s] & (1u << off)) == 0u) {
                        try_add_sb(p, off / B);
                    }
                }
            }
        }
    }
    for (std::int32_t c_i32 : slot.tail_cells) {
        const std::uint32_t uc = static_cast<std::uint32_t>(c_i32);
        const std::uint32_t p = uc / G;
        const std::uint32_t off = uc % G;
        const std::int32_t s = ls.page_to_slot[p];
        if (s < 0 || (ls.slot_row_valid_mask[s] & (1u << off)) == 0u) {
            try_add_sb(p, off / B);
        }
    }
    ahead_total_rows_ = packed;
}

void StreamingKvPool::copy_ahead_batch(std::size_t beg, std::size_t end) const noexcept {
    const auto & ls = layers_[ahead_dense_idx_];
    const std::uint32_t G = cfg_.page_tokens;
    const std::uint32_t B = std::max<std::uint32_t>(1u, cfg_.native_block_tokens);
    const std::size_t k_rb = static_cast<std::size_t>(ls.k_row_bytes);
    const std::size_t v_rb = static_cast<std::size_t>(ls.v_row_bytes);
    std::uint8_t * dst_k = pinned_k_ptr_[ahead_buf_idx_];
    std::uint8_t * dst_v = pinned_v_ptr_[ahead_buf_idx_];
    const std::uint8_t * src_k = ls.host_k.data();
    const std::uint8_t * src_v = ls.host_v.data();
    for (std::size_t i = beg; i < end; ++i) {
        const auto & e = ahead_entries_[i];
        const std::uint32_t log_row_start = e.logical_page * G + e.subblock * B;
        std::memcpy(dst_k + static_cast<std::size_t>(e.packed_off) * k_rb,
                    src_k + static_cast<std::size_t>(log_row_start) * k_rb,
                    static_cast<std::size_t>(e.n_rows) * k_rb);
        std::memcpy(dst_v + static_cast<std::size_t>(e.packed_off) * v_rb,
                    src_v + static_cast<std::size_t>(log_row_start) * v_rb,
                    static_cast<std::size_t>(e.n_rows) * v_rb);
    }
}

void StreamingKvPool::start_predecode_session(std::int32_t il,
                                              const std::int32_t * top_k_data,
                                              const float * top_score_data,
                                              std::uint32_t n_top_pool,
                                              std::uint32_t n_group,
                                              std::uint32_t n_tokens_total,
                                              std::uint32_t chunk_size) {
    drain_predecode();
    if (max_worker_threads_ == 0u || chunk_size == 0u || chunk_size >= n_tokens_total) {
        return;
    }
    ensure_workers_started();
    if (!workers_started_ || pd_slots_.empty()) {
        return;
    }
    const std::uint32_t n_chunks = (n_tokens_total + chunk_size - 1u) / chunk_size;
    if (n_chunks <= 1u) {
        return;
    }
    const std::uint32_t win = static_cast<std::uint32_t>(pd_slots_.size());
    for (auto & sp : pd_slots_) {
        sp->ready_tag.store(0ULL, std::memory_order_relaxed);
    }
    {
        std::lock_guard<std::mutex> lk(work_mtx_);
        ++pd_session_id_;
        pd_il_ = il;
        pd_top_k_ = top_k_data;
        pd_top_score_ = top_score_data;
        pd_n_top_pool_ = n_top_pool;
        pd_n_group_ = n_group;
        pd_n_tokens_total_ = n_tokens_total;
        pd_chunk_size_ = chunk_size;
        pd_n_chunks_ = n_chunks;
        pd_next_claim_ = 1u; // chunk 0 runs immediately on main thread (first-chunk-first)
        pd_window_limit_ = std::min<std::uint32_t>(n_chunks, 1u + win);
        pd_cancel_ = false;
        pd_active_ = true;
    }
    work_cv_.notify_all();
}

void StreamingKvPool::drain_predecode() noexcept {
    if (!workers_started_) {
        pd_active_ = false;
        return;
    }
    std::unique_lock<std::mutex> lk(work_mtx_);
    if (!pd_active_ && pd_inflight_workers_ == 0u) {
        return;
    }
    pd_active_ = false;
    pd_cancel_ = true;
    done_cv_.wait(lk, [&]() { return pd_inflight_workers_ == 0u; });
}

void StreamingKvPool::worker_loop(std::uint32_t tid) {
    std::uint64_t seen_pack_gen = 0ULL;
    for (;;) {
        bool do_pack = false;
        std::uint32_t cur_pack_n = 0u;
        PackJob local_pack{};

        bool do_ahead_scan = false;
        bool do_ahead_copy = false;
        std::size_t local_ahead_total = 0u;

        bool do_pd = false;
        std::uint64_t sid = 0ULL;
        std::uint32_t c_idx = 0u;
        const std::int32_t * tk = nullptr;
        const float * ts = nullptr;
        std::uint32_t ntp = 0u, ng = 0u, ntot = 0u, csz = 0u;
        PredecodeSlot * slot = nullptr;

        auto ahead_pd_ready = [&]() -> bool {
            if (!ahead_scan_pending_ || ahead_cancel_ || pd_slots_.empty()) {
                return false;
            }
            const std::uint32_t win = static_cast<std::uint32_t>(pd_slots_.size());
            return pd_slots_[ahead_chunk_idx_ % win]->ready_tag.load(std::memory_order_acquire) ==
                   make_pd_tag(ahead_session_id_, ahead_chunk_idx_);
        };

        {
            std::unique_lock<std::mutex> lk(work_mtx_);
            work_cv_.wait(lk, [&]() {
                return workers_stop_ ||
                       (pack_gen_ != seen_pack_gen) ||
                       ahead_pd_ready() ||
                       (ahead_copy_active_ && !ahead_cancel_) ||
                       (pd_active_ && !pd_cancel_ && pd_next_claim_ < pd_window_limit_ && pd_next_claim_ < pd_n_chunks_);
            });
            if (workers_stop_) {
                return;
            }
            if (pack_gen_ != seen_pack_gen) {
                seen_pack_gen = pack_gen_;
                cur_pack_n = pack_active_n_;
                if (tid < cur_pack_n) {
                    local_pack = pack_job_;
                    do_pack = true;
                }
            } else if (ahead_pd_ready()) {
                ahead_scan_pending_ = false;
                ++ahead_workers_active_;
                do_ahead_scan = true;
            } else if (ahead_copy_active_ && !ahead_cancel_) {
                local_ahead_total = ahead_copy_total_;
                ++ahead_workers_active_;
                do_ahead_copy = true;
            } else if (pd_active_ && !pd_cancel_ && pd_next_claim_ < pd_window_limit_ && pd_next_claim_ < pd_n_chunks_) {
                c_idx = pd_next_claim_++;
                sid = pd_session_id_;
                tk = pd_top_k_;
                ts = pd_top_score_;
                ntp = pd_n_top_pool_;
                ng = pd_n_group_;
                ntot = pd_n_tokens_total_;
                csz = pd_chunk_size_;
                slot = pd_slots_[c_idx % pd_slots_.size()].get();
                ++pd_inflight_workers_;
                do_pd = true;
            }
        }

        if (do_pack) {
            run_pack_slice(local_pack, tid, cur_pack_n);
            std::lock_guard<std::mutex> lk(work_mtx_);
            if (++pack_done_cnt_ == cur_pack_n - 1u) {
                done_cv_.notify_one();
            }
        } else if (do_ahead_scan) {
            scan_ahead_candidates();
            bool enter_copy = false;
            {
                std::lock_guard<std::mutex> lk(work_mtx_);
                if (ahead_cancel_ || ahead_entries_.empty()) {
                    if (!ahead_cancel_) {
                        ahead_ready_ = true;
                    }
                    --ahead_workers_active_;
                    done_cv_.notify_one();
                } else {
                    ahead_copy_total_ = ahead_entries_.size();
                    local_ahead_total = ahead_copy_total_;
                    ahead_copy_next_.store(0u, std::memory_order_relaxed);
                    ahead_copy_active_ = true;
                    enter_copy = true;
                }
            }
            if (enter_copy) {
                work_cv_.notify_all();
                for (;;) {
                    const std::size_t beg = ahead_copy_next_.fetch_add(16u, std::memory_order_relaxed);
                    if (beg >= local_ahead_total) {
                        break;
                    }
                    copy_ahead_batch(beg, std::min<std::size_t>(beg + 16u, local_ahead_total));
                }
                std::lock_guard<std::mutex> lk(work_mtx_);
                ahead_copy_active_ = false;
                if (--ahead_workers_active_ == 0u) {
                    if (!ahead_cancel_) {
                        ahead_ready_ = true;
                    }
                    done_cv_.notify_one();
                }
            }
        } else if (do_ahead_copy) {
            for (;;) {
                const std::size_t beg = ahead_copy_next_.fetch_add(16u, std::memory_order_relaxed);
                if (beg >= local_ahead_total) {
                    break;
                }
                copy_ahead_batch(beg, std::min<std::size_t>(beg + 16u, local_ahead_total));
            }
            std::lock_guard<std::mutex> lk(work_mtx_);
            if (ahead_copy_next_.load(std::memory_order_relaxed) >= ahead_copy_total_) {
                ahead_copy_active_ = false;
            }
            if (--ahead_workers_active_ == 0u && !ahead_scan_pending_ && !ahead_copy_active_) {
                if (!ahead_cancel_) {
                    ahead_ready_ = true;
                }
                done_cv_.notify_one();
            }
        } else if (do_pd) {
            const std::uint32_t tok_b = c_idx * csz;
            const std::uint32_t tok_n = std::min<std::uint32_t>(csz, ntot - tok_b);
            decode_grouped_chunk(worker_scratch_[tid - 1u], tk, ts, ntp, ng, tok_b, tok_n, *slot);
            slot->ready_tag.store(make_pd_tag(sid, c_idx), std::memory_order_release);
            bool wake_ahead = false;
            {
                std::lock_guard<std::mutex> lk(work_mtx_);
                --pd_inflight_workers_;
                wake_ahead = (ahead_scan_pending_ && !ahead_cancel_ && c_idx == ahead_chunk_idx_);
                done_cv_.notify_one();
            }
            if (wake_ahead) {
                work_cv_.notify_one();
            }
        }
    }
}

bool StreamingKvPool::execute_layer_sync(std::int32_t il,
                                         ExecMode mode,
                                         std::uint32_t n_group,
                                         std::uint32_t n_res,
                                         const std::int32_t * top_k_data,
                                         std::uint32_t n_top_pool,
                                         std::uint32_t n_tokens_total,
                                         const float * top_score_data,
                                         const void * k_written_data,
                                         const void * v_written_data,
                                         void * dst_data,
                                         std::uint32_t tok_begin,
                                         std::uint32_t tok_count,
                                         bool commit_writes,
                                         std::uint32_t scatter_n,
                                         bool inplace_decode_wr) {
    const auto it = il_to_dense_.find(il);
    if (it == il_to_dense_.end() || !dst_data) {
        return false;
    }
    // P3-1: Validate grouped mode n_group BEFORE dry-run division so n_group == 0 never divides by 0.
    if (mode == ExecMode::rows_and_mask_grouped && (n_group == 0u || n_group > 32u)) {
        return false;
    }
    // P3-2: Clamp caller-provided scatter_n to allocated pinned staging capacity.
    if (stage_cap_rows_ > 0u && scatter_n > stage_cap_rows_) {
        scatter_n = stage_cap_rows_;
    }
    const std::size_t dense_idx = it->second;
    auto & ls = layers_[dense_idx];

    const std::uint32_t n_tokens = (tok_count > 0 && tok_begin + tok_count <= n_tokens_total)
        ? tok_count
        : (tok_begin < n_tokens_total ? (n_tokens_total - tok_begin) : 0u);

    const std::int64_t dump_row = static_cast<std::int64_t>(cfg_.cs_size);
    const std::uint32_t cb_idx = ls.cb_write_idx++ % LayerState::kCallbackSlots;
    auto & cb = ls.cb_ring[cb_idx];
    cb.ubatch_gen = step_meta_gen_;
    cb.tok_begin = tok_begin;
    cb.tok_count = n_tokens;
    cb.valid = true;
    cb.inplace_wr_rows.assign(std::max<std::uint32_t>(1u, n_tokens_total), dump_row);
    if (scatter_n > 0u) {
        cb.scatter_rows.assign(scatter_n, dump_row);
    } else {
        cb.scatter_rows.clear();
    }
    ls.cb_last_idx = cb_idx;

    // Safe dry-run handling during llama_context::sched_reserve() graph probe (no step metadata set).
    if (!has_step_data() || !top_k_data || !top_score_data || n_tokens == 0) {
        if (mode == ExecMode::cs_mask_direct) {
            auto * out_f16 = static_cast<std::uint16_t *>(dst_data);
            std::fill_n(out_f16, static_cast<std::size_t>(cfg_.cs_size) * std::max<std::uint32_t>(1u, n_tokens), kF16NegInf);
        } else if (mode == ExecMode::rows_and_mask_compact) {
            auto * out_i32 = static_cast<std::int32_t *>(dst_data);
            std::fill_n(out_i32, n_res, 0);
            cb.mask_f16.assign(n_res, kF16NegInf);
        } else {
            const std::uint32_t n_grp = (std::max<std::uint32_t>(1u, n_tokens) + n_group - 1u) / n_group;
            auto * out_i32 = static_cast<std::int32_t *>(dst_data);
            std::fill_n(out_i32, static_cast<std::size_t>(n_res) * n_grp, -1);
            cb.mask_f16.assign(static_cast<std::size_t>(n_res) * n_grp * n_group, kF16NegInf);
        }
        return true;
    }

    const auto t_start = SteadyClock::now();
    const bool prof = profile_enabled_;
    ProfileBucket & pb = (n_tokens_total > 16u) ? prof_prefill_ : prof_decode_;
    if (prof) {
        pb.calls.fetch_add(1ULL, std::memory_order_relaxed);
        const std::uint64_t now_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t_start.time_since_epoch()).count());
        if (tok_begin > 0u && ls.last_chunk_end_ns > 0ULL && ls.last_chunk_tok_end == tok_begin && now_ns >= ls.last_chunk_end_ns) {
            pb.inter_subchunk_gap_ns.fetch_add(now_ns - ls.last_chunk_end_ns, std::memory_order_relaxed);
            pb.inter_subchunk_gaps.fetch_add(1ULL, std::memory_order_relaxed);
        }
    }
    const std::uint32_t G = cfg_.page_tokens;
    const std::uint32_t B = std::max<std::uint32_t>(1u, cfg_.native_block_tokens);
    ++ls.step_gen;

    const bool grouped_multi = (mode == ExecMode::rows_and_mask_grouped && n_group > 1u);
    const bool is_last_chunk = (tok_begin + n_tokens >= n_tokens_total);

    // Phase 3A: Wait or drain any in-flight AHEAD candidate pack BEFORE mutating ls or pre-decode session.
    // Guarantees AHEAD workers read ls.page_to_slot / ls.slot_row_valid_mask / ls.host_k/v 100% race-free.
    const bool ahead_target_match =
        grouped_multi && pd_active_ && pd_il_ == il && pd_chunk_size_ > 0u &&
        (tok_begin % pd_chunk_size_) == 0u &&
        ahead_il_ == il && ahead_session_id_ == pd_session_id_ &&
        ahead_chunk_idx_ == (tok_begin / pd_chunk_size_) &&
        ahead_scatter_n_ == scatter_n &&
        ahead_layout_ver_ == step_meta_gen_ &&
        ahead_host_ver_ == ls.host_ver &&
        ahead_slot_gen_ == ls.slot_gen;
    wait_or_drain_ahead_pack(/*cancel_if_pending=*/!ahead_target_match);

    // Phase 2A active-layer bounded-window pre-decode session lifecycle:
    bool pd_session_matches = false;
    std::uint32_t pd_cur_chunk = 0u;
    if (grouped_multi && n_tokens_total > 16u && n_tokens > 0u && max_worker_threads_ > 0u) {
        if (tok_begin == 0u && n_tokens < n_tokens_total) {
            drain_ahead_pack();
            start_predecode_session(il, top_k_data, top_score_data, n_top_pool, n_group, n_tokens_total, n_tokens);
            pd_session_matches = pd_active_;
            pd_cur_chunk = 0u;
        } else if (pd_active_ &&
                   pd_il_ == il &&
                   pd_top_k_ == top_k_data &&
                   pd_top_score_ == top_score_data &&
                   pd_n_top_pool_ == n_top_pool &&
                   pd_n_group_ == n_group &&
                   pd_n_tokens_total_ == n_tokens_total &&
                   pd_chunk_size_ > 0u &&
                   (tok_begin % pd_chunk_size_) == 0u) {
            pd_cur_chunk = tok_begin / pd_chunk_size_;
            if (pd_cur_chunk < pd_n_chunks_) {
                pd_session_matches = true;
            } else {
                drain_ahead_pack();
                drain_predecode();
            }
        } else if (pd_active_) {
            drain_ahead_pack();
            drain_predecode();
        }
    } else if (pd_active_) {
        drain_ahead_pack();
        drain_predecode();
    }

    // RAII drain guard: guarantees no background worker reads top_k/top_score after the last sub-chunk
    // of a layer returns (or on early overflow exit).
    struct PredecodeEndGuard {
        StreamingKvPool * self = nullptr;
        bool drain_on_exit = false;
        ~PredecodeEndGuard() {
            if (drain_on_exit && self) {
                self->drain_ahead_pack();
                self->drain_predecode();
            }
        }
    } pd_end_guard{ this, is_last_chunk && pd_active_ };

    // -------------------------------------------------------------------------
    // Step 1: Mirror newly written tokens (raw type_k/type_v bytes) into Host HS
    // with contiguous cell-range coalescing.
    // Clear their valid bit in CS (if their page is already in CS); decode in-place
    // direct GPU write re-marks the new rows right after Pass 2 so no H2D roundtrip occurs.
    // -------------------------------------------------------------------------
    if (commit_writes && k_written_data && v_written_data && !step_write_cells_.empty()) {
        ++ls.host_ver;
        const auto * k_src = static_cast<const std::uint8_t *>(k_written_data);
        const auto * v_src = static_cast<const std::uint8_t *>(v_written_data);
        const std::uint32_t n_wr = std::min<std::uint32_t>(
            n_tokens_total, static_cast<std::uint32_t>(step_write_cells_.size()));
        const std::size_t k_rb = static_cast<std::size_t>(ls.k_row_bytes);
        const std::size_t v_rb = static_cast<std::size_t>(ls.v_row_bytes);
        std::uint32_t t = 0u;
        while (t < n_wr) {
            const std::int64_t cell_i64 = step_write_cells_[t];
            if (cell_i64 < 0 || static_cast<std::uint64_t>(cell_i64) >= cfg_.kv_size) {
                ++t;
                continue;
            }
            const std::uint32_t run_cell0 = static_cast<std::uint32_t>(cell_i64);
            const std::uint32_t run_t0 = t;
            std::uint32_t run_len = 1u;
            ++t;
            while (t < n_wr) {
                const std::int64_t nxt = step_write_cells_[t];
                if (nxt == static_cast<std::int64_t>(run_cell0) + static_cast<std::int64_t>(run_len) &&
                    static_cast<std::uint64_t>(nxt) < cfg_.kv_size) {
                    ++run_len;
                    ++t;
                } else {
                    break;
                }
            }
            std::memcpy(ls.host_k.data() + static_cast<std::size_t>(run_cell0) * k_rb,
                        k_src + static_cast<std::size_t>(run_t0) * k_rb,
                        static_cast<std::size_t>(run_len) * k_rb);
            std::memcpy(ls.host_v.data() + static_cast<std::size_t>(run_cell0) * v_rb,
                        v_src + static_cast<std::size_t>(run_t0) * v_rb,
                        static_cast<std::size_t>(run_len) * v_rb);
            for (std::uint32_t r = 0u; r < run_len; ++r) {
                const std::uint32_t cell = run_cell0 + r;
                const std::uint32_t p = cell / G;
                const std::uint32_t off = cell % G;
                const std::int32_t s = ls.page_to_slot[p];
                if (s >= 0) {
                    ls.slot_row_valid_mask[s] &= ~(1u << off);
                }
            }
        }
        write_tokens_.fetch_add(n_wr, std::memory_order_relaxed);
        d2h_write_bytes_.fetch_add(
            static_cast<std::uint64_t>(n_wr) * (ls.k_row_bytes + ls.v_row_bytes),
            std::memory_order_relaxed);
    }
    const auto tp_s1 = prof ? SteadyClock::now() : t_start;
    if (prof) {
        pb.step1_mirror_ns.fetch_add(
            static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(tp_s1 - t_start).count()),
            std::memory_order_relaxed);
    }

    // -------------------------------------------------------------------------
    // Step 2: Single-pass decode of live QSA selected logical cells for tokens [tok_begin, tok_begin + n_tokens).
    // On Phase 2A pre-decoded chunks (chunk >= 1), O(1)-swaps the pre-decoded vectors from the active-layer ring
    // and immediately advances the sliding window so background workers stay ahead during GPU Scatter+FA.
    // -------------------------------------------------------------------------
    ls.scratch_pages.clear();
    const std::uint32_t n_kv = std::min<std::uint32_t>(step_n_kv_, cfg_.kv_size);
    const std::uint32_t n_pool_avail = static_cast<std::uint32_t>(step_pid_layout_.size());
    const PidLayout * pid_layouts = step_pid_layout_.data();
    bool consumed_predecode = false;

    if (grouped_multi && pd_session_matches && pd_cur_chunk > 0u && !pd_slots_.empty()) {
        const std::uint32_t win = static_cast<std::uint32_t>(pd_slots_.size());
        PredecodeSlot * slot = pd_slots_[pd_cur_chunk % win].get();
        const std::uint64_t want_tag = make_pd_tag(pd_session_id_, pd_cur_chunk);
        if (slot->ready_tag.load(std::memory_order_acquire) != want_tag) {
            std::unique_lock<std::mutex> lk(work_mtx_);
            done_cv_.wait(lk, [&]() {
                return slot->ready_tag.load(std::memory_order_acquire) == want_tag || !pd_active_ || pd_cancel_;
            });
        }
        if (slot->ready_tag.load(std::memory_order_acquire) == want_tag) {
            ls.scratch_pages.swap(slot->pages);
            ls.scratch_group_pids.swap(slot->group_pids);
            ls.scratch_group_rows.swap(slot->group_rows);
            ls.scratch_group_counts.swap(slot->group_counts);
            ls.scratch_group_pid_off.swap(slot->group_pid_off);
            ls.scratch_tail_cells.swap(slot->tail_cells);
            slot->ready_tag.store(0ULL, std::memory_order_release);
            consumed_predecode = true;
            {
                std::lock_guard<std::mutex> lk(work_mtx_);
                const std::uint32_t next_lim = std::min<std::uint32_t>(pd_n_chunks_, pd_cur_chunk + 1u + win);
                if (next_lim > pd_window_limit_) {
                    pd_window_limit_ = next_lim;
                }
            }
            work_cv_.notify_one();
        }
    }

    if (consumed_predecode) {
        // Pre-decoded path already produced exact deduplicated ls.scratch_pages without touching ls.scratch_page_seen.
    } else if (grouped_multi) {
        const std::uint32_t n_grp = (n_tokens + n_group - 1u) / n_group;
        if (ls.scratch_pool_epoch.size() < step_n_pool_) {
            ls.scratch_pool_epoch.assign(step_n_pool_, 0u);
            ls.scratch_pool_rows.assign(step_n_pool_, 0u);
            ls.scratch_pool_count.assign(step_n_pool_, 0u);
            ls.pool_dedup_epoch = 0u;
        }
        const std::size_t n_words = (static_cast<std::size_t>(step_n_pool_) + 63u) / 64u;
        const std::size_t n_l1 = (n_words + 63u) / 64u;
        if (ls.scratch_pid_bits.size() < n_words) {
            ls.scratch_pid_bits.assign(n_words, 0ULL);
        }
        if (ls.scratch_pid_l1.size() < n_l1) {
            ls.scratch_pid_l1.assign(n_l1, 0ULL);
        }
        ls.scratch_group_pids.clear();
        ls.scratch_group_rows.clear();
        ls.scratch_group_counts.clear();
        ls.scratch_group_pid_off.resize(n_grp + 1u);
        ls.scratch_tail_cells.clear();

        for (std::uint32_t g = 0u; g < n_grp; ++g) {
            ls.scratch_group_pid_off[g] = static_cast<std::uint32_t>(ls.scratch_group_pids.size());
            if (++ls.pool_dedup_epoch == 0u) {
                std::fill(ls.scratch_pool_epoch.begin(), ls.scratch_pool_epoch.end(), 0u);
                ls.pool_dedup_epoch = 1u;
            }
            const std::uint32_t ep = ls.pool_dedup_epoch;
            const std::uint32_t t0 = g * n_group;
            const std::uint32_t t1 = std::min<std::uint32_t>(n_tokens, t0 + n_group);
            const std::uint32_t g_cnt = t1 - t0;

            for (std::uint32_t j = 0u; j < g_cnt; ++j) {
                const std::uint32_t t = tok_begin + t0 + j;
                const std::int32_t * tk_row = top_k_data + static_cast<std::size_t>(t) * n_top_pool;
                const float * ts_row = top_score_data + static_cast<std::size_t>(t) * n_top_pool;
                const std::uint32_t qbit = (1u << j);

                for (std::uint32_t k = 0u; k < n_top_pool; ++k) {
                    const float sc = ts_row[k];
                    if (!(sc > -std::numeric_limits<float>::infinity())) {
                        continue;
                    }
                    const std::int32_t pid = tk_row[k];
                    if (pid < 0 || static_cast<std::uint32_t>(pid) >= n_pool_avail) {
                        continue;
                    }
                    const std::uint32_t upid = static_cast<std::uint32_t>(pid);
                    const PidLayout & pl = pid_layouts[upid];
                    if (pl.fast_contig) {
                        const std::uint32_t p = pl.page;
                        if (!ls.scratch_page_seen[p]) {
                            ls.scratch_page_seen[p] = 1u;
                            ls.scratch_pages.push_back(p);
                        }
                    } else {
                        const std::int32_t * members =
                            step_pool_idxs_.data() + static_cast<std::size_t>(upid) * step_kpool_;
                        for (std::uint32_t m = 0u; m < step_kpool_; ++m) {
                            const std::int32_t c = members[m];
                            if (c >= 0 && static_cast<std::uint32_t>(c) < n_kv) {
                                const std::uint32_t p = static_cast<std::uint32_t>(c) / G;
                                if (!ls.scratch_page_seen[p]) {
                                    ls.scratch_page_seen[p] = 1u;
                                    ls.scratch_pages.push_back(p);
                                }
                            }
                        }
                    }

                    if (ls.scratch_pool_epoch[upid] != ep) {
                        ls.scratch_pool_epoch[upid] = ep;
                        ls.scratch_pool_rows[upid] = qbit;
                        ls.scratch_pool_count[upid] = 1u;
                        const std::size_t w = upid >> 6;
                        ls.scratch_pid_bits[w] |= (1ULL << (upid & 63u));
                        ls.scratch_pid_l1[w >> 6] |= (1ULL << (w & 63u));
                    } else {
                        ls.scratch_pool_rows[upid] |= qbit;
                        ++ls.scratch_pool_count[upid];
                    }
                }

                if (t < step_n_tokens_ && step_n_tail_ > 0u && !step_tail_idxs_.empty()) {
                    const std::int32_t * tail_row =
                        step_tail_idxs_.data() + static_cast<std::size_t>(t) * step_n_tail_;
                    for (std::uint32_t m = 0u; m < step_n_tail_; ++m) {
                        const std::int32_t c = tail_row[m];
                        if (c >= 0 && static_cast<std::uint32_t>(c) < n_kv) {
                            ls.scratch_tail_cells.push_back(c);
                            const std::uint32_t p = static_cast<std::uint32_t>(c) / G;
                            if (!ls.scratch_page_seen[p]) {
                                ls.scratch_page_seen[p] = 1u;
                                ls.scratch_pages.push_back(p);
                            }
                        }
                    }
                }
            }

            // Extract live PIDs in strict ascending order via 2-level bitset (O(live + n_l1), zero std::sort).
            for (std::size_t l1 = 0u; l1 < n_l1; ++l1) {
                std::uint64_t m1 = ls.scratch_pid_l1[l1];
                if (m1 == 0ULL) {
                    continue;
                }
                ls.scratch_pid_l1[l1] = 0ULL;
                const std::size_t w_base = l1 << 6;
                while (m1 != 0ULL) {
                    const std::uint32_t b1 = ctz64(m1);
                    m1 &= (m1 - 1ULL);
                    const std::size_t w = w_base + b1;
                    std::uint64_t m0 = ls.scratch_pid_bits[w];
                    ls.scratch_pid_bits[w] = 0ULL;
                    const std::uint32_t pid_base = static_cast<std::uint32_t>(w << 6);
                    while (m0 != 0ULL) {
                        const std::uint32_t b0 = ctz64(m0);
                        m0 &= (m0 - 1ULL);
                        const std::uint32_t upid = pid_base + b0;
                        ls.scratch_group_pids.push_back(upid);
                        ls.scratch_group_rows.push_back(ls.scratch_pool_rows[upid]);
                        ls.scratch_group_counts.push_back(ls.scratch_pool_count[upid]);
                    }
                }
            }
        }
        ls.scratch_group_pid_off[n_grp] = static_cast<std::uint32_t>(ls.scratch_group_pids.size());
    } else {
        ls.scratch_cells.clear();
        ls.scratch_tok_off.resize(n_tokens + 1u);

        for (std::uint32_t lt = 0u; lt < n_tokens; ++lt) {
            const std::uint32_t t = tok_begin + lt;
            ls.scratch_tok_off[lt] = static_cast<std::uint32_t>(ls.scratch_cells.size());
            const std::int32_t * tk_row = top_k_data + static_cast<std::size_t>(t) * n_top_pool;
            const float * ts_row = top_score_data + static_cast<std::size_t>(t) * n_top_pool;

            for (std::uint32_t j = 0u; j < n_top_pool; ++j) {
                const float sc = ts_row[j];
                if (!(sc > -std::numeric_limits<float>::infinity())) {
                    continue;
                }
                const std::int32_t pid = tk_row[j];
                if (pid < 0 || static_cast<std::uint32_t>(pid) >= n_pool_avail) {
                    continue;
                }
                const std::uint32_t upid = static_cast<std::uint32_t>(pid);
                const PidLayout & pl = pid_layouts[upid];
                if (pl.fast_contig) {
                    const std::int32_t c0 = static_cast<std::int32_t>(pl.page * G + pl.off0);
                    for (std::uint32_t m = 0u; m < step_kpool_; ++m) {
                        ls.scratch_cells.push_back(c0 + static_cast<std::int32_t>(m));
                    }
                    const std::uint32_t p = pl.page;
                    if (!ls.scratch_page_seen[p]) {
                        ls.scratch_page_seen[p] = 1u;
                        ls.scratch_pages.push_back(p);
                    }
                } else {
                    const std::int32_t * members =
                        step_pool_idxs_.data() + static_cast<std::size_t>(upid) * step_kpool_;
                    for (std::uint32_t m = 0u; m < step_kpool_; ++m) {
                        const std::int32_t c = members[m];
                        if (c >= 0 && static_cast<std::uint32_t>(c) < n_kv) {
                            ls.scratch_cells.push_back(c);
                            const std::uint32_t p = static_cast<std::uint32_t>(c) / G;
                            if (!ls.scratch_page_seen[p]) {
                                ls.scratch_page_seen[p] = 1u;
                                ls.scratch_pages.push_back(p);
                            }
                        }
                    }
                }
            }
            if (t < step_n_tokens_ && step_n_tail_ > 0u && !step_tail_idxs_.empty()) {
                const std::int32_t * tail_row =
                    step_tail_idxs_.data() + static_cast<std::size_t>(t) * step_n_tail_;
                for (std::uint32_t m = 0u; m < step_n_tail_; ++m) {
                    const std::int32_t c = tail_row[m];
                    if (c >= 0 && static_cast<std::uint32_t>(c) < n_kv) {
                        ls.scratch_cells.push_back(c);
                        const std::uint32_t p = static_cast<std::uint32_t>(c) / G;
                        if (!ls.scratch_page_seen[p]) {
                            ls.scratch_page_seen[p] = 1u;
                            ls.scratch_pages.push_back(p);
                        }
                    }
                }
            }
        }
        ls.scratch_tok_off[n_tokens] = static_cast<std::uint32_t>(ls.scratch_cells.size());
    }

    // Update observed peak L (distinct pages in a single step).
    {
        const std::uint64_t dist_pages = ls.scratch_pages.size();
        std::uint64_t prev_max = max_distinct_pages_in_step_.load(std::memory_order_relaxed);
        while (dist_pages > prev_max &&
               !max_distinct_pages_in_step_.compare_exchange_weak(
                   prev_max, dist_pages, std::memory_order_relaxed)) {
        }
    }

    if (!consumed_predecode) {
        for (std::uint32_t p : ls.scratch_pages) {
            ls.scratch_page_seen[p] = 0u;
        }
    }

    // Pre-validate actual distinct management page union BEFORE mutating any page table or S3-FIFO state.
    if (ls.scratch_pages.size() > cs_slots_) {
        pd_end_guard.drain_on_exit = true;
        overflow_errors_.fetch_add(1ULL, std::memory_order_relaxed);
        std::fprintf(stderr,
                     "[ppr-stream-kv] ERROR layer=%d CS pool overflow: needed %zu distinct pages > cs_slots=%u "
                     "(G=%u, n_tokens=%u)\n",
                     il, ls.scratch_pages.size(), cs_slots_, G, n_tokens);
        return false;
    }

    const auto tp_s2 = prof ? SteadyClock::now() : t_start;
    if (prof) {
        pb.step2_collect_ns.fetch_add(
            static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(tp_s2 - tp_s1).count()),
            std::memory_order_relaxed);
    }

    // Step 2b (Step A.2 + Phase 1A Lookahead Cache): ubatch local lookahead pinning for upcoming sub-chunks.
    // Preserves exact semantics: max(4, 2 * n_tokens) span and first-member resident page soft-protection,
    // while caching each sub-chunk's deduplicated c0_page set across consecutive sub-chunks (eliminating 2x rescan).
    if (tok_begin == 0u) {
        ls.la_cache[0].meta_gen = 0u;
        ls.la_cache[1].meta_gen = 0u;
    }
    if (tok_begin + n_tokens < n_tokens_total && n_pool_avail > 0u) {
        const std::uint32_t la_begin = tok_begin + n_tokens;
        const std::uint32_t la_span  = std::max<std::uint32_t>(4u, 2u * n_tokens);
        const std::uint32_t la_end   = std::min<std::uint32_t>(n_tokens_total, la_begin + la_span);
        const std::uint32_t chunk_w  = std::max<std::uint32_t>(1u, n_tokens);
        const std::uint32_t mid      = std::min<std::uint32_t>(la_end, la_begin + chunk_w);

        auto apply_la_span = [&](std::uint32_t c_beg, std::uint32_t c_end, int avoid_slot) -> int {
            if (c_beg >= c_end) {
                return -1;
            }
            for (int si = 0; si < 2; ++si) {
                const auto & e = ls.la_cache[si];
                if (e.meta_gen == step_meta_gen_ && e.meta_gen != 0u &&
                    e.top_k_ptr == top_k_data && e.top_score_ptr == top_score_data &&
                    e.n_top_pool == n_top_pool && e.tok_begin == c_beg && e.tok_end == c_end) {
                    for (std::uint32_t p : e.pages) {
                        const std::int32_t s = ls.page_to_slot[p];
                        if (s >= 0) {
                            ls.slot_lookahead_gen[s] = ls.step_gen;
                        }
                    }
                    return si;
                }
            }
            int dst_slot = (avoid_slot >= 0) ? (1 - avoid_slot) : static_cast<int>(ls.la_cache_next_slot & 1u);
            ls.la_cache_next_slot = static_cast<std::uint32_t>(1 - dst_slot);
            auto & e = ls.la_cache[dst_slot];
            e.meta_gen = step_meta_gen_;
            e.top_k_ptr = top_k_data;
            e.top_score_ptr = top_score_data;
            e.n_top_pool = n_top_pool;
            e.tok_begin = c_beg;
            e.tok_end = c_end;
            e.pages.clear();
            if (++ls.la_seen_epoch == 0u) {
                std::fill(ls.scratch_la_seen.begin(), ls.scratch_la_seen.end(), 0u);
                ls.la_seen_epoch = 1u;
            }
            const std::uint32_t lep = ls.la_seen_epoch;
            for (std::uint32_t tf = c_beg; tf < c_end; ++tf) {
                const std::int32_t * tk_row = top_k_data + static_cast<std::size_t>(tf) * n_top_pool;
                const float * ts_row = top_score_data + static_cast<std::size_t>(tf) * n_top_pool;
                for (std::uint32_t j = 0u; j < n_top_pool; ++j) {
                    const float sc = ts_row[j];
                    if (!(sc > -std::numeric_limits<float>::infinity())) {
                        continue;
                    }
                    const std::int32_t pid = tk_row[j];
                    if (pid < 0 || static_cast<std::uint32_t>(pid) >= n_pool_avail) {
                        continue;
                    }
                    const PidLayout & pl = pid_layouts[static_cast<std::uint32_t>(pid)];
                    if (pl.has_c0) {
                        const std::uint32_t p = pl.c0_page;
                        if (ls.scratch_la_seen[p] != lep) {
                            ls.scratch_la_seen[p] = lep;
                            e.pages.push_back(p);
                            const std::int32_t s = ls.page_to_slot[p];
                            if (s >= 0) {
                                ls.slot_lookahead_gen[s] = ls.step_gen;
                            }
                        }
                    }
                }
            }
            return dst_slot;
        };

        auto try_pd_la = [&](std::uint32_t c_beg, std::uint32_t c_end) -> bool {
            if (!pd_session_matches || pd_slots_.empty() || pd_chunk_size_ == 0u) {
                return false;
            }
            if ((c_beg % pd_chunk_size_) != 0u) {
                return false;
            }
            const std::uint32_t future_c = c_beg / pd_chunk_size_;
            if (future_c <= pd_cur_chunk || future_c >= pd_n_chunks_) {
                return false;
            }
            const std::uint32_t exp_end = std::min<std::uint32_t>(n_tokens_total, future_c * pd_chunk_size_ + pd_chunk_size_);
            if (c_end != exp_end) {
                return false;
            }
            const std::uint32_t win = static_cast<std::uint32_t>(pd_slots_.size());
            if (future_c - pd_cur_chunk >= win) {
                return false;
            }
            const PredecodeSlot * la_slot = pd_slots_[future_c % win].get();
            if (la_slot->ready_tag.load(std::memory_order_acquire) != make_pd_tag(pd_session_id_, future_c)) {
                return false;
            }
            for (std::uint32_t p : la_slot->la_c0_pages) {
                const std::int32_t s = ls.page_to_slot[p];
                if (s >= 0) {
                    ls.slot_lookahead_gen[s] = ls.step_gen;
                }
            }
            return true;
        };

        int s1 = -1;
        if (!try_pd_la(la_begin, mid)) {
            s1 = apply_la_span(la_begin, mid, -1);
        }
        if (mid < la_end && !try_pd_la(mid, la_end)) {
            (void)apply_la_span(mid, la_end, s1);
        }
    }
    const auto tp_la = prof ? SteadyClock::now() : t_start;
    if (prof) {
        pb.lookahead_ns.fetch_add(
            static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(tp_la - tp_s2).count()),
            std::memory_order_relaxed);
    }

    // Pass 1: Protect all already-resident hit pages first (S3-FIFO/2Q touch & promotion).
    std::uint64_t local_promotions = 0ULL;
    for (std::uint32_t p : ls.scratch_pages) {
        const std::int32_t s = ls.page_to_slot[p];
        if (s >= 0) {
            ls.slot_pin_gen[s] = ls.step_gen;
            queue_touch_hit(ls, s, p, local_promotions);
        }
    }

    // Pass 2: Allocate or evict unpinned slots for missing pages (O(N) S3-FIFO/2Q cursors + lookahead).
    EvictCursors ec{};
    ec.prob_no_la = ls.prob_tail;
    ec.prot_no_la = ls.prot_tail;
    std::uint64_t step_evictions = 0ULL;
    for (std::uint32_t p : ls.scratch_pages) {
        if (ls.page_to_slot[p] >= 0) {
            continue;
        }
        bool evicted = false;
        const std::int32_t s = alloc_or_evict_slot(ls, p, ec, evicted);
        if (s < 0) {
            pd_end_guard.drain_on_exit = true;
            overflow_errors_.fetch_add(1ULL, std::memory_order_relaxed);
            std::fprintf(stderr,
                         "[ppr-stream-kv] ERROR layer=%d CS pool overflow: needed %zu distinct pages > cs_slots=%u "
                         "(G=%u, n_tokens=%u)\n",
                         il, ls.scratch_pages.size(), cs_slots_, G, n_tokens);
            return false;
        }
        if (evicted) {
            ++step_evictions;
        }
    }
    if (local_promotions + ec.local_promotions > 0ULL) {
        s3_promotions_.fetch_add(local_promotions + ec.local_promotions, std::memory_order_relaxed);
    }
    if (ec.local_la_avoids > 0ULL) {
        lookahead_avoids_.fetch_add(ec.local_la_avoids, std::memory_order_relaxed);
    }
    if (step_evictions > 0ULL) {
        page_evictions_.fetch_add(step_evictions, std::memory_order_relaxed);
    }
    const auto tp_p12 = prof ? SteadyClock::now() : t_start;
    if (prof) {
        pb.pass12_s3fifo_ns.fetch_add(
            static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(tp_p12 - tp_la).count()),
            std::memory_order_relaxed);
    }

    // Step 2c (Step A.3 + Item 4): Decode & speculative-verify in-place GPU direct write.
    if (inplace_decode_wr && commit_writes && n_tokens_total >= 1u && n_tokens_total <= 16u &&
        !step_write_cells_.empty()) {
        const std::uint32_t n_inpl = std::min<std::uint32_t>(
            n_tokens_total, static_cast<std::uint32_t>(step_write_cells_.size()));
        std::uint64_t inpl_ok = 0;
        for (std::uint32_t t = 0u; t < n_inpl; ++t) {
            const std::int64_t cell_i64 = step_write_cells_[t];
            if (cell_i64 < 0 || static_cast<std::uint64_t>(cell_i64) >= cfg_.kv_size) {
                continue;
            }
            const std::uint32_t cell = static_cast<std::uint32_t>(cell_i64);
            const std::uint32_t p = cell / G;
            const std::uint32_t off = cell % G;
            const std::int32_t s = ls.page_to_slot[p];
            if (s >= 0) {
                cb.inplace_wr_rows[t] = static_cast<std::int64_t>(static_cast<std::uint32_t>(s) * G + off);
                ls.slot_row_valid_mask[s] |= (1u << off);
                ++inpl_ok;
            }
        }
        if (inpl_ok > 0u) {
            inplace_decode_writes_.fetch_add(inpl_ok, std::memory_order_relaxed);
        }
    }
    const auto tp_inpl = prof ? SteadyClock::now() : t_start;
    if (prof) {
        pb.inplace_ns.fetch_add(
            static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(tp_inpl - tp_p12).count()),
            std::memory_order_relaxed);
    }

    // -------------------------------------------------------------------------
    // Pass 3: Collect missing 4-token sub-blocks via O(slots) per-slot subblock bitmask
    // and submit either packed Pinned Staging H2D or coalesced direct upload.
    // Phase 1B: Defer ggml_backend_synchronize(upload_backend_) until AFTER Step 3
    // table/mask build completes (overlaps GPU DMA with Step 3 CPU work while keeping
    // pinned/host/stage buffer lifetimes 100% bounded before callback return).
    // -------------------------------------------------------------------------
    ls.scratch_missing.clear();
    ls.scratch_missing_slots.clear();
    ls.scratch_step_miss_slots.clear();
    std::uint64_t step_rows_needed = 0ULL;
    std::uint64_t step_hits = 0ULL;
    std::uint64_t step_misses = 0ULL;
    std::uint64_t step_unique_misses = 0ULL;

    auto record_cell_access = [&](std::uint32_t c, std::uint64_t mult) {
        const std::uint32_t p = c / G;
        const std::uint32_t off = c % G;
        const std::int32_t s = ls.page_to_slot[p];
        if (s < 0) {
            return;
        }
        const std::uint32_t bit = (1u << off);
        if ((ls.slot_row_valid_mask[s] & bit) != 0u) {
            step_hits += mult;
        } else {
            step_misses += mult;
            const std::uint32_t su = static_cast<std::uint32_t>(s);
            if ((ls.scratch_step_miss_mask[su] & bit) == 0u) {
                if (ls.scratch_step_miss_mask[su] == 0u) {
                    ls.scratch_step_miss_slots.push_back(su);
                }
                ls.scratch_step_miss_mask[su] |= bit;
                ++step_unique_misses;
            }
            const std::uint32_t sb_bit = (1u << (off / B));
            if ((ls.scratch_missing_sb_mask[su] & sb_bit) == 0u) {
                if (ls.scratch_missing_sb_mask[su] == 0u) {
                    ls.scratch_missing_slots.push_back(su);
                }
                ls.scratch_missing_sb_mask[su] |= sb_bit;
            }
        }
    };

    if (grouped_multi) {
        const std::size_t n_gpids = ls.scratch_group_pids.size();
        for (std::size_t i = 0u; i < n_gpids; ++i) {
            const std::uint32_t upid = ls.scratch_group_pids[i];
            const std::uint64_t mult = static_cast<std::uint64_t>(ls.scratch_group_counts[i]);
            const PidLayout & pl = pid_layouts[upid];
            if (pl.fast_contig) {
                step_rows_needed += mult * static_cast<std::uint64_t>(step_kpool_);
                const std::int32_t s = ls.page_to_slot[pl.page];
                if (s < 0) {
                    continue;
                }
                const std::uint32_t su = static_cast<std::uint32_t>(s);
                const std::uint32_t valid = ls.slot_row_valid_mask[su];
                const std::uint32_t miss_bits = pl.row_mask & ~valid;
                if (miss_bits == 0u) {
                    step_hits += mult * static_cast<std::uint64_t>(step_kpool_);
                } else {
                    const std::uint32_t n_miss = popcnt32(miss_bits);
                    step_hits += mult * static_cast<std::uint64_t>(step_kpool_ - n_miss);
                    step_misses += mult * static_cast<std::uint64_t>(n_miss);
                    const std::uint32_t prev_mm = ls.scratch_step_miss_mask[su];
                    const std::uint32_t new_mm = miss_bits & ~prev_mm;
                    if (new_mm != 0u) {
                        if (prev_mm == 0u) {
                            ls.scratch_step_miss_slots.push_back(su);
                        }
                        ls.scratch_step_miss_mask[su] = prev_mm | miss_bits;
                        step_unique_misses += static_cast<std::uint64_t>(popcnt32(new_mm));
                    }
                    const std::uint32_t sb_bit = (1u << pl.subblock);
                    if ((ls.scratch_missing_sb_mask[su] & sb_bit) == 0u) {
                        if (ls.scratch_missing_sb_mask[su] == 0u) {
                            ls.scratch_missing_slots.push_back(su);
                        }
                        ls.scratch_missing_sb_mask[su] |= sb_bit;
                    }
                }
            } else {
                const std::int32_t * members =
                    step_pool_idxs_.data() + static_cast<std::size_t>(upid) * step_kpool_;
                for (std::uint32_t m = 0u; m < step_kpool_; ++m) {
                    const std::int32_t c = members[m];
                    if (c >= 0 && static_cast<std::uint32_t>(c) < n_kv) {
                        step_rows_needed += mult;
                        record_cell_access(static_cast<std::uint32_t>(c), mult);
                    }
                }
            }
        }
        for (std::int32_t c_i32 : ls.scratch_tail_cells) {
            ++step_rows_needed;
            record_cell_access(static_cast<std::uint32_t>(c_i32), 1ULL);
        }
    } else {
        step_rows_needed = static_cast<std::uint64_t>(ls.scratch_cells.size());
        for (std::int32_t c_i32 : ls.scratch_cells) {
            record_cell_access(static_cast<std::uint32_t>(c_i32), 1ULL);
        }
    }

    for (std::uint32_t su : ls.scratch_step_miss_slots) {
        ls.scratch_step_miss_mask[su] = 0u;
    }
    ls.scratch_step_miss_slots.clear();

    rows_needed_.fetch_add(step_rows_needed, std::memory_order_relaxed);
    cs_row_hits_.fetch_add(step_hits, std::memory_order_relaxed);
    cs_row_misses_.fetch_add(step_misses, std::memory_order_relaxed);
    min_required_miss_bytes_.fetch_add(
        step_unique_misses * (ls.k_row_bytes + ls.v_row_bytes), std::memory_order_relaxed);

    bool pending_upload_sync = false;
    bool pending_upload_packed = false;
    std::uint64_t h2d_pre_sync_ns = 0ULL;
    std::uint64_t h2d_step_bytes = 0ULL;

    const bool ops_allows_packed =
        (stream_move_ops_.should_use_packed_scatter != nullptr)
            ? stream_move_ops_.should_use_packed_scatter(&stream_move_ops_, scatter_n, upload_backend_ != nullptr)
            : (gpu_scatter_ready_ && scatter_n > 0u && upload_backend_ != nullptr);
    const bool use_packed_scatter =
        ops_allows_packed &&
        pinned_k_ptr_[0] != nullptr && pinned_v_ptr_[0] != nullptr &&
        pinned_k_ptr_[1] != nullptr && pinned_v_ptr_[1] != nullptr &&
        gpu_stage_k_ != nullptr && gpu_stage_v_ != nullptr;

    // Check if Phase 3A AHEAD candidate pack matches this exact (il, session, chunk, versions, scatter_n).
    const bool ahead_can_use =
        ahead_ready_ && use_packed_scatter && pd_session_matches && pd_cur_chunk > 0u &&
        ahead_il_ == il && ahead_session_id_ == pd_session_id_ &&
        ahead_chunk_idx_ == pd_cur_chunk && ahead_scatter_n_ == scatter_n &&
        ahead_layout_ver_ == step_meta_gen_ && ahead_host_ver_ == ls.host_ver &&
        ahead_slot_gen_ == ls.slot_gen;
    ahead_ready_ = false; // consumed or discarded right now

    if (!ls.scratch_missing_slots.empty()) {
        // Sort unique missing slots and update slot_row_valid_mask (keep scratch_missing_sb_mask live until
        // after AHEAD verification so verification is O(ahead_entries) without hash tables).
        std::sort(ls.scratch_missing_slots.begin(), ls.scratch_missing_slots.end());
        for (std::uint32_t su : ls.scratch_missing_slots) {
            std::uint32_t sbm = ls.scratch_missing_sb_mask[su];
            const std::uint32_t lp = static_cast<std::uint32_t>(ls.slot_to_page[su]);
            std::uint32_t valid_add = 0u;
            while (sbm != 0u) {
                const std::uint32_t sb = ctz32(sbm);
                sbm &= (sbm - 1u);
                if (!ahead_can_use) {
                    ls.scratch_missing.push_back({su, lp, sb});
                }
                const std::uint32_t sb_start = sb * B;
                const std::uint32_t sb_end = std::min<std::uint32_t>(G, sb_start + B);
                for (std::uint32_t r = sb_start; r < sb_end; ++r) {
                    if (lp * G + r < cfg_.kv_size) {
                        valid_add |= (1u << r);
                    }
                }
            }
            ls.slot_row_valid_mask[su] |= valid_add;
            if (!ahead_can_use) {
                ls.scratch_missing_sb_mask[su] = 0u;
            }
        }
        if (!ahead_can_use) {
            ls.scratch_missing_slots.clear();
        }

        const auto t_h2d0 = SteadyClock::now();
        if (prof) {
            pb.pass3_miss_dedup_ns.fetch_add(
                static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t_h2d0 - tp_inpl).count()),
                std::memory_order_relaxed);
        }
        std::uint64_t calls = 0;
        std::uint64_t api_calls = 0;
        std::uint64_t up_rows = 0;

        if (use_packed_scatter && ahead_can_use && ahead_total_rows_ > 0u) {
            // Phase 3A Main-Thread 1-Gen Verification & Commit against pre-packed AHEAD pinned buffer!
            const std::uint32_t active_buf = ahead_buf_idx_;
            std::uint8_t * pk = pinned_k_ptr_[active_buf];
            std::uint8_t * pv = pinned_v_ptr_[active_buf];
            const std::size_t k_rb = static_cast<std::size_t>(ls.k_row_bytes);
            const std::size_t v_rb = static_cast<std::size_t>(ls.v_row_bytes);

            std::uint64_t overpacked = 0ULL;
            for (const auto & e : ahead_entries_) {
                const std::int32_t s = ls.page_to_slot[e.logical_page];
                const std::uint32_t sb_bit = (1u << e.subblock);
                if (s >= 0 && (ls.scratch_missing_sb_mask[s] & sb_bit) != 0u) {
                    const std::uint32_t cs_row_start = static_cast<std::uint32_t>(s) * G + e.subblock * B;
                    for (std::uint32_t r = 0u; r < e.n_rows; ++r) {
                        cb.scatter_rows[e.packed_off + r] = static_cast<std::int64_t>(cs_row_start + r);
                    }
                    ls.scratch_missing_sb_mask[s] &= ~sb_bit;
                } else {
                    // Over-packed candidate row: scatter_rows[packed_off..+n_rows] remains dump_row (safely ignored).
                    ++overpacked;
                }
            }
            std::uint32_t packed = ahead_total_rows_;
            std::uint64_t underpacked = 0ULL;

            // Collect any uncovered real missing subblocks (under-packed or excess beyond scatter_n).
            for (std::uint32_t su : ls.scratch_missing_slots) {
                std::uint32_t sbm = ls.scratch_missing_sb_mask[su];
                ls.scratch_missing_sb_mask[su] = 0u;
                if (sbm == 0u) {
                    continue;
                }
                const std::uint32_t lp = static_cast<std::uint32_t>(ls.slot_to_page[su]);
                while (sbm != 0u) {
                    const std::uint32_t sb = ctz32(sbm);
                    sbm &= (sbm - 1u);
                    const std::uint32_t cs_row_start = su * G + sb * B;
                    const std::uint32_t log_row_start = lp * G + sb * B;
                    const std::uint32_t n_rows = std::min<std::uint32_t>(B, cfg_.kv_size - log_row_start);
                    if (packed + n_rows <= scatter_n) {
                        std::memcpy(pk + static_cast<std::size_t>(packed) * k_rb,
                                    ls.host_k.data() + static_cast<std::size_t>(log_row_start) * k_rb,
                                    static_cast<std::size_t>(n_rows) * k_rb);
                        std::memcpy(pv + static_cast<std::size_t>(packed) * v_rb,
                                    ls.host_v.data() + static_cast<std::size_t>(log_row_start) * v_rb,
                                    static_cast<std::size_t>(n_rows) * v_rb);
                        for (std::uint32_t r = 0u; r < n_rows; ++r) {
                            cb.scatter_rows[packed + r] = static_cast<std::int64_t>(cs_row_start + r);
                        }
                        packed += n_rows;
                        ++underpacked;
                    } else {
                        ls.scratch_missing.push_back({su, lp, sb});
                    }
                }
            }
            ls.scratch_missing_slots.clear();
            now_pinned_idx_ = active_buf;
            ahead_pack_hits_.fetch_add(1ULL, std::memory_order_relaxed);
            if (overpacked > 0ULL) {
                ahead_overpacked_blocks_.fetch_add(overpacked, std::memory_order_relaxed);
            }
            if (underpacked > 0ULL) {
                ahead_underpacked_blocks_.fetch_add(underpacked, std::memory_order_relaxed);
            }

            const auto tp_pack = prof ? SteadyClock::now() : t_h2d0;
            if (prof) {
                pb.pack_memcpy_ns.fetch_add(
                    static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(tp_pack - t_h2d0).count()),
                    std::memory_order_relaxed);
            }
            if (packed > 0u) {
                ggml_backend_tensor_set_async(
                    upload_backend_, gpu_stage_k_, pk, 0,
                    static_cast<std::size_t>(packed) * k_rb);
                ggml_backend_tensor_set_async(
                    upload_backend_, gpu_stage_v_, pv, 0,
                    static_cast<std::size_t>(packed) * v_rb);
                ++calls;
                api_calls += 2u;
                up_rows += packed;
                packed_scatter_batches_.fetch_add(1ULL, std::memory_order_relaxed);
            }
            const auto tp_sub = prof ? SteadyClock::now() : t_h2d0;
            if (prof) {
                pb.h2d_submit_ns.fetch_add(
                    static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(tp_sub - tp_pack).count()),
                    std::memory_order_relaxed);
            }
            // Excess beyond scatter_n falls back cleanly to coalesced direct async upload (strictly post-FA(k)).
            std::size_t idx = 0u;
            std::uint64_t fb_rows = 0ULL;
            while (idx < ls.scratch_missing.size()) {
                const auto & first = ls.scratch_missing[idx];
                const std::uint32_t cs_row_start = first.cs_slot * G + first.subblock * B;
                const std::uint32_t log_row_start = first.logical_page * G + first.subblock * B;
                std::uint32_t run_rows = std::min<std::uint32_t>(B, cfg_.kv_size - log_row_start);
                std::uint32_t cur_cs_end = cs_row_start + run_rows;
                std::uint32_t cur_log_end = log_row_start + run_rows;
                ++idx;
                while (idx < ls.scratch_missing.size()) {
                    const auto & nxt = ls.scratch_missing[idx];
                    const std::uint32_t nxt_cs = nxt.cs_slot * G + nxt.subblock * B;
                    const std::uint32_t nxt_log = nxt.logical_page * G + nxt.subblock * B;
                    if (nxt_cs == cur_cs_end && nxt_log == cur_log_end && nxt_log < cfg_.kv_size) {
                        const std::uint32_t add = std::min<std::uint32_t>(B, cfg_.kv_size - nxt_log);
                        run_rows += add;
                        cur_cs_end += add;
                        cur_log_end += add;
                        ++idx;
                    } else {
                        break;
                    }
                }
                upload_range(ls, cs_row_start, log_row_start, run_rows, /*use_async=*/true);
                ++calls;
                api_calls += 2u;
                up_rows += run_rows;
                fb_rows += run_rows;
            }
            const auto tp_fb = prof ? SteadyClock::now() : t_h2d0;
            if (prof && fb_rows > 0ULL) {
                pb.h2d_direct_fallback_ns.fetch_add(
                    static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(tp_fb - tp_sub).count()),
                    std::memory_order_relaxed);
                pb.h2d_direct_fallback_bytes.fetch_add(
                    fb_rows * (ls.k_row_bytes + ls.v_row_bytes), std::memory_order_relaxed);
            }
            if (calls > 0u) {
                pending_upload_sync = true;
                pending_upload_packed = true;
            }
        } else if (use_packed_scatter) {
            if (ahead_can_use) {
                // Edge case: AHEAD predicted 0 misses but real misses occurred (under-pack fallback).
                for (std::uint32_t su : ls.scratch_missing_slots) {
                    std::uint32_t sbm = ls.scratch_missing_sb_mask[su];
                    ls.scratch_missing_sb_mask[su] = 0u;
                    const std::uint32_t lp = static_cast<std::uint32_t>(ls.slot_to_page[su]);
                    while (sbm != 0u) {
                        const std::uint32_t sb = ctz32(sbm);
                        sbm &= (sbm - 1u);
                        ls.scratch_missing.push_back({su, lp, sb});
                    }
                }
                ls.scratch_missing_slots.clear();
            }
            if (grouped_multi && n_tokens_total > 16u && tok_begin > 0u && max_worker_threads_ > 0u) {
                ahead_pack_fallbacks_.fetch_add(1ULL, std::memory_order_relaxed);
            }
            std::uint8_t * pk = pinned_k_ptr_[now_pinned_idx_];
            std::uint8_t * pv = pinned_v_ptr_[now_pinned_idx_];
            // Precompute exact per-subblock row counts & prefix offsets (handles partial tail subblock & scatter_n cap).
            const std::size_t n_miss = ls.scratch_missing.size();
            pack_row_offs_.clear();
            pack_row_cnts_.clear();
            if (pack_row_offs_.capacity() < n_miss) {
                pack_row_offs_.reserve(n_miss);
                pack_row_cnts_.reserve(n_miss);
            }
            std::uint32_t packed = 0u;
            std::size_t idx = 0u;
            const std::size_t k_rb = static_cast<std::size_t>(ls.k_row_bytes);
            const std::size_t v_rb = static_cast<std::size_t>(ls.v_row_bytes);
            while (idx < n_miss) {
                const auto & ms = ls.scratch_missing[idx];
                const std::uint32_t log_row_start = ms.logical_page * G + ms.subblock * B;
                const std::uint32_t n_rows = std::min<std::uint32_t>(B, cfg_.kv_size - log_row_start);
                if (packed + n_rows > scatter_n) {
                    break;
                }
                pack_row_offs_.push_back(packed);
                pack_row_cnts_.push_back(n_rows);
                packed += n_rows;
                ++idx;
            }
            if (idx > 0u) {
                pack_job_.hk = ls.host_k.data();
                pack_job_.hv = ls.host_v.data();
                pack_job_.pk = pk;
                pack_job_.pv = pv;
                pack_job_.sc = cb.scatter_rows.data();
                pack_job_.missing = ls.scratch_missing.data();
                pack_job_.row_offs = pack_row_offs_.data();
                pack_job_.row_cnts = pack_row_cnts_.data();
                pack_job_.n_blocks = idx;
                pack_job_.G = G;
                pack_job_.B = B;
                pack_job_.k_rb = k_rb;
                pack_job_.v_rb = v_rb;

                const std::uint64_t pack_bytes = static_cast<std::uint64_t>(packed) * (ls.k_row_bytes + ls.v_row_bytes);
                std::uint32_t n_pack_threads = 1u;
                if (pack_bytes >= (384ULL << 10) && idx >= 32u && max_worker_threads_ > 0u) {
                    const std::uint32_t want_t = (pack_bytes >= (1024ULL << 10)) ? 8u : 4u;
                    n_pack_threads = std::min<std::uint32_t>(want_t, max_worker_threads_ + 1u);
                }
                execute_parallel_pack(n_pack_threads);
            }
            const auto tp_pack = prof ? SteadyClock::now() : t_h2d0;
            if (prof) {
                pb.pack_memcpy_ns.fetch_add(
                    static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(tp_pack - t_h2d0).count()),
                    std::memory_order_relaxed);
            }
            if (packed > 0u) {
                ggml_backend_tensor_set_async(
                    upload_backend_, gpu_stage_k_, pk, 0,
                    static_cast<std::size_t>(packed) * k_rb);
                ggml_backend_tensor_set_async(
                    upload_backend_, gpu_stage_v_, pv, 0,
                    static_cast<std::size_t>(packed) * v_rb);
                ++calls;
                api_calls += 2u;
                up_rows += packed;
                packed_scatter_batches_.fetch_add(1ULL, std::memory_order_relaxed);
            }
            const auto tp_sub = prof ? SteadyClock::now() : t_h2d0;
            if (prof) {
                pb.h2d_submit_ns.fetch_add(
                    static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(tp_sub - tp_pack).count()),
                    std::memory_order_relaxed);
            }
            // Rare excess beyond scatter_n (if any) falls back cleanly to batched async upload.
            std::uint64_t fb_rows = 0;
            while (idx < ls.scratch_missing.size()) {
                const auto & first = ls.scratch_missing[idx];
                const std::uint32_t cs_row_start = first.cs_slot * G + first.subblock * B;
                const std::uint32_t log_row_start = first.logical_page * G + first.subblock * B;
                std::uint32_t run_rows = std::min<std::uint32_t>(B, cfg_.kv_size - log_row_start);
                std::uint32_t cur_cs_end = cs_row_start + run_rows;
                std::uint32_t cur_log_end = log_row_start + run_rows;
                ++idx;
                while (idx < ls.scratch_missing.size()) {
                    const auto & nxt = ls.scratch_missing[idx];
                    const std::uint32_t nxt_cs = nxt.cs_slot * G + nxt.subblock * B;
                    const std::uint32_t nxt_log = nxt.logical_page * G + nxt.subblock * B;
                    if (nxt_cs == cur_cs_end && nxt_log == cur_log_end && nxt_log < cfg_.kv_size) {
                        const std::uint32_t add = std::min<std::uint32_t>(B, cfg_.kv_size - nxt_log);
                        run_rows += add;
                        cur_cs_end += add;
                        cur_log_end += add;
                        ++idx;
                    } else {
                        break;
                    }
                }
                upload_range(ls, cs_row_start, log_row_start, run_rows, /*use_async=*/true);
                ++calls;
                api_calls += 2u;
                up_rows += run_rows;
                fb_rows += run_rows;
            }
            const auto tp_fb = prof ? SteadyClock::now() : t_h2d0;
            if (prof && fb_rows > 0ULL) {
                pb.h2d_direct_fallback_ns.fetch_add(
                    static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(tp_fb - tp_sub).count()),
                    std::memory_order_relaxed);
                pb.h2d_direct_fallback_bytes.fetch_add(
                    fb_rows * (ls.k_row_bytes + ls.v_row_bytes), std::memory_order_relaxed);
            }
            if (calls > 0u) {
                pending_upload_sync = true;
                pending_upload_packed = true;
            }
        } else {
            const bool use_async =
                upload_backend_ != nullptr &&
                ls.cs_k != nullptr && ls.cs_v != nullptr &&
                ls.cs_k->buffer != nullptr && ls.cs_v->buffer != nullptr &&
                ggml_backend_get_default_buffer_type(upload_backend_) == ggml_backend_buffer_get_type(ls.cs_k->buffer) &&
                ggml_backend_get_default_buffer_type(upload_backend_) == ggml_backend_buffer_get_type(ls.cs_v->buffer);

            std::size_t idx = 0;
            while (idx < ls.scratch_missing.size()) {
                const auto & first = ls.scratch_missing[idx];
                const std::uint32_t cs_row_start = first.cs_slot * G + first.subblock * B;
                const std::uint32_t log_row_start = first.logical_page * G + first.subblock * B;
                std::uint32_t run_rows = std::min<std::uint32_t>(B, cfg_.kv_size - log_row_start);
                std::uint32_t cur_cs_end = cs_row_start + run_rows;
                std::uint32_t cur_log_end = log_row_start + run_rows;
                ++idx;

                while (idx < ls.scratch_missing.size()) {
                    const auto & nxt = ls.scratch_missing[idx];
                    const std::uint32_t nxt_cs = nxt.cs_slot * G + nxt.subblock * B;
                    const std::uint32_t nxt_log = nxt.logical_page * G + nxt.subblock * B;
                    if (nxt_cs == cur_cs_end && nxt_log == cur_log_end && nxt_log < cfg_.kv_size) {
                        const std::uint32_t add = std::min<std::uint32_t>(B, cfg_.kv_size - nxt_log);
                        run_rows += add;
                        cur_cs_end += add;
                        cur_log_end += add;
                        ++idx;
                    } else {
                        break;
                    }
                }

                upload_range(ls, cs_row_start, log_row_start, run_rows, use_async);
                ++calls;
                api_calls += 2u;
                up_rows += run_rows;
            }
            if (use_async && calls > 0u) {
                pending_upload_sync = true;
            }
        }

        const auto t_h2d_sub_end = SteadyClock::now();
        h2d_pre_sync_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t_h2d_sub_end - t_h2d0).count());
        h2d_step_bytes = up_rows * (ls.k_row_bytes + ls.v_row_bytes);
        h2d_calls_.fetch_add(calls, std::memory_order_relaxed);
        h2d_api_calls_.fetch_add(api_calls, std::memory_order_relaxed);
        h2d_rows_uploaded_.fetch_add(up_rows, std::memory_order_relaxed);
        h2d_bytes_uploaded_.fetch_add(h2d_step_bytes, std::memory_order_relaxed);
        if (!pending_upload_sync) {
            h2d_upload_ns_.fetch_add(h2d_pre_sync_ns, std::memory_order_relaxed);
            if (n_tokens_total <= 16u) {
                dec_h2d_upload_ns_.fetch_add(h2d_pre_sync_ns, std::memory_order_relaxed);
                dec_h2d_bytes_.fetch_add(h2d_step_bytes, std::memory_order_relaxed);
            }
        }
    } else if (prof) {
        pb.pass3_miss_dedup_ns.fetch_add(
            static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - tp_inpl).count()),
            std::memory_order_relaxed);
    }

    // RAII safety net: guarantees pending async H2D ALWAYS completes before execute_layer_sync returns
    // (even on early error return), protecting pinned_k/v and host_k/v source buffer lifetimes.
    struct UploadSyncGuard {
        ggml_backend_t backend = nullptr;
        bool * pending = nullptr;
        ~UploadSyncGuard() {
            if (pending && *pending && backend) {
                ggml_backend_synchronize(backend);
                *pending = false;
            }
        }
    } upload_sync_guard{ upload_backend_, &pending_upload_sync };

    const auto tp_s3_begin = prof ? SteadyClock::now() : t_start;
    // -------------------------------------------------------------------------
    // Step 3: Emit output CS row list / attention mask for FlashAttention
    // (overlaps on CPU with in-flight GPU H2D DMA from Pass 3!).
    // -------------------------------------------------------------------------
    if (mode == ExecMode::cs_mask_direct) {
        auto * out_f16 = static_cast<std::uint16_t *>(dst_data);
        std::fill_n(out_f16, static_cast<std::size_t>(cfg_.cs_size) * n_tokens, kF16NegInf);
        for (std::uint32_t t = 0u; t < n_tokens; ++t) {
            std::uint16_t * row_mask = out_f16 + static_cast<std::size_t>(t) * cfg_.cs_size;
            for (std::uint32_t k = ls.scratch_tok_off[t]; k < ls.scratch_tok_off[t + 1u]; ++k) {
                const std::uint32_t c = static_cast<std::uint32_t>(ls.scratch_cells[k]);
                const std::int32_t s = ls.page_to_slot[c / G];
                const std::uint32_t cs_row = static_cast<std::uint32_t>(s) * G + (c % G);
                row_mask[cs_row] = kF16Zero;
            }
        }
    } else if (mode == ExecMode::rows_and_mask_compact) {
        auto * out_rows = static_cast<std::int32_t *>(dst_data);
        std::sort(ls.scratch_cells.begin(), ls.scratch_cells.end());
        ls.scratch_cells.erase(
            std::unique(ls.scratch_cells.begin(), ls.scratch_cells.end()),
            ls.scratch_cells.end());

        cb.mask_f16.assign(n_res, kF16NegInf);
        const std::uint32_t n_live = std::min<std::uint32_t>(
            n_res, static_cast<std::uint32_t>(ls.scratch_cells.size()));
        for (std::uint32_t i = 0u; i < n_live; ++i) {
            const std::uint32_t c = static_cast<std::uint32_t>(ls.scratch_cells[i]);
            const std::int32_t s = ls.page_to_slot[c / G];
            out_rows[i] = static_cast<std::int32_t>(static_cast<std::uint32_t>(s) * G + (c % G));
            cb.mask_f16[i] = kF16Zero;
        }
        for (std::uint32_t i = n_live; i < n_res; ++i) {
            out_rows[i] = 0;
        }
    } else {
        // Exact upstream top-k-mask.cu row table ordering:
        //   - n_group == 1: rank all n_top_pool picks ascending by (pid, orig_k), preserving dead-pick
        //     -1/-inf column holes and fixed query tail offset n_top_pool * step_kpool_.
        //   - n_group > 1: consume pre-extracted ascending live PIDs + query visibility bitmask from Step 2.
        const std::uint32_t n_grp = (n_tokens + n_group - 1u) / n_group;
        auto * out_rows = static_cast<std::int32_t *>(dst_data);
        cb.mask_f16.assign(static_cast<std::size_t>(n_res) * n_grp * n_group, kF16NegInf);

        if (n_group == 1u) {
            std::fill_n(out_rows, static_cast<std::size_t>(n_res) * n_grp, -1);
            for (std::uint32_t g = 0u; g < n_tokens; ++g) {
                const std::uint32_t t_abs = tok_begin + g;
                const std::int32_t * tk_row = top_k_data + static_cast<std::size_t>(t_abs) * n_top_pool;
                const float * ts_row = top_score_data + static_cast<std::size_t>(t_abs) * n_top_pool;
                std::int32_t * g_rows = out_rows + static_cast<std::size_t>(g) * n_res;
                std::uint16_t * g_mask = cb.mask_f16.data() + static_cast<std::size_t>(g) * n_res;

                auto emit_single = [&](std::uint32_t col, std::int32_t logical_c) {
                    if (col >= n_res) {
                        return;
                    }
                    if (logical_c >= 0 && static_cast<std::uint32_t>(logical_c) < n_kv) {
                        const std::uint32_t uc = static_cast<std::uint32_t>(logical_c);
                        const std::int32_t s = ls.page_to_slot[uc / G];
                        if (s >= 0) {
                            g_rows[col] = static_cast<std::int32_t>(static_cast<std::uint32_t>(s) * G + (uc % G));
                            g_mask[col] = kF16Zero;
                            return;
                        }
                    }
                    g_rows[col] = -1;
                };

                ls.scratch_ranked.clear();
                for (std::uint32_t k = 0u; k < n_top_pool; ++k) {
                    const std::int32_t pid = tk_row[k];
                    const bool live = (pid >= 0 && static_cast<std::uint32_t>(pid) < n_pool_avail &&
                                       (ts_row[k] > -std::numeric_limits<float>::infinity()));
                    ls.scratch_ranked.push_back({pid, k, live});
                }
                std::sort(ls.scratch_ranked.begin(), ls.scratch_ranked.end(),
                          [](const LayerState::RankedPick & a, const LayerState::RankedPick & b) {
                              return (a.pid != b.pid) ? (a.pid < b.pid) : (a.orig_k < b.orig_k);
                          });
                for (std::uint32_t r = 0u; r < n_top_pool; ++r) {
                    if (!ls.scratch_ranked[r].live) {
                        continue;
                    }
                    const std::uint32_t upid = static_cast<std::uint32_t>(ls.scratch_ranked[r].pid);
                    const std::uint32_t base = r * step_kpool_;
                    const PidLayout & pl = pid_layouts[upid];
                    if (pl.fast_contig && step_kpool_ == 4u && base + 4u <= n_res) {
                        const std::int32_t s = ls.page_to_slot[pl.page];
                        if (s >= 0) {
                            const std::int32_t cs0 = static_cast<std::int32_t>(static_cast<std::uint32_t>(s) * G + pl.off0);
                            g_rows[base + 0u] = cs0;
                            g_rows[base + 1u] = cs0 + 1;
                            g_rows[base + 2u] = cs0 + 2;
                            g_rows[base + 3u] = cs0 + 3;
                            std::memcpy(g_mask + base, kF16Zero4, sizeof(kF16Zero4));
                            continue;
                        }
                    }
                    const std::int32_t * members =
                        step_pool_idxs_.data() + static_cast<std::size_t>(upid) * step_kpool_;
                    for (std::uint32_t m = 0u; m < step_kpool_; ++m) {
                        emit_single(base + m, members[m]);
                    }
                }
                const std::uint32_t e_extra = n_top_pool * step_kpool_;
                if (t_abs < step_n_tokens_ && step_n_tail_ > 0u && !step_tail_idxs_.empty()) {
                    const std::int32_t * tail_row =
                        step_tail_idxs_.data() + static_cast<std::size_t>(t_abs) * step_n_tail_;
                    for (std::uint32_t m = 0u; m < step_n_tail_; ++m) {
                        emit_single(e_extra + m, tail_row[m]);
                    }
                }
            }
        } else {
            std::uint16_t * mask_base = cb.mask_f16.data();
            for (std::uint32_t g = 0u; g < n_grp; ++g) {
                const std::uint32_t t0 = g * n_group;
                const std::uint32_t t1 = std::min<std::uint32_t>(n_tokens, t0 + n_group);
                const std::uint32_t g_cnt = t1 - t0;
                std::int32_t * g_rows = out_rows + static_cast<std::size_t>(g) * n_res;

                auto emit_cell = [&](std::uint32_t col, std::int32_t logical_c, std::uint32_t rows_mask) {
                    if (col >= n_res) {
                        return;
                    }
                    std::int32_t cs_row = -1;
                    if (logical_c >= 0 && static_cast<std::uint32_t>(logical_c) < n_kv) {
                        const std::uint32_t uc = static_cast<std::uint32_t>(logical_c);
                        const std::int32_t s = ls.page_to_slot[uc / G];
                        if (s >= 0) {
                            cs_row = static_cast<std::int32_t>(static_cast<std::uint32_t>(s) * G + (uc % G));
                        }
                    }
                    g_rows[col] = cs_row;
                    if (cs_row >= 0 && rows_mask != 0u) {
                        std::uint32_t rm = rows_mask;
                        while (rm != 0u) {
                            const std::uint32_t j = ctz32(rm);
                            rm &= (rm - 1u);
                            mask_base[static_cast<std::size_t>(t0 + j) * n_res + col] = kF16Zero;
                        }
                    }
                };

                std::uint32_t col = 0u;
                const std::uint32_t p_beg = ls.scratch_group_pid_off[g];
                const std::uint32_t p_end = ls.scratch_group_pid_off[g + 1u];
                for (std::uint32_t pi = p_beg; pi < p_end; ++pi) {
                    const std::uint32_t upid = ls.scratch_group_pids[pi];
                    const std::uint32_t rows_mask = ls.scratch_group_rows[pi];
                    const PidLayout & pl = pid_layouts[upid];
                    if (pl.fast_contig && step_kpool_ == 4u && col + 4u <= n_res) {
                        const std::int32_t s = ls.page_to_slot[pl.page];
                        if (s >= 0) {
                            const std::int32_t cs0 = static_cast<std::int32_t>(static_cast<std::uint32_t>(s) * G + pl.off0);
                            g_rows[col + 0u] = cs0;
                            g_rows[col + 1u] = cs0 + 1;
                            g_rows[col + 2u] = cs0 + 2;
                            g_rows[col + 3u] = cs0 + 3;
                            std::uint32_t rm = rows_mask;
                            while (rm != 0u) {
                                const std::uint32_t j = ctz32(rm);
                                rm &= (rm - 1u);
                                std::memcpy(mask_base + static_cast<std::size_t>(t0 + j) * n_res + col,
                                            kF16Zero4, sizeof(kF16Zero4));
                            }
                            col += 4u;
                            continue;
                        }
                    }
                    const std::int32_t * members =
                        step_pool_idxs_.data() + static_cast<std::size_t>(upid) * step_kpool_;
                    for (std::uint32_t m = 0u; m < step_kpool_; ++m) {
                        emit_cell(col++, members[m], rows_mask);
                    }
                }

                const std::uint32_t e_extra = col;
                for (std::uint32_t j = 0u; j < n_group; ++j) {
                    const std::uint32_t t_abs = tok_begin + t0 + j;
                    const bool valid_row = (j < g_cnt) && (t_abs < step_n_tokens_) &&
                                           (step_n_tail_ > 0u) && !step_tail_idxs_.empty();
                    const std::int32_t * tail_row = valid_row
                        ? (step_tail_idxs_.data() + static_cast<std::size_t>(t_abs) * step_n_tail_)
                        : nullptr;
                    for (std::uint32_t m = 0u; m < step_n_tail_; ++m) {
                        emit_cell(e_extra + j * step_n_tail_ + m, tail_row ? tail_row[m] : -1, 1u << j);
                    }
                }
                const std::uint32_t end_col = std::min<std::uint32_t>(n_res, e_extra + n_group * step_n_tail_);
                if (end_col < n_res) {
                    std::fill_n(g_rows + end_col, n_res - end_col, -1);
                }
            }
        }
    }

    const auto tp_s3_end = (prof || pending_upload_sync) ? SteadyClock::now() : t_start;
    if (prof) {
        pb.step3_build_tables_ns.fetch_add(
            static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(tp_s3_end - tp_s3_begin).count()),
            std::memory_order_relaxed);
    }

    // Phase 1B: Complete deferred async H2D synchronization BEFORE callback returns.
    if (pending_upload_sync) {
        ggml_backend_synchronize(upload_backend_);
        pending_upload_sync = false;
        const auto tp_wait_end = SteadyClock::now();
        const std::uint64_t wait_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(tp_wait_end - tp_s3_end).count());
        if (prof && pending_upload_packed) {
            pb.h2d_wait_ns.fetch_add(wait_ns, std::memory_order_relaxed);
        }
        const std::uint64_t total_h2d_ns = h2d_pre_sync_ns + wait_ns;
        h2d_upload_ns_.fetch_add(total_h2d_ns, std::memory_order_relaxed);
        if (n_tokens_total <= 16u) {
            dec_h2d_upload_ns_.fetch_add(total_h2d_ns, std::memory_order_relaxed);
            dec_h2d_bytes_.fetch_add(h2d_step_bytes, std::memory_order_relaxed);
        }
    }

    // Phase 3A: Advance committed slot_gen and launch background AHEAD candidate packing for chunk k+1
    // into the opposite pinned buffer (runs concurrently while GPU executes Scatter(k) + FA(k), 0 extra VRAM).
    ++ls.slot_gen;
    if (grouped_multi && pd_session_matches && !is_last_chunk &&
        (pd_cur_chunk + 1u < pd_n_chunks_) && use_packed_scatter &&
        scatter_n > 0u && max_worker_threads_ > 0u) {
        start_ahead_pack(il, dense_idx, pd_session_id_, pd_cur_chunk + 1u, scatter_n,
                         1u - now_pinned_idx_, step_meta_gen_, ls.host_ver, ls.slot_gen);
    }

    const auto t_end = SteadyClock::now();
    if (prof) {
        ls.last_chunk_end_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t_end.time_since_epoch()).count());
        ls.last_chunk_tok_end = tok_begin + n_tokens;
    }
    const std::uint64_t step_cpu_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count());
    sync_steps_.fetch_add(1ULL, std::memory_order_relaxed);
    sync_cpu_ns_.fetch_add(step_cpu_ns, std::memory_order_relaxed);

    // Stage 1 (2-2) Decode/Verify 0-miss data-gate telemetry (separate from Prefill n_tokens_total > 16).
    if (n_tokens_total <= 16u) {
        dec_layer_steps_.fetch_add(1ULL, std::memory_order_relaxed);
        dec_sync_cpu_ns_.fetch_add(step_cpu_ns, std::memory_order_relaxed);
        if (step_misses == 0u) {
            dec_layer_zero_miss_.fetch_add(1ULL, std::memory_order_relaxed);
        } else if (step_misses <= 16u) {
            dec_layer_low_miss_.fetch_add(1ULL, std::memory_order_relaxed);
        } else {
            dec_layer_high_miss_.fetch_add(1ULL, std::memory_order_relaxed);
        }
        if (il == layers_.front().il && tok_begin == 0u) {
            cur_dec_step_had_miss_ = (step_misses > 0u);
        } else if (step_misses > 0u) {
            cur_dec_step_had_miss_ = true;
        }
        if (il == layers_.back().il && tok_begin + n_tokens >= n_tokens_total) {
            const bool zero_miss_all_layers = !cur_dec_step_had_miss_;
            dec_full_steps_.fetch_add(1ULL, std::memory_order_relaxed);
            if (zero_miss_all_layers) {
                dec_full_zero_miss_.fetch_add(1ULL, std::memory_order_relaxed);
            }
            if (n_tokens_total == 1u) {
                dec_single_steps_.fetch_add(1ULL, std::memory_order_relaxed);
                if (zero_miss_all_layers) {
                    dec_single_zero_miss_.fetch_add(1ULL, std::memory_order_relaxed);
                }
            } else {
                dec_verify_steps_.fetch_add(1ULL, std::memory_order_relaxed);
                if (zero_miss_all_layers) {
                    dec_verify_zero_miss_.fetch_add(1ULL, std::memory_order_relaxed);
                }
            }
        }
    }
    return true;
}

bool StreamingKvPool::copy_layer_step_mask(std::int32_t il,
                                           void * dst_f16,
                                           std::size_t dst_bytes,
                                           std::uint32_t tok_begin) const noexcept {
    const auto it = il_to_dense_.find(il);
    if (it == il_to_dense_.end() || !dst_f16) {
        return false;
    }
    const auto * cb = find_cb_payload(layers_[it->second], tok_begin);
    if (!cb) {
        return false;
    }
    const auto t0 = profile_enabled_ ? SteadyClock::now() : SteadyClock::time_point{};
    const auto & mask = cb->mask_f16;
    const std::size_t src_bytes = mask.size() * sizeof(std::uint16_t);
    if (src_bytes == 0) {
        auto * out_f16 = static_cast<std::uint16_t *>(dst_f16);
        std::fill_n(out_f16, dst_bytes / sizeof(std::uint16_t), kF16NegInf);
        if (profile_enabled_) {
            prof_cb_mask_copy_ns_.fetch_add(
                static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - t0).count()),
                std::memory_order_relaxed);
        }
        return true;
    }
    const std::size_t n = std::min(src_bytes, dst_bytes);
    std::memcpy(dst_f16, mask.data(), n);
    if (dst_bytes > n) {
        auto * out_f16 = static_cast<std::uint16_t *>(dst_f16);
        std::fill(out_f16 + n / sizeof(std::uint16_t),
                  out_f16 + dst_bytes / sizeof(std::uint16_t),
                  kF16NegInf);
    }
    if (profile_enabled_) {
        prof_cb_mask_copy_ns_.fetch_add(
            static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - t0).count()),
            std::memory_order_relaxed);
    }
    return true;
}

bool StreamingKvPool::copy_layer_scatter_rows(std::int32_t il,
                                              void * dst_i64,
                                              std::size_t dst_bytes,
                                              std::uint32_t tok_begin) const noexcept {
    const auto it = il_to_dense_.find(il);
    if (it == il_to_dense_.end() || !dst_i64) {
        return false;
    }
    const auto * cb = find_cb_payload(layers_[it->second], tok_begin);
    if (!cb) {
        return false;
    }
    const auto t0 = profile_enabled_ ? SteadyClock::now() : SteadyClock::time_point{};
    const auto & rows = cb->scatter_rows;
    const std::size_t n_dst = dst_bytes / sizeof(std::int64_t);
    auto * out = static_cast<std::int64_t *>(dst_i64);
    const std::size_t n_cpy = std::min(n_dst, rows.size());
    if (n_cpy > 0u) {
        std::memcpy(out, rows.data(), n_cpy * sizeof(std::int64_t));
    }
    if (n_dst > n_cpy) {
        std::fill(out + n_cpy, out + n_dst, static_cast<std::int64_t>(cfg_.cs_size));
    }
    if (profile_enabled_) {
        prof_cb_scatter_copy_ns_.fetch_add(
            static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - t0).count()),
            std::memory_order_relaxed);
    }
    return true;
}

bool StreamingKvPool::copy_layer_inplace_wr_row(std::int32_t il,
                                                void * dst_i64,
                                                std::size_t dst_bytes,
                                                std::uint32_t tok_begin) const noexcept {
    const auto it = il_to_dense_.find(il);
    if (it == il_to_dense_.end() || !dst_i64 || dst_bytes < sizeof(std::int64_t)) {
        return false;
    }
    const auto * cb = find_cb_payload(layers_[it->second], tok_begin);
    if (!cb) {
        return false;
    }
    const auto & rows = cb->inplace_wr_rows;
    const std::size_t n_dst = dst_bytes / sizeof(std::int64_t);
    auto * out = static_cast<std::int64_t *>(dst_i64);
    const std::size_t n_cpy = std::min(n_dst, rows.size());
    if (n_cpy > 0u) {
        std::memcpy(out, rows.data(), n_cpy * sizeof(std::int64_t));
    }
    if (n_dst > n_cpy) {
        std::fill(out + n_cpy, out + n_dst, static_cast<std::int64_t>(cfg_.cs_size));
    }
    return true;
}

const std::uint8_t * StreamingKvPool::host_k_row_ptr(std::int32_t il, std::uint32_t cell) const noexcept {
    const auto it = il_to_dense_.find(il);
    if (it == il_to_dense_.end() || cell >= cfg_.kv_size) {
        return nullptr;
    }
    const auto & ls = layers_[it->second];
    return ls.host_k.data() + static_cast<std::size_t>(cell) * ls.k_row_bytes;
}

const std::uint8_t * StreamingKvPool::host_v_row_ptr(std::int32_t il, std::uint32_t cell) const noexcept {
    const auto it = il_to_dense_.find(il);
    if (it == il_to_dense_.end() || cell >= cfg_.kv_size) {
        return nullptr;
    }
    const auto & ls = layers_[it->second];
    return ls.host_v.data() + static_cast<std::size_t>(cell) * ls.v_row_bytes;
}

std::int32_t StreamingKvPool::lookup_cs_row(std::int32_t il, std::uint32_t logical_cell) const noexcept {
    const auto it = il_to_dense_.find(il);
    if (it == il_to_dense_.end() || logical_cell >= cfg_.kv_size) {
        return -1;
    }
    const auto & ls = layers_[it->second];
    const std::uint32_t p = logical_cell / cfg_.page_tokens;
    const std::uint32_t off = logical_cell % cfg_.page_tokens;
    const std::int32_t s = ls.page_to_slot[p];
    if (s < 0 || (ls.slot_row_valid_mask[s] & (1u << off)) == 0u) {
        return -1;
    }
    return static_cast<std::int32_t>(static_cast<std::uint32_t>(s) * cfg_.page_tokens + off);
}

KvStreamingStats StreamingKvPool::stats() const noexcept {
    KvStreamingStats s{};
    s.sync_steps = sync_steps_.load(std::memory_order_relaxed);
    s.write_tokens = write_tokens_.load(std::memory_order_relaxed);
    s.rows_needed = rows_needed_.load(std::memory_order_relaxed);
    s.cs_row_hits = cs_row_hits_.load(std::memory_order_relaxed);
    s.cs_row_misses = cs_row_misses_.load(std::memory_order_relaxed);
    s.page_evictions = page_evictions_.load(std::memory_order_relaxed);
    s.h2d_calls = h2d_calls_.load(std::memory_order_relaxed);
    s.h2d_api_calls = h2d_api_calls_.load(std::memory_order_relaxed);
    s.h2d_rows_uploaded = h2d_rows_uploaded_.load(std::memory_order_relaxed);
    s.h2d_bytes_uploaded = h2d_bytes_uploaded_.load(std::memory_order_relaxed);
    s.min_required_miss_bytes = min_required_miss_bytes_.load(std::memory_order_relaxed);
    s.d2h_write_bytes = d2h_write_bytes_.load(std::memory_order_relaxed);
    s.sync_cpu_ns = sync_cpu_ns_.load(std::memory_order_relaxed);
    s.h2d_upload_ns = h2d_upload_ns_.load(std::memory_order_relaxed);
    s.max_distinct_pages_in_step = max_distinct_pages_in_step_.load(std::memory_order_relaxed);
    s.overflow_errors = overflow_errors_.load(std::memory_order_relaxed);
    s.host_hs_reserved_bytes = host_hs_reserved_bytes_;
    s.packed_scatter_batches = packed_scatter_batches_.load(std::memory_order_relaxed);
    s.inplace_decode_writes = inplace_decode_writes_.load(std::memory_order_relaxed);
    s.s3_promotions = s3_promotions_.load(std::memory_order_relaxed);
    s.lookahead_avoids = lookahead_avoids_.load(std::memory_order_relaxed);
    s.ahead_pack_hits = ahead_pack_hits_.load(std::memory_order_relaxed);
    s.ahead_pack_fallbacks = ahead_pack_fallbacks_.load(std::memory_order_relaxed);
    s.ahead_overpacked_blocks = ahead_overpacked_blocks_.load(std::memory_order_relaxed);
    s.ahead_underpacked_blocks = ahead_underpacked_blocks_.load(std::memory_order_relaxed);
    s.dec_layer_steps = dec_layer_steps_.load(std::memory_order_relaxed);
    s.dec_layer_zero_miss = dec_layer_zero_miss_.load(std::memory_order_relaxed);
    s.dec_layer_low_miss = dec_layer_low_miss_.load(std::memory_order_relaxed);
    s.dec_layer_high_miss = dec_layer_high_miss_.load(std::memory_order_relaxed);
    s.dec_full_steps = dec_full_steps_.load(std::memory_order_relaxed);
    s.dec_full_zero_miss = dec_full_zero_miss_.load(std::memory_order_relaxed);
    s.dec_single_steps = dec_single_steps_.load(std::memory_order_relaxed);
    s.dec_single_zero_miss = dec_single_zero_miss_.load(std::memory_order_relaxed);
    s.dec_verify_steps = dec_verify_steps_.load(std::memory_order_relaxed);
    s.dec_verify_zero_miss = dec_verify_zero_miss_.load(std::memory_order_relaxed);
    s.dec_sync_cpu_ns = dec_sync_cpu_ns_.load(std::memory_order_relaxed);
    s.dec_h2d_upload_ns = dec_h2d_upload_ns_.load(std::memory_order_relaxed);
    s.dec_h2d_bytes = dec_h2d_bytes_.load(std::memory_order_relaxed);
    s.seq_rm_invalidated_cells = seq_rm_invalidated_cells_.load(std::memory_order_relaxed);
    return s;
}

void StreamingKvPool::log_summary() const noexcept {
    const auto st = stats();
    const double hit_pct = (st.rows_needed > 0ULL)
        ? (100.0 * static_cast<double>(st.cs_row_hits) / static_cast<double>(st.rows_needed))
        : 0.0;
    const double xfer_amp = (st.min_required_miss_bytes > 0ULL)
        ? (static_cast<double>(st.h2d_bytes_uploaded) / static_cast<double>(st.min_required_miss_bytes))
        : 1.0;
    std::fprintf(stderr,
                 "[ppr-stream-kv] summary layers=%zu kv_size=%u cs_size=%u gran=%s(G=%u, slots=%u) "
                 "hs_backing=%.1f MiB steps=%llu rows_needed=%llu hit=%.2f%% evictions=%llu "
                 "h2d_batches=%llu (packed=%llu, api_calls=%llu) h2d_mib=%.2f (amp=%.2fx) d2h_wr_mib=%.2f "
                 "inplace_dec=%llu s3_prom=%llu la_avoid=%llu "
                 "sync_ms=%.2f (h2d_ms=%.2f) maxL=%llu overflow=%llu\n",
                 layers_.size(),
                 cfg_.kv_size, cfg_.cs_size,
                 kv_streaming_granularity_name(cfg_.granularity), cfg_.page_tokens, cs_slots_,
                 static_cast<double>(st.host_hs_reserved_bytes) / (1024.0 * 1024.0),
                 static_cast<unsigned long long>(st.sync_steps),
                 static_cast<unsigned long long>(st.rows_needed),
                 hit_pct,
                 static_cast<unsigned long long>(st.page_evictions),
                 static_cast<unsigned long long>(st.h2d_calls),
                 static_cast<unsigned long long>(st.packed_scatter_batches),
                 static_cast<unsigned long long>(st.h2d_api_calls),
                 static_cast<double>(st.h2d_bytes_uploaded) / (1024.0 * 1024.0),
                 xfer_amp,
                 static_cast<double>(st.d2h_write_bytes) / (1024.0 * 1024.0),
                 static_cast<unsigned long long>(st.inplace_decode_writes),
                 static_cast<unsigned long long>(st.s3_promotions),
                 static_cast<unsigned long long>(st.lookahead_avoids),
                 static_cast<double>(st.sync_cpu_ns) / 1e6,
                 static_cast<double>(st.h2d_upload_ns) / 1e6,
                 static_cast<unsigned long long>(st.max_distinct_pages_in_step),
                 static_cast<unsigned long long>(st.overflow_errors));
    if (st.ahead_pack_hits > 0ULL || st.ahead_pack_fallbacks > 0ULL) {
        std::fprintf(stderr,
                     "[ppr-stream-kv] ahead-pack hits=%llu fallbacks=%llu overpacked=%llu underpacked=%llu\n",
                     static_cast<unsigned long long>(st.ahead_pack_hits),
                     static_cast<unsigned long long>(st.ahead_pack_fallbacks),
                     static_cast<unsigned long long>(st.ahead_overpacked_blocks),
                     static_cast<unsigned long long>(st.ahead_underpacked_blocks));
    }
    if (st.dec_layer_steps > 0ULL) {
        const double l_pct = 100.0 * static_cast<double>(st.dec_layer_zero_miss) /
                             static_cast<double>(st.dec_layer_steps);
        const double f_pct = (st.dec_full_steps > 0ULL)
            ? (100.0 * static_cast<double>(st.dec_full_zero_miss) / static_cast<double>(st.dec_full_steps))
            : 0.0;
        const double s_pct = (st.dec_single_steps > 0ULL)
            ? (100.0 * static_cast<double>(st.dec_single_zero_miss) / static_cast<double>(st.dec_single_steps))
            : 0.0;
        const double v_pct = (st.dec_verify_steps > 0ULL)
            ? (100.0 * static_cast<double>(st.dec_verify_zero_miss) / static_cast<double>(st.dec_verify_steps))
            : 0.0;
        const double dec_ms_per_step = (st.dec_full_steps > 0ULL)
            ? (static_cast<double>(st.dec_sync_cpu_ns) / 1e6 / static_cast<double>(st.dec_full_steps))
            : 0.0;
        std::fprintf(stderr,
                     "[ppr-stream-kv] decode-gate full_steps=%llu full_0miss=%llu(%.2f%%) "
                     "single=%llu/%llu(%.2f%%) verify=%llu/%llu(%.2f%%) "
                     "layer_steps=%llu layer_0miss=%llu(%.2f%%) low_miss=%llu high_miss=%llu "
                     "dec_sync_ms=%.2f (%.3f ms/step) dec_h2d_ms=%.2f dec_h2d_mib=%.2f seq_rm_cells=%llu\n",
                     static_cast<unsigned long long>(st.dec_full_steps),
                     static_cast<unsigned long long>(st.dec_full_zero_miss), f_pct,
                     static_cast<unsigned long long>(st.dec_single_zero_miss),
                     static_cast<unsigned long long>(st.dec_single_steps), s_pct,
                     static_cast<unsigned long long>(st.dec_verify_zero_miss),
                     static_cast<unsigned long long>(st.dec_verify_steps), v_pct,
                     static_cast<unsigned long long>(st.dec_layer_steps),
                     static_cast<unsigned long long>(st.dec_layer_zero_miss), l_pct,
                     static_cast<unsigned long long>(st.dec_layer_low_miss),
                     static_cast<unsigned long long>(st.dec_layer_high_miss),
                     static_cast<double>(st.dec_sync_cpu_ns) / 1e6, dec_ms_per_step,
                     static_cast<double>(st.dec_h2d_upload_ns) / 1e6,
                     static_cast<double>(st.dec_h2d_bytes) / (1024.0 * 1024.0),
                     static_cast<unsigned long long>(st.seq_rm_invalidated_cells));
    }
    if (profile_enabled_) {
        auto print_prof = [](const char * tag, const ProfileBucket & pb) {
            const std::uint64_t n = pb.calls.load(std::memory_order_relaxed);
            if (n == 0ULL) {
                return;
            }
            const auto ms = [](const std::atomic<std::uint64_t> & a) {
                return static_cast<double>(a.load(std::memory_order_relaxed)) / 1e6;
            };
            const std::uint64_t gaps = pb.inter_subchunk_gaps.load(std::memory_order_relaxed);
            const double gap_ms = ms(pb.inter_subchunk_gap_ns);
            std::fprintf(stderr,
                         "[ppr-stream-kv] profile-%s calls=%llu s1_mirror_ms=%.2f s2_collect_ms=%.2f "
                         "lookahead_ms=%.2f p12_s3fifo_ms=%.2f inplace_ms=%.2f p3_dedup_ms=%.2f "
                         "pack_memcpy_ms=%.2f h2d_submit_ms=%.2f h2d_wait_ms=%.2f "
                         "fb_ms=%.2f fb_mib=%.2f s3_tables_ms=%.2f "
                         "inter_gap_ms=%.2f (gaps=%llu, avg_us=%.1f)\n",
                         tag,
                         static_cast<unsigned long long>(n),
                         ms(pb.step1_mirror_ns),
                         ms(pb.step2_collect_ns),
                         ms(pb.lookahead_ns),
                         ms(pb.pass12_s3fifo_ns),
                         ms(pb.inplace_ns),
                         ms(pb.pass3_miss_dedup_ns),
                         ms(pb.pack_memcpy_ns),
                         ms(pb.h2d_submit_ns),
                         ms(pb.h2d_wait_ns),
                         ms(pb.h2d_direct_fallback_ns),
                         static_cast<double>(pb.h2d_direct_fallback_bytes.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
                         ms(pb.step3_build_tables_ns),
                         gap_ms,
                         static_cast<unsigned long long>(gaps),
                         gaps > 0ULL ? (gap_ms * 1000.0 / static_cast<double>(gaps)) : 0.0);
        };
        print_prof("prefill", prof_prefill_);
        print_prof("decode", prof_decode_);
        std::fprintf(stderr,
                     "[ppr-stream-kv] profile-cb mask_copy_ms=%.2f scatter_copy_ms=%.2f\n",
                     static_cast<double>(prof_cb_mask_copy_ns_.load(std::memory_order_relaxed)) / 1e6,
                     static_cast<double>(prof_cb_scatter_copy_ns_.load(std::memory_order_relaxed)) / 1e6);
    }
}

} // namespace ppr
