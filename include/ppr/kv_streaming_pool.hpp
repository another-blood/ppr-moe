#pragma once

#include "ggml-backend.h"
#include "ggml.h"
#include "ppr/kv_budget_broker.hpp"
#include "ppr/instance_dispatch.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ppr {

// KvStreamingGranularity and its name/tokens/parse helpers live in runtime_config.hpp.

// Worst-case distinct management pages required by a single query (top_k native blocks + 1 tail page).
std::uint32_t min_streaming_single_query_slots(
    std::uint32_t native_block_tokens,
    std::uint32_t indexer_top_k) noexcept;

// Resolves feasible management page granularity for the given CS size and per-step top-k budget,
// automatically clamping high (G=32) -> medium (G=16) -> low (G=4) when cs_slots would fall below
// the minimum distinct-page bound L_min for single-token decode + tail + headroom.
// Sets *feasible_out = false if no supported granularity satisfies both (G % kpool == 0) and L_min.
KvStreamingGranularity resolve_feasible_streaming_granularity(
    KvStreamingGranularity requested,
    std::uint32_t cs_size,
    std::uint32_t native_block_tokens,
    std::uint32_t indexer_top_k,
    bool * clamped_out = nullptr,
    bool * feasible_out = nullptr) noexcept;

struct KvStreamingEnvConfig {
    bool enabled = false;
    KvStreamingGranularity granularity = KvStreamingGranularity::low;
    std::uint32_t cs_tokens = 32768; // 0 => use cs_ratio
    double cs_ratio = 0.0;           // (0, 1] when set explicitly
    bool cs_ratio_explicit = false;
    bool cs_tokens_explicit = false;
    bool granularity_valid = true;
};

// Parses opt-in Streaming KV env vars (default OFF; never changes default CLI/preset behavior):
//   PPR_KV_STREAMING=1|on|true
//   PPR_KV_STREAMING_GRANULARITY=low|medium|high|4|16|32 (default: low = 4)
//   PPR_KV_STREAMING_CS_TOKENS=<N> (default: 32768)
//   PPR_KV_STREAMING_CS_RATIO=<0..1>
KvStreamingEnvConfig parse_kv_streaming_env() noexcept;

// Builds KvStreamingEnvConfig directly from a resolved 6-layer RuntimeConfig.
KvStreamingEnvConfig streaming_env_from_runtime_config(const ResolvedRuntimeConfig & rt) noexcept;

// Computes aligned CS cell capacity given full logical kv_size, granularity, and top-k budget.
// Returns >= kv_size when Streaming KV should bypass (full CS resident, no redundant HS copy).
std::uint32_t compute_streaming_cs_size(
    std::uint32_t kv_size,
    const KvStreamingEnvConfig & env,
    std::uint32_t native_block_tokens,
    std::uint32_t indexer_top_k,
    KvStreamingGranularity * resolved_gran_out = nullptr,
    bool * gran_clamped_out = nullptr) noexcept;

struct KvStreamingLayerDesc {
    std::int32_t  il = -1;
    std::uint64_t k_row_bytes = 0;
    std::uint64_t v_row_bytes = 0;
    ggml_tensor * cs_k = nullptr; // GPU CS K tensor [n_embd_k, cs_size (+1 dump row)] in exact raw type_k
    ggml_tensor * cs_v = nullptr; // GPU CS V tensor [n_embd_v, cs_size (+1 dump row)] in exact raw type_v
};

struct KvStreamingConfig {
    std::uint32_t kv_size = 0;
    std::uint32_t cs_size = 0;
    std::uint32_t page_tokens = 4;          // G in {4, 16, 32} (default: 4)
    std::uint32_t native_block_tokens = 4;  // QSA kpool (4)
    std::uint32_t indexer_top_k = 2048;     // QSA top_k budget
    KvStreamingGranularity granularity = KvStreamingGranularity::low;
    bool profile_enabled = false;
    bool profile_explicit = false; // true when wired from resolved 6-layer RuntimeConfig (do not re-read env)
    bool multi_seq = false;        // true when enabled for -np > 1 --kv-unified (enables fragmentation-safe subchunking)
};

// Thread-local constructor scope (mirrors active_b2_paged_config()) so llama_context can configure
// Streaming KV on llama_kv_cache without altering upstream llama_memory constructors.
class StreamingKvCtorScope {
public:
    explicit StreamingKvCtorScope(const KvStreamingConfig * cfg) noexcept;
    ~StreamingKvCtorScope() noexcept;

    StreamingKvCtorScope(const StreamingKvCtorScope &) = delete;
    StreamingKvCtorScope & operator=(const StreamingKvCtorScope &) = delete;

private:
    const KvStreamingConfig * prev_ = nullptr;
};

const KvStreamingConfig * active_streaming_kv_config() noexcept;

struct KvStreamingStats {
    std::uint64_t sync_steps = 0;
    std::uint64_t write_tokens = 0;
    std::uint64_t rows_needed = 0;
    std::uint64_t cs_row_hits = 0;
    std::uint64_t cs_row_misses = 0;
    std::uint64_t page_evictions = 0;
    std::uint64_t h2d_calls = 0;         // K+V paired upload batches (packed scatter or coalesced ranges)
    std::uint64_t h2d_api_calls = 0;     // Individual backend tensor_set submissions (K and V counted separately)
    std::uint64_t h2d_rows_uploaded = 0;
    std::uint64_t h2d_bytes_uploaded = 0;
    std::uint64_t min_required_miss_bytes = 0;
    std::uint64_t d2h_write_bytes = 0;
    std::uint64_t sync_cpu_ns = 0;
    std::uint64_t h2d_upload_ns = 0;
    std::uint64_t max_distinct_pages_in_step = 0;
    std::uint64_t overflow_errors = 0;
    std::uint64_t host_hs_reserved_bytes = 0;
    // Step A optimization counters:
    std::uint64_t packed_scatter_batches = 0;
    std::uint64_t inplace_decode_writes = 0;
    std::uint64_t s3_promotions = 0;
    std::uint64_t lookahead_avoids = 0;
    // Phase 3A AHEAD candidate packing telemetry (kept distinct from overflow_errors):
    std::uint64_t ahead_pack_hits = 0;
    std::uint64_t ahead_pack_fallbacks = 0;
    std::uint64_t ahead_overpacked_blocks = 0;
    std::uint64_t ahead_underpacked_blocks = 0;
    // Stage 1 (2-2 / Item 4) decode 0-miss data-gate & speculative rollback counters:
    std::uint64_t dec_layer_steps = 0;
    std::uint64_t dec_layer_zero_miss = 0;
    std::uint64_t dec_layer_low_miss = 0;   // 1..16 missing rows (1..4 blocks)
    std::uint64_t dec_layer_high_miss = 0;  // >16 missing rows
    std::uint64_t dec_full_steps = 0;       // all-QSA-layer decode/verify passes (n_tok <= 16)
    std::uint64_t dec_full_zero_miss = 0;   // full decode/verify passes with 0 misses across ALL QSA layers
    std::uint64_t dec_single_steps = 0;     // n_tok == 1 passes
    std::uint64_t dec_single_zero_miss = 0;
    std::uint64_t dec_verify_steps = 0;     // 2 <= n_tok <= 16 (MTP / ngram-mod verify) passes
    std::uint64_t dec_verify_zero_miss = 0;
    std::uint64_t dec_sync_cpu_ns = 0;
    std::uint64_t dec_h2d_upload_ns = 0;
    std::uint64_t dec_h2d_bytes = 0;
    std::uint64_t seq_rm_invalidated_cells = 0;
};

// Type C Single-GPU, Single-Seq, Raw-Representation Native Sparse Streaming KV Manager (B-P2-1 + Step A).
// Preserves exact raw type_k/type_v bytes (F16/BF16/Q8_0/Q4_0) in full Host HS backing while
// maintaining a bounded GPU CS page pool managed at 3-tier granularity G in {4, 16, 32} with:
//   - per-row/4-token-subblock validity bitmaps
//   - S3-FIFO/2Q scan-resistant replacement with Attention Sink & ubatch lookahead protection
//   - Pinned Host Staging -> single bulk H2D -> native ggml_set_rows GPU Scatter (0 ggml/ diff)
//   - Decode in-place GPU direct write (eliminates GPU->CPU->GPU 4-row roundtrip for new tokens)
class StreamingKvPool {
public:
    StreamingKvPool(const KvStreamingConfig & cfg, const std::vector<KvStreamingLayerDesc> & layers);
    ~StreamingKvPool();

    StreamingKvPool(const StreamingKvPool &) = delete;
    StreamingKvPool & operator=(const StreamingKvPool &) = delete;

    bool is_valid() const noexcept { return valid_; }
    const std::string & init_error() const noexcept { return init_error_; }
    const KvStreamingConfig & config() const noexcept { return cfg_; }
    std::uint64_t host_backing_bytes() const noexcept { return host_hs_reserved_bytes_; }
    std::uint32_t cs_slots() const noexcept { return cs_slots_; }
    std::uint32_t total_logical_pages() const noexcept { return total_pages_; }
    // Phase 2: Hardware-adaptive Prefill ubatch limit computed from CS sub-chunk geometry,
    // indexer/compute workspace scaling (kv_size / kpool), and bound device VRAM headroom.
    std::uint32_t safe_prefill_ubatch_limit(std::uint64_t device_free_vram_bytes = 0ULL,
                                            std::uint64_t device_total_vram_bytes = 0ULL,
                                            bool fused_kv_rows = true,
                                            std::uint32_t sel_group = 8u) const noexcept;
    std::uint32_t safe_attn_q_subchunk(std::uint32_t sel_group = 0u) const noexcept;
    bool has_layer(std::int32_t il) const noexcept;

    // Bind/update GPU CS tensor pointers after llama_kv_cache finishes buffer allocation.
    void bind_layer_tensors(std::int32_t il, ggml_tensor * cs_k, ggml_tensor * cs_v);

    // Bind GPU backend handle to allocate Pinned Staging + GPU Scatter + fused write scratch tensors (0 ggml/ diff).
    void bind_upload_backend(ggml_backend_t backend, std::uint32_t max_wr_rows = 512u);

    bool has_gpu_scatter() const noexcept { return gpu_scatter_ready_; }
    const KvStreamMoveOps & stream_move_ops() const noexcept { return stream_move_ops_; }
    bool stream_move_ops_frozen() const noexcept { return stream_move_ops_frozen_; }
    void freeze_stream_move_ops() noexcept { stream_move_ops_frozen_ = true; }
    const char * bound_stream_move_mode() const noexcept {
        return stream_move_ops_.strategy_id ? stream_move_ops_.strategy_id : "disabled";
    }
    bool bind_test_stream_move_ops(const KvStreamMoveOps & ops, bool freeze = true) noexcept {
        if (stream_move_ops_frozen_) {
            return false;
        }
        stream_move_ops_ = ops;
        if (freeze) {
            stream_move_ops_frozen_ = true;
        }
        return true;
    }
    bool has_gpu_wr_scratch() const noexcept { return gpu_wr_k_ != nullptr && gpu_wr_v_ != nullptr && gpu_wr_seq_idxs_ != nullptr; }
    std::uint32_t gpu_stage_cap_rows() const noexcept { return stage_cap_rows_; }
    std::uint32_t gpu_wr_cap_rows() const noexcept { return wr_cap_rows_; }
    std::uint32_t scatter_rows_for_subchunk(std::uint32_t cnt, std::uint32_t n_sel) const noexcept;
    ggml_tensor * gpu_stage_k() const noexcept { return gpu_stage_k_; }
    ggml_tensor * gpu_stage_v() const noexcept { return gpu_stage_v_; }
    ggml_tensor * gpu_wr_k() const noexcept { return gpu_wr_k_; }
    ggml_tensor * gpu_wr_v() const noexcept { return gpu_wr_v_; }
    ggml_tensor * gpu_wr_seq_idxs() const noexcept { return gpu_wr_seq_idxs_; }
    ggml_tensor * gpu_wr_k_f16_alias() const noexcept { return gpu_wr_k_f16_alias_; }
    ggml_tensor * gpu_wr_v_f16_alias() const noexcept { return gpu_wr_v_f16_alias_; }
    ggml_tensor * layer_cs_k_f16_alias(std::int32_t il) const noexcept;
    ggml_tensor * layer_cs_v_f16_alias(std::int32_t il) const noexcept;
    std::uint64_t layer_k_row_bytes(std::int32_t il) const noexcept;
    std::uint64_t layer_v_row_bytes(std::int32_t il) const noexcept;

    // Clear / invalidate logical cells on kv_cache clear() / seq_rm() / state restore.
    // When zero_host_data=true, also zeros Host HS backing (matches llama_kv_cache::clear(true)).
    void clear_all(bool zero_host_data = false) noexcept;
    void invalidate_cell_range(std::uint32_t c_begin, std::uint32_t c_end) noexcept;
    void invalidate_cells(const std::uint32_t * cells, std::size_t n_cells) noexcept;
    void zero_host_cell_range(std::int32_t il, std::uint32_t c_begin, std::uint32_t c_end) noexcept;
    void zero_host_cells(std::int32_t il, const std::uint32_t * cells, std::size_t n_cells) noexcept;

    // Linear Host HS range accessors for native llama.cpp snapshot save/restore (0-copy pointers).
    bool read_host_k_range(std::int32_t il, std::uint32_t cell_begin, std::uint32_t n_cells,
                           const std::uint8_t *& ptr_out, std::size_t & bytes_out) const noexcept;
    bool read_host_v_range(std::int32_t il, std::uint32_t cell_begin, std::uint32_t n_cells,
                           const std::uint8_t *& ptr_out, std::size_t & bytes_out) const noexcept;
    bool write_host_k_range(std::int32_t il, std::uint32_t cell_begin, std::uint32_t n_cells,
                            std::uint8_t *& ptr_out, std::size_t & bytes_out) noexcept;
    bool write_host_v_range(std::int32_t il, std::uint32_t cell_begin, std::uint32_t n_cells,
                            std::uint8_t *& ptr_out, std::size_t & bytes_out) noexcept;

    // Synchronously drain all background workers (AHEAD pack + Predecode) before reading/mutating Host HS
    // or discarding a partially executed graph.
    void drain_workers() noexcept;

    // Non-fatal step-level error flag (replaces GGML_ASSERT aborts on extreme CS pool overflow).
    void record_step_error() noexcept { step_error_.store(true, std::memory_order_release); }
    bool has_step_error() const noexcept { return step_error_.load(std::memory_order_acquire); }
    void clear_step_error() noexcept { step_error_.store(false, std::memory_order_release); }

    // Per-ubatch step metadata populated on CPU right before graph execution (zero extra GPU readback).
    void clear_step_data() noexcept;
    void set_step_write_cells(const std::int64_t * cells, std::uint32_t n_tokens);
    void set_step_kpool_meta(const std::int32_t * pool_idxs,
                             std::uint32_t kpool,
                             std::uint32_t n_pool,
                             const std::int32_t * tail_idxs,
                             std::uint32_t n_tail,
                             std::uint32_t n_tokens,
                             std::uint32_t n_kv);
    bool has_step_data() const noexcept { return step_has_write_ && step_has_kpool_; }

    // Execution modes for a single QSA layer sync + page-in step:
    //   - rows_and_mask_grouped : Vulkan/CUDA/HIP(+kv_rows) fused_kv_rows ([n_res, n_groups] I32 CS rows + [n_res, n_groups*n_group] F16 mask)
    //   - rows_and_mask_compact : HIP F16 decode n_tokens==1 ([n_res] I32 CS rows in ascending logical order + [n_res, 1] F16 mask)
    //   - cs_mask_direct        : HIP core-0diff prefill or Q8_0/Q4_0 ([cs_size, n_tokens] F16 mask over cs_k/cs_v directly)
    enum class ExecMode : std::uint8_t {
        rows_and_mask_grouped = 0,
        rows_and_mask_compact = 1,
        cs_mask_direct        = 2,
    };

    struct LayerOpContext {
        StreamingKvPool * pool = nullptr;
        std::int32_t      il = -1;
        ExecMode          mode = ExecMode::cs_mask_direct;
        std::uint32_t     n_group = 1;
        std::uint32_t     n_res = 0;
        std::uint32_t     tok_begin = 0;
        std::uint32_t     tok_count = 0; // 0 = all n_tokens
        bool              commit_writes = true;
        std::uint32_t     scatter_n = 0;
        bool              inplace_decode_wr = false;
    };

    // Returns a stable pointer for ggml_custom_4d userdata (owned by StreamingKvPool).
    LayerOpContext * layer_op_ctx(std::int32_t il,
                                  ExecMode mode,
                                  std::uint32_t n_group,
                                  std::uint32_t n_res,
                                  std::uint32_t tok_begin = 0,
                                  std::uint32_t tok_count = 0,
                                  bool commit_writes = true,
                                  std::uint32_t scatter_n = 0,
                                  bool inplace_decode_wr = false);

    // Core per-layer sync:
    //   1. When commit_writes=true, commits k_written/v_written (raw type_k/type_v bytes) into Host HS.
    //   2. Resolves exact live QSA selected logical cells for tokens [tok_begin, tok_begin + tok_count).
    //   3. Marks ubatch lookahead pages, pins current-step hit pages, evicts via S3-FIFO/2Q.
    //   4. When inplace_decode_wr=true, emits cs_row for direct GPU ggml_set_rows (0 H2D for new token).
    //   5. Packs remaining missing sub-blocks into Pinned Staging -> single bulk H2D -> emits scatter_rows
    //      (or falls back to direct coalesced upload when GPU scatter is unavailable).
    //   6. Writes either sel_cs_rows (+ cached step_mask_f16) or direct cs_mask_f16 into dst.
    bool execute_layer_sync(std::int32_t il,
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
                            std::uint32_t tok_begin = 0,
                            std::uint32_t tok_count = 0,
                            bool commit_writes = true,
                            std::uint32_t scatter_n = 0,
                            bool inplace_decode_wr = false);

    // Copies the companion F16 mask generated by execute_layer_sync() into dst (used for rows_and_mask_* modes).
    // When tok_begin != UINT32_MAX, looks up the exact generation-isolated (il, ubatch_gen, tok_begin) payload.
    bool copy_layer_step_mask(std::int32_t il, void * dst_f16, std::size_t dst_bytes,
                              std::uint32_t tok_begin = UINT32_MAX) const noexcept;
    // Copies the I64 scatter destination row indices (length scatter_n) into dst for GPU ggml_set_rows.
    bool copy_layer_scatter_rows(std::int32_t il, void * dst_i64, std::size_t dst_bytes,
                                 std::uint32_t tok_begin = UINT32_MAX) const noexcept;
    // Copies the single I64 decode in-place destination row index into dst for GPU ggml_set_rows.
    bool copy_layer_inplace_wr_row(std::int32_t il, void * dst_i64, std::size_t dst_bytes,
                                   std::uint32_t tok_begin = UINT32_MAX) const noexcept;

    // Direct unit-test helper: inspect raw HS bytes for a given layer & logical cell.
    const std::uint8_t * host_k_row_ptr(std::int32_t il, std::uint32_t cell) const noexcept;
    const std::uint8_t * host_v_row_ptr(std::int32_t il, std::uint32_t cell) const noexcept;
    std::int32_t lookup_cs_row(std::int32_t il, std::uint32_t logical_cell) const noexcept;

    KvStreamingStats stats() const noexcept;
    void log_summary() const noexcept;

private:
    enum class QueueId : std::uint8_t {
        none        = 0,
        probation   = 1,
        protected_q = 2,
    };

    struct LayerState {
        std::int32_t  il = -1;
        std::uint64_t k_row_bytes = 0;
        std::uint64_t v_row_bytes = 0;
        ggml_tensor * cs_k = nullptr;
        ggml_tensor * cs_v = nullptr;
        ggml_tensor * cs_k_f16_alias = nullptr;
        ggml_tensor * cs_v_f16_alias = nullptr;

        // Full logical Host HS backing in exact raw type_k/type_v bytes.
        std::vector<std::uint8_t> host_k;
        std::vector<std::uint8_t> host_v;

        // Per-layer GPU CS Page Table (G <= 32 => uint32_t tracks every individual row & 4-tok sub-block!).
        std::vector<std::int32_t>  page_to_slot;         // [total_pages], -1 if not in CS
        std::vector<std::int32_t>  slot_to_page;         // [cs_slots], -1 if free
        std::vector<std::uint32_t> slot_row_valid_mask;  // [cs_slots], bit (off) set iff valid on GPU CS
        std::vector<std::uint64_t> slot_pin_gen;         // [cs_slots], == step_gen => cannot evict
        std::vector<std::uint64_t> slot_lookahead_gen;   // [cs_slots], == step_gen => avoid evicting (ubatch lookahead)
        std::vector<std::uint64_t> slot_epoch;           // [cs_slots], monotonic generation

        // O(1) S3-FIFO / 2Q doubly-linked lists (Probation 25% + Protected 75%) + 2-bit freq + free stack.
        std::vector<std::int32_t> free_slots;
        std::vector<std::int32_t> q_prev;
        std::vector<std::int32_t> q_next;
        std::vector<QueueId>      slot_queue;
        std::vector<std::uint8_t> slot_freq; // 0..3 saturating hit counter
        std::int32_t  prob_head = -1;
        std::int32_t  prob_tail = -1;
        std::uint32_t prob_size = 0;
        std::int32_t  prot_head = -1;
        std::int32_t  prot_tail = -1;
        std::uint32_t prot_size = 0;

        std::uint64_t step_gen = 0;
        std::uint64_t host_ver = 0; // incremented on any Host HS mutation (Step 1 / write_host / zero_host / clear_all)
        std::uint64_t slot_gen = 0; // incremented on any CS page-table/valid-mask commit or invalidation

        // Reusable per-step scratch buffers (zero hot-path heap churn!).
        std::vector<std::uint32_t> scratch_pages;
        std::vector<std::uint8_t>  scratch_page_seen; // [total_pages]
        struct MissingSubblock {
            std::uint32_t cs_slot;
            std::uint32_t logical_page;
            std::uint32_t subblock;
        };
        std::vector<MissingSubblock> scratch_missing;
        std::vector<std::uint32_t>   scratch_missing_sb_mask; // [cs_slots], bit sb set iff (slot, sb) missing (supports G/kpool up to 32)
        std::vector<std::uint32_t>   scratch_missing_slots;   // touched slots in scratch_missing_sb_mask
        std::vector<std::int32_t>    scratch_cells;
        std::vector<std::int32_t>    scratch_tail_cells;
        std::vector<std::uint32_t>   scratch_tok_off;
        std::vector<std::uint32_t>   scratch_step_miss_mask;  // [cs_slots], per-step unique missing row bitmap
        std::vector<std::uint32_t>   scratch_step_miss_slots; // touched slots in scratch_step_miss_mask for O(touched) reset
        std::vector<std::uint32_t>   scratch_pool_epoch; // [step_n_pool], lazily resized for O(N) grouped logical-pid union
        std::vector<std::uint32_t>   scratch_pool_rows;  // [step_n_pool], per-group query bitmask
        std::vector<std::uint32_t>   scratch_pool_count; // [step_n_pool], exact per-group logical pick count (handles duplicate picks)
        std::vector<std::uint64_t>   scratch_pid_bits;   // [(step_n_pool + 63) / 64], 2-level bitset for ascending PID extraction
        std::vector<std::uint64_t>   scratch_pid_l1;     // [(n_words + 63) / 64], L1 summary words
        std::vector<std::uint32_t>   scratch_group_pids;   // ascending live logical pool block IDs for current sub-chunk
        std::vector<std::uint32_t>   scratch_group_rows;   // parallel query visibility bitmask per group pid
        std::vector<std::uint32_t>   scratch_group_counts; // parallel exact pick count per group pid
        std::vector<std::uint32_t>   scratch_group_pid_off;// [n_grp + 1] offsets into scratch_group_pids/rows/counts
        struct RankedPick {
            std::int32_t  pid;
            std::uint32_t orig_k;
            bool          live;
        };
        std::vector<RankedPick>      scratch_ranked;
        std::uint32_t                pool_dedup_epoch = 0;

        // Per-layer ubatch lookahead chunk cache (2-slot sliding window; eliminates 2x rescan across consecutive sub-chunks).
        struct LaChunkCache {
            std::uint64_t              meta_gen = 0;
            const std::int32_t *       top_k_ptr = nullptr;
            const float *              top_score_ptr = nullptr;
            std::uint32_t              n_top_pool = 0;
            std::uint32_t              tok_begin = 0;
            std::uint32_t              tok_end = 0;
            std::vector<std::uint32_t> pages; // deduplicated first-member resident candidate pages
        };
        LaChunkCache                 la_cache[2]{};
        std::uint32_t                la_cache_next_slot = 0;
        std::vector<std::uint32_t>   scratch_la_seen; // [total_pages] epoch stamp for lookahead chunk dedup
        std::uint32_t                la_seen_epoch = 0;

        // Phase 3A: Generation-isolated callback payload ring keyed by (ubatch_gen, tok_begin).
        // Prevents cross-generation reads if mask/scatter/inplace custom ops are delayed or reordered.
        static constexpr std::uint32_t kCallbackSlots = 4u;
        struct CallbackPayload {
            std::uint64_t              ubatch_gen = 0;
            std::uint32_t              tok_begin = 0;
            std::uint32_t              tok_count = 0;
            bool                       valid = false;
            std::vector<std::uint16_t> mask_f16;
            std::vector<std::int64_t>  scatter_rows;
            std::vector<std::int64_t>  inplace_wr_rows;
        };
        CallbackPayload              cb_ring[kCallbackSlots]{};
        std::uint32_t                cb_write_idx = 0;
        std::uint32_t                cb_last_idx = 0;

        // Stable custom-op context storage keyed by full op signature so pp/tg/sub-chunks never alias.
        std::unordered_map<std::uint64_t, std::unique_ptr<LayerOpContext>> op_ctxs;
        std::uint64_t last_chunk_end_ns = 0;
        std::uint32_t last_chunk_tok_end = 0;
    };

    struct EvictCursors {
        std::int32_t  prob_no_la = -1;
        std::int32_t  prot_no_la = -1;
        std::int32_t  prob_revive_no_la = -1;
        std::int32_t  prot_revive_no_la = -1;
        std::int32_t  prob_la = -1;
        std::int32_t  prot_la = -1;
        bool          la_inited = false;
        std::uint64_t local_promotions = 0;
        std::uint64_t local_la_avoids = 0;
    };

    void queue_reset(LayerState & ls) noexcept;
    void queue_detach(LayerState & ls, std::int32_t slot) noexcept;
    void queue_push_front(LayerState & ls, std::int32_t slot, QueueId q) noexcept;
    void queue_touch_hit(LayerState & ls, std::int32_t slot, std::uint32_t logical_page, std::uint64_t & local_promotions) noexcept;
    std::int32_t pick_victim_from_queue(LayerState & ls, QueueId q, bool allow_lookahead, std::uint32_t max_rotations, EvictCursors & ec) noexcept;
    std::int32_t alloc_or_evict_slot(LayerState & ls, std::uint32_t logical_page, EvictCursors & ec, bool & evicted_out) noexcept;
    void upload_range(const LayerState & ls, std::uint32_t cs_row_begin, std::uint32_t logical_row_begin, std::uint32_t n_rows, bool use_async);
    void release_gpu_staging() noexcept;

    // Phase 2A + 2B: Persistent lightweight worker pool (lazily started on first Prefill;
    // zero threads spawned and zero wakeups on Decode-only / small-batch runs).
    struct WorkerScratch {
        std::vector<std::uint32_t> page_seen;   // [total_pages] epoch stamp
        std::vector<std::uint32_t> la_seen;     // [total_pages] epoch stamp
        std::uint32_t              page_epoch = 0;
        std::uint32_t              la_epoch = 0;
        std::vector<std::uint32_t> pool_epoch;  // [step_n_pool]
        std::vector<std::uint32_t> pool_rows;   // [step_n_pool]
        std::vector<std::uint32_t> pool_count;  // [step_n_pool]
        std::uint32_t              pool_dedup_epoch = 0;
        std::vector<std::uint64_t> pid_bits;
        std::vector<std::uint64_t> pid_l1;
    };

    struct PredecodeSlot {
        std::atomic<std::uint64_t> ready_tag{0}; // (session_id << 20) | (chunk_idx + 1) when ready, 0 when empty
        std::vector<std::uint32_t> pages;
        std::vector<std::uint32_t> la_c0_pages;
        std::vector<std::uint32_t> group_pids;
        std::vector<std::uint32_t> group_rows;
        std::vector<std::uint32_t> group_counts;
        std::vector<std::uint32_t> group_pid_off;
        std::vector<std::int32_t>  tail_cells;
    };

    struct PackJob {
        const std::uint8_t *                hk = nullptr;
        const std::uint8_t *                hv = nullptr;
        std::uint8_t *                      pk = nullptr;
        std::uint8_t *                      pv = nullptr;
        std::int64_t *                      sc = nullptr;
        const LayerState::MissingSubblock * missing = nullptr;
        const std::uint32_t *               row_offs = nullptr;
        const std::uint32_t *               row_cnts = nullptr;
        std::size_t                         n_blocks = 0;
        std::uint32_t                       G = 4;
        std::uint32_t                       B = 4;
        std::size_t                         k_rb = 0;
        std::size_t                         v_rb = 0;
    };

    void ensure_workers_started();
    void stop_workers() noexcept;
    void worker_loop(std::uint32_t tid);
    void run_pack_slice(const PackJob & job, std::uint32_t tid, std::uint32_t n_threads) const noexcept;
    void execute_parallel_pack(std::uint32_t n_threads);
    void decode_grouped_chunk(WorkerScratch & ws,
                              const std::int32_t * top_k_data,
                              const float * top_score_data,
                              std::uint32_t n_top_pool,
                              std::uint32_t n_group,
                              std::uint32_t tok_begin,
                              std::uint32_t n_tokens,
                              PredecodeSlot & out) const;
    struct AheadPackEntry {
        std::uint32_t logical_page = 0;
        std::uint32_t subblock = 0;
        std::uint32_t packed_off = 0;
        std::uint32_t n_rows = 0;
    };

    const LayerState::CallbackPayload * find_cb_payload(const LayerState & ls,
                                                        std::uint32_t tok_begin) const noexcept;
    void start_ahead_pack(std::int32_t il,
                          std::size_t dense_idx,
                          std::uint64_t session_id,
                          std::uint32_t target_chunk,
                          std::uint32_t scatter_n,
                          std::uint32_t buf_idx,
                          std::uint64_t layout_ver,
                          std::uint64_t host_ver,
                          std::uint64_t slot_gen);
    void wait_or_drain_ahead_pack(bool cancel_if_pending) noexcept;
    void drain_ahead_pack() noexcept;
    void scan_ahead_candidates();
    void copy_ahead_batch(std::size_t beg, std::size_t end) const noexcept;

    void start_predecode_session(std::int32_t il,
                                 const std::int32_t * top_k_data,
                                 const float * top_score_data,
                                 std::uint32_t n_top_pool,
                                 std::uint32_t n_group,
                                 std::uint32_t n_tokens_total,
                                 std::uint32_t chunk_size);
    void drain_predecode() noexcept;
    static std::uint64_t make_pd_tag(std::uint64_t sid, std::uint32_t chunk_idx) noexcept {
        return (sid << 20) | (static_cast<std::uint64_t>(chunk_idx) + 1ULL);
    }

    KvStreamingConfig cfg_{};
    ggml_backend_t upload_backend_ = nullptr;
    std::uint64_t bound_dev_free_vram_bytes_ = 0;
    std::uint64_t bound_dev_total_vram_bytes_ = 0;
    std::uint32_t cs_slots_ = 0;
    std::uint32_t prob_target_slots_ = 0;
    std::uint32_t total_pages_ = 0;
    std::uint32_t subblocks_per_page_ = 4;
    bool valid_ = false;
    std::string init_error_;
    std::uint64_t host_hs_reserved_bytes_ = 0;

    // Shared GPU Scatter + Pinned Host Staging + Fused Write Scratch resources (reused sequentially across QSA layers).
    bool gpu_scatter_ready_ = false;
    std::uint32_t stage_cap_rows_ = 0;
    std::uint32_t wr_cap_rows_ = 0;
    std::uint64_t max_k_row_bytes_ = 0;
    std::uint64_t max_v_row_bytes_ = 0;
    ggml_context * stage_ctx_ = nullptr;
    ggml_context * alias_ctx_ = nullptr;
    ggml_backend_buffer_t gpu_stage_buf_ = nullptr;
    ggml_backend_buffer_t pinned_stage_buf_ = nullptr;
    ggml_tensor * gpu_stage_k_ = nullptr;
    ggml_tensor * gpu_stage_v_ = nullptr;
    ggml_tensor * gpu_wr_k_ = nullptr;
    ggml_tensor * gpu_wr_v_ = nullptr;
    ggml_tensor * gpu_wr_seq_idxs_ = nullptr;
    ggml_tensor * gpu_wr_k_f16_alias_ = nullptr;
    ggml_tensor * gpu_wr_v_f16_alias_ = nullptr;
    std::uint8_t * pinned_k_ptr_[2] = { nullptr, nullptr };
    std::uint8_t * pinned_v_ptr_[2] = { nullptr, nullptr };
    std::uint32_t  now_pinned_idx_ = 0u;
    std::vector<std::uint8_t> fallback_stage_k_[2];
    std::vector<std::uint8_t> fallback_stage_v_[2];

    std::vector<LayerState> layers_;
    std::unordered_map<std::int32_t, std::size_t> il_to_dense_;

    // Phase 2A + 2B shared worker pool & active-layer pre-decode ring state.
    // Empirically calibrated optimum (Phase 2A/2B RX 7900 XT sweep):
    //   - Logical-only active-layer pre-decode ring W = 4 (~240 KiB total RAM, zero L3 pollution)
    //   - Bytes-driven parallel pack_memcpy (<384 KiB: 1T, 384..1024 KiB: up to 4T, >=1024 KiB: up to 8T)
    static constexpr std::uint32_t kPredecodeWindow = 4u;
    std::uint32_t max_worker_threads_ = 0; // worker threads (excluding main thread)
    bool          workers_started_ = false;
    bool          workers_stop_ = false;
    std::vector<std::thread>   workers_;
    std::vector<WorkerScratch> worker_scratch_;
    std::mutex                 work_mtx_;
    std::condition_variable    work_cv_;
    std::condition_variable    done_cv_;

    // Phase 2B pack dispatch state (protected by work_mtx_).
    PackJob                    pack_job_{};
    std::uint64_t              pack_gen_ = 0;
    std::uint32_t              pack_active_n_ = 0;
    std::uint32_t              pack_done_cnt_ = 0;
    std::vector<std::uint32_t> pack_row_offs_;
    std::vector<std::uint32_t> pack_row_cnts_;

    // Phase 2A active-layer bounded-window pre-decode state (protected by work_mtx_).
    std::vector<std::unique_ptr<PredecodeSlot>> pd_slots_;
    std::uint64_t        pd_session_id_ = 0;
    bool                 pd_active_ = false;
    bool                 pd_cancel_ = false;
    std::int32_t         pd_il_ = -1;
    const std::int32_t * pd_top_k_ = nullptr;
    const float *        pd_top_score_ = nullptr;
    std::uint32_t        pd_n_top_pool_ = 0;
    std::uint32_t        pd_n_group_ = 0;
    std::uint32_t        pd_n_tokens_total_ = 0;
    std::uint32_t        pd_chunk_size_ = 0;
    std::uint32_t        pd_n_chunks_ = 0;
    std::uint32_t        pd_next_claim_ = 0;
    std::uint32_t        pd_window_limit_ = 0;
    std::uint32_t        pd_inflight_workers_ = 0;

    // Phase 3A pure-logical AHEAD candidate packing state (never touches S3-FIFO/page_to_slot/GPU CS).
    bool          ahead_scan_pending_ = false;
    bool          ahead_copy_active_ = false;
    bool          ahead_ready_ = false;
    bool          ahead_cancel_ = false;
    std::uint32_t ahead_workers_active_ = 0;
    std::int32_t  ahead_il_ = -1;
    std::size_t   ahead_dense_idx_ = 0;
    std::uint64_t ahead_session_id_ = 0;
    std::uint32_t ahead_chunk_idx_ = 0;
    std::uint32_t ahead_scatter_n_ = 0;
    std::uint32_t ahead_buf_idx_ = 1;
    std::uint64_t ahead_layout_ver_ = 0;
    std::uint64_t ahead_host_ver_ = 0;
    std::uint64_t ahead_slot_gen_ = 0;
    std::uint32_t ahead_total_rows_ = 0;
    std::vector<AheadPackEntry> ahead_entries_;
    std::vector<std::uint32_t>  ahead_seen_epoch_;  // [total_pages]
    std::vector<std::uint32_t>  ahead_seen_sb_;     // [total_pages], supports G/kpool up to 32
    std::uint32_t               max_written_cell_ = 0;
    bool                        non_tail_fragmented_ = false;
    std::uint32_t               ahead_epoch_ = 0;
    std::atomic<std::size_t>    ahead_copy_next_{0};
    std::size_t                 ahead_copy_total_ = 0;

    // Step inputs (shared across all QSA layers in a single ubatch).
    struct PidLayout {
        std::uint32_t page = 0;        // fast-path management page (c0 / G)
        std::uint32_t c0_page = 0;     // first member management page for lookahead (when has_c0 != 0)
        std::uint32_t row_mask = 0;    // fast-path valid-row bitmask within `page`
        std::uint8_t  fast_contig = 0; // 1 iff all kpool members valid, contiguous, same page, subblock-aligned
        std::uint8_t  subblock = 0;    // fast-path subblock index (off0 / B)
        std::uint8_t  off0 = 0;        // fast-path page offset (c0 % G)
        std::uint8_t  has_c0 = 0;      // 1 iff member 0 is valid (< n_kv)
    };
    bool step_has_write_ = false;
    bool step_has_kpool_ = false;
    std::uint64_t step_meta_gen_ = 0;
    std::vector<std::int64_t> step_write_cells_;
    std::vector<std::int32_t> step_pool_idxs_; // [kpool * n_pool]
    std::vector<PidLayout>    step_pid_layout_; // [n_pool], precomputed once per ubatch
    std::vector<std::int32_t> step_tail_idxs_; // [n_tail * n_tokens]
    std::uint32_t step_kpool_ = 4;
    std::uint32_t step_n_pool_ = 0;
    std::uint32_t step_n_tail_ = 3;
    std::uint32_t step_n_tokens_ = 0;
    std::uint32_t step_n_kv_ = 0;

    // Telemetry counters.
    std::atomic<std::uint64_t> sync_steps_{0};
    std::atomic<std::uint64_t> write_tokens_{0};
    std::atomic<std::uint64_t> rows_needed_{0};
    std::atomic<std::uint64_t> cs_row_hits_{0};
    std::atomic<std::uint64_t> cs_row_misses_{0};
    std::atomic<std::uint64_t> page_evictions_{0};
    std::atomic<std::uint64_t> h2d_calls_{0};
    std::atomic<std::uint64_t> h2d_api_calls_{0};
    std::atomic<std::uint64_t> h2d_rows_uploaded_{0};
    std::atomic<std::uint64_t> h2d_bytes_uploaded_{0};
    std::atomic<std::uint64_t> min_required_miss_bytes_{0};
    std::atomic<std::uint64_t> d2h_write_bytes_{0};
    std::atomic<std::uint64_t> sync_cpu_ns_{0};
    std::atomic<std::uint64_t> h2d_upload_ns_{0};
    std::atomic<std::uint64_t> max_distinct_pages_in_step_{0};
    std::atomic<std::uint64_t> overflow_errors_{0};
    std::atomic<bool>          step_error_{false};
    std::atomic<std::uint64_t> packed_scatter_batches_{0};
    std::atomic<std::uint64_t> inplace_decode_writes_{0};
    std::atomic<std::uint64_t> s3_promotions_{0};
    std::atomic<std::uint64_t> lookahead_avoids_{0};
    std::atomic<std::uint64_t> ahead_pack_hits_{0};
    std::atomic<std::uint64_t> ahead_pack_fallbacks_{0};
    std::atomic<std::uint64_t> ahead_overpacked_blocks_{0};
    std::atomic<std::uint64_t> ahead_underpacked_blocks_{0};
    // Stage 1 (2-2 / Item 4) decode 0-miss data-gate telemetry:
    std::atomic<std::uint64_t> dec_layer_steps_{0};
    std::atomic<std::uint64_t> dec_layer_zero_miss_{0};
    std::atomic<std::uint64_t> dec_layer_low_miss_{0};
    std::atomic<std::uint64_t> dec_layer_high_miss_{0};
    std::atomic<std::uint64_t> dec_full_steps_{0};
    std::atomic<std::uint64_t> dec_full_zero_miss_{0};
    std::atomic<std::uint64_t> dec_single_steps_{0};
    std::atomic<std::uint64_t> dec_single_zero_miss_{0};
    std::atomic<std::uint64_t> dec_verify_steps_{0};
    std::atomic<std::uint64_t> dec_verify_zero_miss_{0};
    std::atomic<std::uint64_t> dec_sync_cpu_ns_{0};
    std::atomic<std::uint64_t> dec_h2d_upload_ns_{0};
    std::atomic<std::uint64_t> dec_h2d_bytes_{0};
    std::atomic<std::uint64_t> seq_rm_invalidated_cells_{0};
    bool cur_dec_step_had_miss_ = false;

    // Opt-in Phase 0 fine-grained breakdown profiler (PPR_STREAM_KV_PROFILE=1; zero overhead when off).
    bool profile_enabled_ = false;
    struct ProfileBucket {
        std::atomic<std::uint64_t> calls{0};
        std::atomic<std::uint64_t> step1_mirror_ns{0};
        std::atomic<std::uint64_t> step2_collect_ns{0};
        std::atomic<std::uint64_t> lookahead_ns{0};
        std::atomic<std::uint64_t> pass12_s3fifo_ns{0};
        std::atomic<std::uint64_t> inplace_ns{0};
        std::atomic<std::uint64_t> pass3_miss_dedup_ns{0};
        std::atomic<std::uint64_t> pack_memcpy_ns{0};
        std::atomic<std::uint64_t> h2d_submit_ns{0};
        std::atomic<std::uint64_t> h2d_wait_ns{0};
        std::atomic<std::uint64_t> h2d_direct_fallback_ns{0};
        std::atomic<std::uint64_t> h2d_direct_fallback_bytes{0};
        std::atomic<std::uint64_t> step3_build_tables_ns{0};
        std::atomic<std::uint64_t> inter_subchunk_gap_ns{0};
        std::atomic<std::uint64_t> inter_subchunk_gaps{0};
    };
    ProfileBucket prof_prefill_{};
    ProfileBucket prof_decode_{};
    mutable std::atomic<std::uint64_t> prof_cb_mask_copy_ns_{0};
    KvStreamMoveOps stream_move_ops_{make_builtin_kv_stream_move_ops("disabled")};
    bool stream_move_ops_frozen_ = false;
    mutable std::atomic<std::uint64_t> prof_cb_scatter_copy_ns_{0};
};

} // namespace ppr
