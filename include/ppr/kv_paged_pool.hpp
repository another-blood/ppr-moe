#pragma once

#include "ppr/instance_dispatch.hpp"
#include "ppr/runtime_config.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ppr {

// Role tags for multi-tag page sharing & reclamation (KV_TIER_OFFLOAD_PLAN.md §4.2.2).
// A page is eligible for physical slot reclamation only when role_tags == 0 && refcount == 0 && in_flight_refs == 0.
enum KvPageRoleTag : std::uint32_t {
    kKvPageTagNone          = 0u,
    kKvPageTagBase          = 1u << 0,
    kKvPageTagSwa           = 1u << 1,
    kKvPageTagRecurrentCkpt = 1u << 2,
    kKvPageTagTailWritable  = 1u << 3,
};

enum class KvPageTier : std::uint8_t {
    vram_cs = 0,
    host_hs = 1,
    disk_arena = 2,
};

// Lightweight per-page key summary in post-RoPE / post-rotation K coordinate space (Step 2b scoring).
struct KvPageSummary {
    bool valid = false;
    std::uint64_t slot_epoch = 0;
    std::uint32_t repr_version = 0;
    std::uint32_t n_head_kv = 0;
    std::uint32_t head_dim = 0;
    std::vector<float> k_min; // [n_head_kv * head_dim]
    std::vector<float> k_max; // [n_head_kv * head_dim]
};

struct KvPendingSummaryPage {
    std::uint64_t page_id = 0;
    std::uint32_t phys_slot = 0;
    std::uint64_t slot_epoch = 0;
    std::uint32_t repr_version = 0;
    std::uint32_t n_valid_tokens = 0;
    bool          is_cold = false;
};

struct KvPendingColdDemotion {
    std::uint64_t page_id = 0;
    std::uint32_t hot_slot = 0;
    std::uint64_t hot_slot_epoch = 0;
    std::uint32_t cold_slot = 0;
    std::uint64_t cold_slot_epoch = 0;
    std::uint32_t repr_version = 0;
    std::uint32_t n_valid_tokens = 0;
};

// Computes exact per-head per-dim [min, max] over a contiguous [n_tokens, n_head_kv, head_dim] F32 K block.
void compute_key_page_minmax(const float * k_f32,
                             std::uint32_t n_tokens,
                             std::uint32_t n_head_kv,
                             std::uint32_t head_dim,
                             std::vector<float> & k_min_out,
                             std::vector<float> & k_max_out);

// Separates logical page identity from mutable physical slot residency (§4.2.2).
struct KvPageDescriptor {
    // Logical identity
    std::uint64_t page_id = 0;
    std::uint64_t ctx_epoch = 0;
    std::int32_t  seq_id = 0;
    std::uint64_t seq_epoch = 0;
    std::uint32_t logical_page_idx = 0;
    std::int32_t  phys_src_layer = -1; // -1 = shared cell layout across layers
    std::int32_t  pos_min = std::numeric_limits<std::int32_t>::max();
    std::int32_t  pos_max = -1;
    std::uint32_t n_valid_tokens = 0;
    std::uint32_t repr_version = 1;

    // Physical residency
    KvPageTier    tier = KvPageTier::vram_cs;
    std::uint32_t phys_slot = 0;      // Physical page index [0 .. total_pages - 1]
    std::uint64_t slot_epoch = 0;     // Monotonic slot generation (guards stale async I/O)
    std::uint32_t refcount = 0;
    std::uint32_t in_flight_refs = 0;

    // Multi-tag lifecycle + B3 storage dtype reservation
    std::uint32_t role_tags = kKvPageTagNone;
    bool          sealed = false;
    bool          is_cold = false;    // M3-1: false = Hot pool (layer.k/v), true = Cold pool (layer.k_cold/v_cold)
    std::uint32_t storage_dtype = 1;  // ggml_type numeric id (default GGML_TYPE_F16 = 1)

    // Exact per-token mapping inside physical slot: cells[k] = phys_slot * page_tokens + k
    std::vector<std::int32_t> cells;
    std::vector<std::int32_t> positions;

    KvPageSummary summary;
};

// Dynamic Scratch capacity calculation (§4.2.3 — replaces any hardcoded 4–8 MiB assumption).
struct B2ScratchPlanInput {
    std::uint64_t k_row_bytes = 0;          // ggml_row_size(type_k, n_embd_k_gqa)
    std::uint64_t v_row_bytes = 0;          // ggml_row_size(type_v, n_embd_v_gqa)
    std::uint64_t n_embd_k_gqa = 0;
    std::uint64_t n_embd_v_gqa = 0;
    std::uint32_t n_head_q = 0;
    std::uint32_t n_kv_selected_padded = 0; // Padded selected rows (multiple of 256)
    std::uint32_t n_tokens = 1;
    std::uint32_t n_streams = 1;
    std::uint32_t concurrent_copies = 1;
    KvB2ExecMode  exec_mode = KvB2ExecMode::ext_rows;
    bool          needs_cast_to_f16 = true; // ggml_get_rows outputs F32 -> cast to F16 for FA
    std::uint64_t scratch_budget_bytes = 0; // 0 = informational only (no budget cap)
};

struct B2ScratchPlan {
    bool feasible = true;
    std::string error;

    std::uint64_t gather_src_bytes = 0;
    std::uint64_t gather_out_bytes = 0;
    std::uint64_t cast_out_bytes = 0;
    std::uint64_t kq_mask_bytes = 0;
    std::uint64_t row_table_bytes = 0;
    std::uint64_t fa_workspace_bytes = 0;
    std::uint64_t total_scratch_bytes = 0;
};

B2ScratchPlan compute_b2_scratch_plan(const B2ScratchPlanInput & in) noexcept;

// Zero-migration short-context direct bypass threshold (§4.2.1):
// clamp(kv_cs_budget_bytes / bytes_per_tok, 16384, 32768), with explicit override support.
std::uint32_t compute_b2_bypass_tokens(std::uint64_t kv_cs_budget_bytes,
                                       std::uint64_t bytes_per_token_all_layers,
                                       std::size_t explicit_override = 0) noexcept;

struct KvPagedPoolConfig {
    std::uint32_t kv_size = 0;               // Total physical cell capacity (multiple of page_tokens)
    std::uint32_t page_tokens = 64;          // Tokens per fixed page (16|32|64|128|256)
    std::uint32_t n_seq_max = 1;             // Step 2a/2b: 1
    std::uint32_t storage_dtype = 1;         // GGML_TYPE_F16 / BF16 / Q8_0 / Q4_0
    std::uint32_t bypass_tokens = 16384;     // Computed zero-migration bypass threshold
    KvB2ExecMode  exec_mode = KvB2ExecMode::auto_select;
    bool          non_linear_slot_order = true; // Exercises logical->physical indirection even on linear decode
    std::uint64_t scratch_est_bytes = 0;

    // Step 2b: Query-aware Top-K sparse page selection (Opt-in per §1.2.5)
    bool          sparse_enabled = false;
    std::uint32_t topk_pages = 32;
    std::uint32_t sink_pages = 2;
    std::uint32_t recent_pages = 4;

    // Milestone 3 (M3-1/M3-2): Opt-in mixed-precision Hot/Cold paged pool
    KvB3ColdDtype b3_cold_dtype = KvB3ColdDtype::off;
    // Direction 5 Phase 5b: Optional per-layer cold dtype override (empty => uniform b3_cold_dtype).
    // Allows tight GPU layers to use Host q3_ppr while roomy GPU layers stay zero-split GPU q4_0/q3_k.
    std::vector<KvB3ColdDtype> b3_per_layer_cold_dtype;
    std::uint32_t b3_hot_pages = 0; // 0 = unified (hot == total_pages)
    KvB3SummaryDtype b3_summary_dtype = KvB3SummaryDtype::f16;
    std::string   b3_disk_dir;
    std::uint64_t b3_disk_budget_bytes = 4ULL << 30;
    bool          b3_disk_share_with_prompt_cache = false;
    bool          b3_disk_direct_io = false; // Wired from 6-layer RuntimeConfig (--kv-spill-direct-io / PPR_KV_SPILL_DIRECT_IO)
    std::uint64_t b3_cold_ram_cap_bytes = 0; // 0 = unlimited RAM (no forced disk spill)
    std::uint64_t b3_disk_staging_cap_bytes = 0; // 0 = default bounded staging cap min(ram_cap/4, 8 MiB)
    std::uint32_t b3_warm_pages = 0;         // Route 2 (Opt-in, 0 = off): per-layer Warm LRU pages
    bool          b3_warm_lag1 = false;      // Route 2 Stage 2B (Opt-in): Step-0 sync + Step-1+ GPU Lag-1 zero-split
    KvB3WarmDtype b3_warm_dtype = KvB3WarmDtype::auto_select; // Stage 3A/3B warm cache dtype
    std::optional<bool> b3_pinned_scratch;   // Per-instance pinned scratch override (nullopt = env default)
};

struct KvPagedPoolStats {
    std::uint32_t page_tokens = 64;
    std::uint32_t total_pages = 0;
    std::uint32_t active_pages = 0;
    std::uint32_t sealed_pages = 0;
    std::uint32_t writable_tail_pages = 0;
    std::uint32_t selected_pages_last = 0;
    std::uint32_t selected_rows_last = 0;
    std::uint32_t padded_rows_last = 0;
    std::uint64_t scratch_est_bytes = 0;
    std::uint32_t bypass_tokens = 0;
    bool          in_bypass_mode = true;
    bool          entered_sparse = false;
    KvB2ExecMode  exec_mode = KvB2ExecMode::ext_rows;

    // Step 2b telemetry
    bool          sparse_enabled = false;
    std::uint32_t topk_pages = 32;
    std::uint32_t sink_pages = 2;
    std::uint32_t recent_pages = 4;
    std::uint64_t sparse_decode_steps = 0;
    std::uint64_t summaries_built_total = 0;

    // Milestone 3 (M3-1/M3-2) telemetry
    KvB3ColdDtype b3_cold_dtype = KvB3ColdDtype::off;
    std::uint32_t hot_pages_capacity = 0;
    std::uint32_t hot_pages_active = 0;
    std::uint32_t cold_pages_active = 0;
    std::uint64_t cold_demotions_total = 0;
};

// Authoritative logical-to-physical paged KV manager for Granularity B2.
// Owns physical page slot allocation, immutable sealing, multi-tag reclamation,
// compact row-table generation, and Context Shift fail-closed guard.
class KvPagedPool {
public:
    explicit KvPagedPool(KvPagedPoolConfig cfg);

    // Context shift is explicitly forbidden in B2 v1 (§4.2.2).
    bool can_shift() const noexcept { return false; }

    // Per-instance frozen KV Warm gather strategy table.
    bool bind_and_freeze_warm_gather_ops(bool quant_ext_active) noexcept;
    bool bind_test_warm_gather_ops(const KvWarmGatherOps & ops, bool freeze = true) noexcept;
    const KvWarmGatherOps & warm_gather_ops() const noexcept { return warm_gather_ops_; }
    bool warm_gather_ops_frozen() const noexcept { return warm_gather_ops_frozen_; }
    const char * bound_warm_gather_mode() const noexcept {
        return warm_gather_ops_.strategy_id ? warm_gather_ops_.strategy_id : "warm_none";
    }

    // Read-only speculative cell allocation (used by llama_kv_cache::find_slot without mutating state).
    bool peek_allocate_cells(std::int32_t seq_id,
                             std::size_t n_tokens,
                             std::vector<std::uint32_t> & out_cells) const;

    // Allocates physical cells for `n_tokens` of `seq_id` with given `positions`.
    // Appends into the active TAG_TAIL_WRITABLE page and seals full pages automatically.
    // Returns false if free physical page capacity is exhausted (no partial mutation).
    bool allocate_cells(std::int32_t seq_id,
                        const std::int32_t * positions,
                        std::size_t n_tokens,
                        std::vector<std::uint32_t> & out_cells);

    // Registers externally-restored cell mappings (e.g. after llama_kv_cache::state_read).
    // Rebuilds page descriptors deterministically from restored (cell, pos) pairs.
    bool adopt_restored_cells(std::int32_t seq_id,
                              const std::vector<std::pair<std::uint32_t, std::int32_t>> & cell_pos_pairs);

    // P1-2: Rebuilds a sequence's hot + cold page layout directly from chronologically sorted
    // snapshot positions (supporting cell_count > hot_pages * page_tokens when cold pool is active).
    bool rebuild_seq_from_snapshot(std::int32_t seq_id,
                                   const std::vector<std::int32_t> & sorted_positions,
                                   std::uint32_t cold_storage_dtype,
                                   std::vector<KvPageDescriptor> & out_pages);

    // Removes tokens in [p0, p1) for seq_id (p0 < 0 -> 0; p1 < 0 -> INT_MAX).
    // Reclaims physical page slots whose active tokens become 0 and refcount/in_flight_refs == 0.
    bool seq_rm(std::int32_t seq_id, std::int32_t p0, std::int32_t p1);
    void seq_keep(std::int32_t seq_id);
    void clear();

    std::int32_t seq_pos_min(std::int32_t seq_id) const noexcept;
    std::int32_t seq_pos_max(std::int32_t seq_id) const noexcept;
    std::uint32_t seq_n_cells(std::int32_t seq_id) const noexcept;
    std::vector<std::int32_t> active_seq_ids() const;
    std::vector<std::uint32_t> take_reclaimed_cold_slots();

    // Padded compact row count (multiple of 256, clamped to [256, kv_size]) for Step 2a all-page selection.
    std::uint32_t padded_selected_rows(std::int32_t seq_id, std::uint32_t extra_tokens = 0) const noexcept;

    // Step 2b: returns true iff sparse Top-K decode is active for this ubatch
    // (sparse_enabled && ubatch_n_tokens == 1 && seq_n_cells > bypass_tokens && middle_candidates > topk_pages).
    bool should_use_sparse_decode(std::int32_t seq_id, std::uint32_t ubatch_n_tokens) const noexcept;

    // Step 2b: exact valid row count emitted by every layer during sparse decode (constant across layers!).
    std::uint32_t sparse_selected_valid_rows(std::int32_t seq_id) const noexcept;

    // Step 2b: ubatch-aware padded row count (uses sparse count during sparse decode, else exact all-pages).
    std::uint32_t padded_selected_rows_for_ubatch(std::int32_t seq_id, std::uint32_t ubatch_n_tokens) const noexcept;

    // Step 2b: per-layer sealed page summary lifecycle (stored out-of-band from KvPageDescriptor for fast prepare()).
    bool has_pending_summary_pages(std::int32_t seq_id) const noexcept;
    std::vector<std::uint64_t> pending_summary_page_ids(std::int32_t seq_id) const;
    void mark_summary_pages_complete(std::int32_t seq_id, const std::vector<std::uint64_t> & page_ids);
    std::vector<KvPendingSummaryPage> pending_summary_pages(std::int32_t seq_id, std::int32_t il) const;
    bool update_page_layer_summary(std::int32_t seq_id,
                                   std::uint64_t page_id,
                                   std::uint64_t slot_epoch,
                                   std::uint32_t repr_version,
                                   std::int32_t il,
                                   std::uint32_t n_head_kv,
                                   std::uint32_t head_dim,
                                   std::vector<float> k_min,
                                   std::vector<float> k_max);

    // Step 2b: Query-aware per-layer Top-K page selection (GQA scale-invariant interval upper-bound scoring).
    // Writes chronologically sorted, deduplicated physical cell indices into out_rows[0 .. n_valid - 1]
    // and fills [n_valid .. n_rows_padded - 1] with safe_row (if sanitize_neg_to_safe) or -1.
    std::uint32_t select_sparse_rows_for_layer(std::int32_t seq_id,
                                               std::int32_t il,
                                               const float * q_f32,
                                               std::uint32_t n_head_q,
                                               std::uint32_t head_dim,
                                               float kq_scale,
                                               std::int32_t * out_rows,
                                               std::uint32_t n_rows_padded,
                                               bool sanitize_neg_to_safe) const;

    // Step 2b (GPU-resident pure stock-op selector): builds shared per-token inputs once on CPU:
    //   slot_mask_out[total_pages_cap]: 0.0f for full sealed middle candidate slots, -1e9f otherwise.
    //   fixed_pad_rows_out[n_nonmid_rows]: chronologically sorted pinned cells (sink + recent + tail +
    //     any partial sealed holes), padded to n_nonmid_rows with safe_row (if sanitize_neg_to_safe) or -1.
    // Returns exact n_valid = topk_pages * page_tokens + n_pinned_rows.
    std::uint32_t build_gpu_sparse_inputs(std::int32_t seq_id,
                                          float * slot_mask_out,
                                          std::uint32_t total_pages_cap,
                                          std::int32_t * fixed_pad_rows_out,
                                          std::uint32_t n_nonmid_rows,
                                          bool sanitize_neg_to_safe) const;

    // Milestone 3 (M3-1/M3-2): Mixed-precision Hot/Cold paged pool API.
    bool has_b3_cold_pool() const noexcept { return cfg_.b3_cold_dtype != KvB3ColdDtype::off; }
    std::uint32_t hot_pages_capacity() const noexcept { return hot_pages_; }
    bool has_pending_cold_demotions(std::int32_t seq_id) const noexcept;
    std::vector<KvPendingColdDemotion> begin_cold_demotions(std::int32_t seq_id);
    bool commit_cold_demotion(std::int32_t seq_id,
                              const KvPendingColdDemotion & dem,
                              std::uint32_t cold_storage_dtype,
                              std::uint32_t & freed_hot_slot_out);
    void abort_cold_demotion(const KvPendingColdDemotion & dem);

    void padded_mixed_rows_for_ubatch(std::int32_t seq_id,
                                      std::uint32_t ubatch_n_tokens,
                                      std::uint32_t & out_cold_rows,
                                      std::uint32_t & out_hot_rows,
                                      std::uint32_t & out_cold_pinned_rows) const noexcept;

    void build_mixed_dense_tables(std::int32_t seq_id,
                                  std::int32_t * cold_rows_out,
                                  std::int32_t * cold_pos_out,
                                  std::uint32_t n_cold_padded,
                                  std::uint32_t & n_cold_valid_out,
                                  std::int32_t * hot_rows_out,
                                  std::int32_t * hot_pos_out,
                                  std::uint32_t n_hot_padded,
                                  std::uint32_t & n_hot_valid_out) const;

    std::uint32_t build_gpu_sparse_inputs_mixed(std::int32_t seq_id,
                                                float * slot_mask_out,
                                                std::uint32_t total_pages_cap,
                                                std::int32_t * cold_pinned_rows_out,
                                                std::uint32_t n_cold_pinned_cap,
                                                std::int32_t * hot_fixed_pad_rows_out,
                                                std::uint32_t n_hot_rows) const;

    // Persistent per-layer selector userdata for ggml_custom_4d (valid across graph reuse).
    struct LayerSelectorCtx {
        KvPagedPool * pool = nullptr;
        std::int32_t  il = 0;
        std::int32_t  seq_id = 0;
        float         kq_scale = 1.0f;
        bool          sanitize_neg_to_safe = false;
    };
    LayerSelectorCtx * layer_selector_ctx(std::int32_t il,
                                          std::int32_t seq_id,
                                          float kq_scale,
                                          bool sanitize_neg_to_safe);

    void record_step_mode(bool sparse_step) noexcept;
    void record_step_mode(std::int32_t seq_id, bool sparse_step) noexcept;

    // Builds the compact I32 row list of all selected pages (Step 2a: all active pages + writable tail)
    // for `seq_id`, deduplicated and ordered by (pos).
    // Padding slots [valid_count .. n_rows_padded - 1] are filled with -1 (for ext_rows & kq_mask).
    // Returns number of valid rows written.
    std::uint32_t build_compact_row_table(std::int32_t seq_id,
                                          std::int32_t * out_rows,
                                          std::uint32_t n_rows_padded) const;

    // Multi-tag page sharing & deferred reclamation (§4.2.2):
    // Physical slot is reclaimed ONLY when role_tags == 0 && refcount == 0 && in_flight_refs == 0.
    bool attach_role_tag(std::int32_t seq_id, std::uint64_t page_id, KvPageRoleTag tag);
    bool detach_role_tag(std::int32_t seq_id, std::uint64_t page_id, KvPageRoleTag tag);
    bool acquire_in_flight(std::int32_t seq_id, std::uint64_t page_id);
    void release_in_flight(std::int32_t seq_id, std::uint64_t page_id);
    std::size_t deferred_reclaim_count() const noexcept;
    std::size_t free_page_count() const noexcept;

    // Per-sequence exact -> approx_b2 namespace latch (§1.2.5 / P2-4).
    bool has_entered_sparse() const noexcept;
    bool has_seq_entered_sparse(std::int32_t seq_id) const noexcept;
    void mark_entered_sparse() noexcept;
    void mark_seq_entered_sparse(std::int32_t seq_id) noexcept;

    // Read-only descriptor inspection (for tests & Step 2b scoring/eviction).
    std::vector<KvPageDescriptor> snapshot_pages(std::int32_t seq_id) const;

    struct StateSnapshot {
        std::uint64_t ctx_epoch = 1;
        std::uint64_t next_page_id = 1;
        std::vector<std::uint64_t> slot_epochs;
        std::vector<std::uint32_t> free_slots;
        std::vector<std::uint64_t> cold_slot_epochs;
        std::vector<std::uint32_t> cold_free_slots;
        std::map<std::int32_t, std::vector<KvPageDescriptor>> seq_pages;
        std::map<std::int32_t, std::uint64_t> seq_epochs;
        std::unordered_map<std::int32_t, std::unordered_set<std::uint64_t>> seq_pending_summary_ids;
        bool entered_sparse = false;
        std::unordered_set<std::int32_t> seq_entered_sparse;
    };
    StateSnapshot snapshot_state() const;
    void restore_state(const StateSnapshot & snap);

    // O(touched-pages) incremental undo log for llama_kv_cache::prepare() trial allocation.
    // Replaces full-pool StateSnapshot deep-copy on every prepare() step.
    struct PrepareUndoEntry {
        std::int32_t seq_id = 0;
        bool seq_pages_existed = false;
        bool seq_epoch_existed = false;
        std::uint64_t prev_seq_epoch = 0;
        std::uint64_t prev_next_page_id = 0;

        bool had_mutable_tail = false;
        std::size_t prev_num_pages = 0;
        std::uint32_t prev_tail_n_valid = 0;
        std::int32_t prev_tail_pos_min = std::numeric_limits<std::int32_t>::max();
        std::int32_t prev_tail_pos_max = -1;
        std::uint32_t prev_tail_role_tags = kKvPageTagNone;
        bool prev_tail_sealed = false;

        std::vector<std::uint32_t> alloc_slots;
        std::vector<std::uint64_t> added_pending_summary_ids;
    };
    struct PrepareUndoLog {
        bool active = false;
        std::vector<PrepareUndoEntry> entries;
    };
    void begin_prepare_undo(PrepareUndoLog & log);
    void rollback_prepare_undo(PrepareUndoLog & log);

    class ScopedPrepareUndo {
    public:
        explicit ScopedPrepareUndo(KvPagedPool * pool) noexcept : pool_(pool) {
            if (pool_) {
                pool_->begin_prepare_undo(log_);
            }
        }
        ~ScopedPrepareUndo() noexcept {
            rollback();
        }
        void rollback() noexcept {
            if (pool_ && log_.active) {
                pool_->rollback_prepare_undo(log_);
            }
        }
        ScopedPrepareUndo(const ScopedPrepareUndo &) = delete;
        ScopedPrepareUndo & operator=(const ScopedPrepareUndo &) = delete;

    private:
        KvPagedPool * pool_ = nullptr;
        PrepareUndoLog log_;
    };

    KvPagedPoolStats stats() const noexcept;
    const KvPagedPoolConfig & config() const noexcept { return cfg_; }
    std::uint32_t total_pages() const noexcept { return total_pages_; }
    void set_resolved_exec_mode(KvB2ExecMode mode) noexcept;

private:
    std::optional<std::uint32_t> alloc_phys_slot_locked();
    void free_phys_slot_locked(std::uint32_t slot);
    std::optional<std::uint32_t> alloc_cold_slot_locked();
    void free_cold_slot_locked(std::uint32_t slot, bool record_reclaim = true);
    void free_page_slot_locked(const KvPageDescriptor & page);
    void try_seal_page_locked(KvPageDescriptor & page);
    void retire_base_page_locked(KvPageDescriptor && page);
    KvPageDescriptor * find_page_locked(std::int32_t seq_id, std::uint64_t page_id, bool & in_deferred);

    mutable std::mutex mu_;
    KvPagedPoolConfig cfg_;
    std::uint32_t total_pages_ = 0;
    std::uint32_t hot_pages_ = 0;
    std::uint64_t ctx_epoch_ = 1;
    std::uint64_t next_page_id_ = 1;
    std::vector<std::uint64_t> slot_epochs_;
    std::vector<std::uint32_t> free_slots_;
    std::vector<std::uint64_t> cold_slot_epochs_;
    std::vector<std::uint32_t> cold_free_slots_;
    std::vector<std::uint32_t> reclaimed_cold_slots_;
    std::map<std::int32_t, std::vector<KvPageDescriptor>> seq_pages_;
    std::map<std::int32_t, std::uint64_t> seq_epochs_;
    // Pages detached from seq_pages_ but still pinned by another role tag (e.g. RecurrentCkpt/Swa)
    // or in_flight_refs > 0; physical slot is freed only when role_tags == 0 && refcount == 0 && in_flight_refs == 0.
    std::unordered_map<std::uint64_t, KvPageDescriptor> deferred_reclaim_;

    // Out-of-band per-page per-layer key summaries: page_id -> (layer_il -> KvPageSummary)
    std::unordered_map<std::uint64_t, std::unordered_map<std::int32_t, KvPageSummary>> page_summaries_;
    // Per-sequence index of sealed full pages awaiting summary sync (eliminates O(total_pages) per-step scan).
    std::unordered_map<std::int32_t, std::unordered_set<std::uint64_t>> seq_pending_summary_ids_;
    PrepareUndoLog * active_prepare_undo_ = nullptr;
    std::map<std::int32_t, std::unique_ptr<LayerSelectorCtx>> selector_ctxs_;

    mutable std::uint32_t last_selected_pages_ = 0;
    mutable std::uint32_t last_selected_rows_ = 0;
    mutable std::uint32_t last_padded_rows_ = 0;
    bool last_step_sparse_ = false;
    bool entered_sparse_ = false;
    std::unordered_set<std::int32_t> seq_entered_sparse_;
    std::uint64_t sparse_decode_steps_ = 0;
    std::uint64_t summaries_built_total_ = 0;
    std::uint64_t cold_demotions_total_ = 0;

    // P1-2: Reusable scratch buffers guarded by mu_ (0 steady-state heap allocations).
    mutable std::vector<std::size_t> scratch_pinned_;
    mutable std::vector<std::size_t> scratch_middle_;
    mutable std::vector<std::pair<std::int32_t, std::int32_t>> scratch_pc_a_;
    mutable std::vector<std::pair<std::int32_t, std::int32_t>> scratch_pc_b_;
    mutable std::vector<std::uint16_t> scratch_cell_epoch_;
    mutable std::uint16_t scratch_cell_stamp_ = 0;
    KvWarmGatherOps warm_gather_ops_{make_builtin_kv_warm_gather_ops("warm_none")};
    bool warm_gather_ops_frozen_ = false;
    mutable std::unordered_set<std::int32_t> scratch_cell_overflow_seen_;
};

// Thread-local RAII binder passing validated B2 paged config into model.create_memory() -> llama_kv_cache
// without changing upstream llama_model::create_memory() signatures (0 ggml/ diff).
class ScopedB2PagedConfig {
public:
    explicit ScopedB2PagedConfig(const KvPagedPoolConfig * cfg) noexcept;
    ~ScopedB2PagedConfig() noexcept;
    ScopedB2PagedConfig(const ScopedB2PagedConfig &) = delete;
    ScopedB2PagedConfig & operator=(const ScopedB2PagedConfig &) = delete;

private:
    const KvPagedPoolConfig * previous_;
};

const KvPagedPoolConfig * active_b2_paged_config() noexcept;

} // namespace ppr
