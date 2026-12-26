#pragma once

#include "ppr/runtime_config.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ppr {

class KvSpillArena;
struct KvSegmentedRecord;

// Fast IEEE-754 binary16 <-> float32 helpers (self-contained, 0 ggml/ dependency).
std::uint16_t b3_f32_to_f16(float x) noexcept;
float b3_f16_to_f32(std::uint16_t h) noexcept;

// Orthonormal in-place Walsh-Hadamard transform (power-of-2 block length n, scaled by 1/sqrt(n)).
// Self-inverse: fwht_block_inplace(x, n) applied twice recovers x exactly.
void b3_fwht_block_inplace(float * x, std::size_t n) noexcept;

// Asymmetric MSE-optimized group quantizer (3-bit or 2-bit per element, group size 64 or 32).
// Block layout (group size G in {32, 64}):
//   [0..1]: uint16_t fp16 min_val
//   [2..3]: uint16_t fp16 scale  (x_hat = min_val + q * scale, q in [0..(1<<bits)-1])
//   [4..]:  packed bitstream (G * bits / 8 bytes: 24 B for G=64 b=3 -> 28 B/64 = 3.50 bpe;
//                             16 B for G=64 b=2 -> 20 B/64 = 2.50 bpe).
struct KvB3QuantSpec {
    std::uint8_t bits = 3;         // 2 or 3
    std::uint32_t group_size = 64; // 64 (if row_elems % 64 == 0) else 32
};

// Route 1: Single-binary cross-platform runtime SIMD dispatch tiers.
// Selected once via std::call_once + __builtin_cpu_supports() (OSXSAVE + XCR0 safe; never raw cpuid).
// x86_64 splits SIMD and F16C detection cleanly so Ivy Bridge hits avx_f16c and restricted VMs never SIGILL.
// ARM64 (AArch64) uses mandatory ARMv8.0-A NEON + vcvt_f16_f32/vcvt_f32_f16 (zero FEAT_FP16 dependency).
enum class KvB3SimdTier : std::uint8_t {
    scalar    = 0,
    avx_f16c  = 1,
    avx2      = 2,
    avx2_f16c = 3,
    neon      = 4,
};

KvB3SimdTier kv_b3_active_simd_tier() noexcept;
const char * kv_b3_simd_tier_name(KvB3SimdTier tier) noexcept;
const char * kv_b3_active_simd_name() noexcept;
bool kv_b3_simd_tier_supported(KvB3SimdTier tier) noexcept;

// Explicit-tier entrypoints (for multi-tier bit-exact verification in unit tests).
void kv_b3_encode_rows_tier(KvB3SimdTier tier,
                            const float * src_f32,
                            std::uint32_t n_rows,
                            std::uint32_t row_elems,
                            KvB3QuantSpec spec,
                            std::uint8_t * dst_bytes) noexcept;

void kv_b3_decode_row_to_f32_tier(KvB3SimdTier tier,
                                  const std::uint8_t * src_row,
                                  std::uint32_t row_elems,
                                  KvB3QuantSpec spec,
                                  float * dst_f32) noexcept;

void kv_b3_decode_row_to_f16_tier(KvB3SimdTier tier,
                                  const std::uint8_t * src_row,
                                  std::uint32_t row_elems,
                                  KvB3QuantSpec spec,
                                  std::uint16_t * dst_f16) noexcept;

// Exact per-record disk arena sizing constants shared by KvB3ColdPageStore & VramPlacementPlanner:
// KvSpillArena::kHeaderSize (128 B) + 2*uint32 token_ids (8 B) + compat_key "g<gen>" (<= 16 B)
// + KvB3ColdPageStore::B3BlobHeader (28 B) = 180 B.
inline constexpr std::uint64_t kKvB3ColdDiskSlotBytes = 32ULL << 10;
inline constexpr std::uint64_t kKvB3ColdDiskRecordOverheadBytes = 128ULL + 8ULL + 16ULL + 28ULL;

bool kv_b3_row_width_supported(std::uint32_t row_elems) noexcept;
bool kv_b3_layer_geometry_supported(std::uint32_t n_embd_k_gqa,
                                    std::uint32_t n_embd_v_gqa) noexcept;
KvB3QuantSpec kv_b3_default_spec(std::uint8_t bits, std::uint32_t row_elems) noexcept;
std::size_t kv_b3_row_encoded_bytes(std::uint32_t row_elems, KvB3QuantSpec spec) noexcept;
std::uint64_t kv_b3_layer_page_encoded_bytes(KvB3ColdDtype cold,
                                             std::uint32_t page_tokens,
                                             std::uint32_t n_embd_k_gqa,
                                             std::uint32_t n_embd_v_gqa) noexcept;

void kv_b3_encode_rows(const float * src_f32,
                       std::uint32_t n_rows,
                       std::uint32_t row_elems,
                       KvB3QuantSpec spec,
                       std::uint8_t * dst_bytes) noexcept;

void kv_b3_decode_row_to_f32(const std::uint8_t * src_row,
                             std::uint32_t row_elems,
                             KvB3QuantSpec spec,
                             float * dst_f32) noexcept;

void kv_b3_decode_row_to_f16(const std::uint8_t * src_row,
                             std::uint32_t row_elems,
                             KvB3QuantSpec spec,
                             std::uint16_t * dst_f16) noexcept;

struct KvB3CodecStats {
    KvB3ColdDtype cold_dtype = KvB3ColdDtype::off;
    std::uint8_t  k_bits = 0;
    std::uint8_t  v_bits = 0;
    std::uint64_t stored_layer_pages = 0;
    std::uint64_t raw_f16_bytes = 0;
    std::uint64_t compressed_bytes = 0;
    std::uint64_t resident_ram_bytes = 0;
    std::uint64_t decoded_rows_total = 0;
    std::uint64_t disk_spilled_pages = 0;
    std::uint64_t disk_reloads_total = 0;
    std::uint64_t disk_copy_reused_evictions = 0; // Opt 1a: unmodified reloaded pages evicted without re-serializing
    std::uint64_t serialized_bytes_total = 0;     // Opt 1a: actual bytes serialized for first-time disk spill
    std::uint64_t async_writebacks_submitted = 0; // Opt 1b: pages proactively submitted asynchronously before cap
    std::uint64_t async_evictions_zero_wait = 0;  // Opt 1b: first-time evictions satisfied with 0 flush_sync wait
    std::uint64_t sync_evict_flushes = 0;         // Opt 1b: coalesced flush_sync fallback calls during eviction
    double        evict_sync_wait_ms = 0.0;       // Opt 1b: cumulative wall-clock ms waiting in flush_sync
    std::uint64_t async_inflight_bytes = 0;       // Opt 1b: current bounded RAM bytes staged/in-flight for writeback
    std::uint64_t reload_transient_drops = 0;     // A2: reloaded pages released right after decode to honor ram_cap_bytes_
    std::uint64_t peak_reload_workspace_bytes = 0;// A2: peak single-page transient reload workspace observed
    std::uint64_t warm_hits_total = 0;
    std::uint64_t warm_misses_total = 0;
    std::uint64_t warm_prefill_warmups = 0;
    bool          warm_shared_pool = false;
    double        compression_ratio = 1.0;
};

// Route 2: Deterministic O(1) collision-free per-layer Warm LRU tracker.
// Shared by Stage 2A (Host F16 Warm LRU) and Stage 2B (GPU F16 Lag-1 Warm Cache).
class KvB3WarmLruLayer {
public:
    static constexpr std::uint32_t kInvalidSlot = 0xFFFFFFFFu;

    struct Miss {
        std::uint32_t cold_slot = kInvalidSlot;
        std::uint32_t warm_slot = kInvalidSlot;
    };

    explicit KvB3WarmLruLayer(std::uint32_t capacity = 0);

    void reset(std::uint32_t capacity);
    void clear();
    std::uint32_t capacity() const noexcept { return capacity_; }
    std::uint32_t resident_count() const noexcept { return static_cast<std::uint32_t>(cold_to_warm_.size()); }
    std::uint64_t eviction_gen() const noexcept { return eviction_gen_; }

    bool lookup(std::uint32_t cold_slot, std::uint32_t & warm_slot_out) const noexcept;
    void invalidate_cold_slot(std::uint32_t cold_slot);

    // Resolves a batch of required cold_slots (may contain duplicates) into warm_slots
    // without evicting any slot needed in the same batch. Appends newly bound misses to out_misses.
    bool resolve_batch(const std::vector<std::uint32_t> & required_cold_slots,
                       std::vector<std::uint32_t> & out_warm_slots,
                       std::vector<Miss> & out_misses,
                       std::uint64_t * hits_inc = nullptr,
                       std::uint64_t * misses_inc = nullptr);

    // Single-slot touch/allocate helper (used by Stage 2A Host Warm LRU).
    bool touch_or_allocate(std::uint32_t cold_slot, std::uint32_t & warm_slot_out, bool & was_hit_out);

private:
    std::uint32_t capacity_ = 0;
    std::uint64_t eviction_gen_ = 0;
    std::vector<std::uint32_t> warm_to_cold_;
    std::unordered_map<std::uint32_t, std::uint32_t> cold_to_warm_;
    std::list<std::uint32_t> lru_order_; // front = MRU, back = LRU
    std::vector<std::list<std::uint32_t>::iterator> warm_pos_;

    // Persistent scratch buffers for zero-allocation steady-state resolve_batch (P0-2).
    std::vector<std::uint32_t> scratch_unique_req_;
    std::vector<std::uint32_t> scratch_missed_unique_;
    std::vector<std::uint64_t> scratch_protected_epoch_;
    std::unordered_set<std::uint32_t> scratch_seen_;
    std::uint64_t scratch_epoch_ = 0;
};

// Compressed cold-page store for M3-2 (q3_ppr: 3-bit K / 3-bit V = 4.57x; q2_ppr: 2-bit K / 2-bit V = 6.40x).
// Zero GPU VRAM for cold history; lock-free parallel decode in RAM-only mode, plus optional
// bounded-RAM KvSpillArena disk spill/reload when PPR_KV_DISK_DIR is configured.
class KvB3ColdPageStore {
public:
    KvB3ColdPageStore(KvB3ColdDtype cold_dtype,
                      std::uint32_t page_tokens,
                      std::uint32_t total_pages);

    KvB3ColdDtype cold_dtype() const noexcept { return cold_dtype_; }
    std::uint32_t page_tokens() const noexcept { return page_tokens_; }
    std::uint32_t total_pages() const noexcept { return total_pages_; }
    std::uint8_t  k_bits() const noexcept { return k_bits_; }
    std::uint8_t  v_bits() const noexcept { return v_bits_; }

    void register_layer(std::int32_t il, std::uint32_t n_embd_k_gqa, std::uint32_t n_embd_v_gqa);

    // Optional bounded-RAM disk spill backed by KvSpillArena (pinned_live blocks).
    // staging_cap_bytes == 0 derives default bounded staging cap min(ram_cap_bytes / 4, 8 MiB).
    void enable_disk_spill(std::shared_ptr<KvSpillArena> arena,
                           std::uint64_t ram_cap_bytes,
                           std::uint64_t staging_cap_bytes = 0);

    // Route 2 Stage 2A (Opt-in): Host-side decoded F16 Warm LRU cache (exact Step-t Top-K).
    // Automatically uses a single Cross-Layer Shared Exact-LRU pool (capacity = n_layers * warm_pages_per_layer)
    // when all registered layers share identical (n_embd_k_gqa, n_embd_v_gqa), falling back seamlessly to
    // per-layer pools if layer geometries differ.
    void enable_host_warm_cache(std::uint32_t warm_pages_per_layer);
    std::uint32_t host_warm_pages() const noexcept { return host_warm_pages_; }
    bool host_warm_enabled() const noexcept { return host_warm_enabled_.load(std::memory_order_acquire); }
    bool host_warm_is_shared() const noexcept { return shared_warm_active_.load(std::memory_order_acquire); }
    std::uint32_t host_warm_total_capacity() const noexcept;
    std::uint32_t host_warm_resident_count() const noexcept;

    // Prefill tail warmup: decodes valid non-resident cold pages of layer `il` via the exact
    // compressed codec path and installs them into the Stage 2A Host Warm LRU before Decode Step 1.
    // Returns the number of newly installed warm pages (0 if host warm cache is disabled).
    std::uint32_t warmup_host_warm_pages(std::int32_t il,
                                         const std::vector<std::uint32_t> & cold_slots) const;

    // Route 2 Stage 2B helper: Decodes an entire cold page (page_tokens rows) directly to contiguous F16 K & V.
    bool decode_page_kv_f16(std::int32_t il,
                            std::uint32_t cold_slot,
                            std::uint16_t * dst_k_f16,
                            std::uint16_t * dst_v_f16) const;

    // Route 2 Stage 3A helper: Decodes an entire cold page (page_tokens rows) directly to contiguous F32 K & V
    // (for Q8_0 warm cache quantization without intermediate F16 rounding).
    bool decode_page_kv_f32(std::int32_t il,
                            std::uint32_t cold_slot,
                            float * dst_k_f32,
                            float * dst_v_f32) const;

    // Route 2 Stage 3B helper: Copies raw encoded cold-page bytes (page_tokens * row_bytes) with zero CPU decode
    // (reuses load_slot_encoded_offlock so disk-spilled pages reload identically off-lock).
    bool copy_page_raw_encoded(std::int32_t il,
                               std::uint32_t cold_slot,
                               std::uint8_t * dst_k_bytes,
                               std::uint8_t * dst_v_bytes) const;

    // Route 2 Stage 3B metadata helper: queries registered per-layer quantization specs and encoded row widths.
    bool get_layer_quant_spec(std::int32_t il,
                              KvB3QuantSpec & k_spec_out,
                              KvB3QuantSpec & v_spec_out,
                              std::size_t & k_row_bytes_out,
                              std::size_t & v_row_bytes_out) const noexcept;

    // Pre-encoded cold page payload for parallel off-lock encoding + deterministic commit (P0-1 / P0-3).
    struct EncodedPage {
        std::vector<std::uint8_t> k_bytes;
        std::vector<std::uint8_t> v_bytes;
        bool has_v = false;
    };

    // Encodes K (and optional V) for layer `il` completely off-lock (thread-safe across layers/pages).
    bool encode_page_offlock(std::int32_t il,
                             const float * k_f32,
                             const float * v_f32,
                             EncodedPage & out) const;

    // Commits a pre-encoded page at (il, cold_slot) under exclusive lock (respecting RAM cap & disk spill).
    bool commit_preencoded_page(std::int32_t il,
                                std::uint32_t cold_slot,
                                EncodedPage && encoded);

    // Compresses and stores one sealed cold page (K and optional V) at (il, cold_slot).
    bool store_page(std::int32_t il,
                    std::uint32_t cold_slot,
                    const float * k_f32,
                    const float * v_f32);

    // P1-2 streaming snapshot helpers: store K first (clears prior slot), then V (finalizes & evicts if over RAM cap).
    bool store_page_k(std::int32_t il, std::uint32_t cold_slot, const float * k_f32);
    bool store_page_v(std::int32_t il, std::uint32_t cold_slot, const float * v_f32);

    // Persistent per-layer userdata for ggml_custom_4d (valid across graph reuse).
    struct LayerStore;
    struct LayerGatherCtx {
        const KvB3ColdPageStore * store = nullptr;
        LayerStore * layer = nullptr;
        std::int32_t il = 0;
        std::uint32_t n_embd_k_gqa = 0;
        std::uint32_t n_embd_v_gqa = 0;
    };
    LayerGatherCtx * layer_gather_ctx(std::int32_t il);

    // Fast planar decode (zero ggml_cont!):
    //   K_f16 written contiguously to dst_planar_f16 + r * n_embd_k_gqa
    //   V_f16 written contiguously to dst_planar_f16 + n_cold_total * n_embd_k_gqa + r * n_embd_v_gqa
    // Lock-free in default RAM-only mode; thread-safe reload when disk spill is active.
    void decode_rows_planar_f16(const LayerGatherCtx & ctx,
                                const std::int32_t * cold_cells,
                                std::uint32_t n_cold_total,
                                std::uint32_t row_begin,
                                std::uint32_t row_end,
                                std::uint16_t * dst_planar_f16) const;

    // Interleaved decode (backward-compatible helper):
    //   dst_f16_row[r] = [K_f16(n_embd_k_gqa), V_f16(n_embd_v_gqa)]
    void decode_rows_interleaved_f16(std::int32_t il,
                                     const std::int32_t * cold_cells,
                                     std::uint32_t row_begin,
                                     std::uint32_t row_end,
                                     std::uint16_t * dst_f16_interleaved) const;

    // Decodes an entire cold page's K back to F32 [page_tokens * n_embd_k_gqa] (for summary rebuild).
    bool decode_page_k_f32(std::int32_t il, std::uint32_t cold_slot, std::vector<float> & k_f32_out) const;

    // Binary serialization compatible with KvPageSwapEngine / KvSpillArena disk spill.
    bool serialize_page_blob(std::int32_t il, std::uint32_t cold_slot, std::vector<std::uint8_t> & blob_out) const;
    bool load_page_blob(std::int32_t il, std::uint32_t cold_slot, const std::uint8_t * blob, std::size_t blob_size);

    void clear_slot_all_layers(std::uint32_t cold_slot);
    void clear();

    // P1-3: Per-step fail-closed I/O error propagation (distinguishes real cold-page failures from cell < 0 padding).
    void clear_decode_error() const noexcept { decode_io_errors_.store(0u, std::memory_order_release); }
    bool has_decode_error() const noexcept { return decode_io_errors_.load(std::memory_order_acquire) != 0u; }
    std::uint64_t decode_error_count() const noexcept { return decode_io_errors_.load(std::memory_order_acquire); }

    // P2-5 / P1-6 / P2-01 introspection for bounded-RAM, capacity release & FIFO tests.
    std::size_t resident_fifo_size() const noexcept;
    std::uint64_t resident_ram_bytes() const noexcept;
    std::uint64_t resident_capacity_bytes() const noexcept;

    KvB3CodecStats stats() const noexcept;

    // Concurrent-reader Exact-LRU tracker keyed by uint64_t (either (il<<32)|cold_slot for
    // cross-layer shared pools or cold_slot for per-layer fallback pools).
    // Hit path runs under shared_lock with atomic per-slot timestamps (zero reader serialization);
    // miss path selects the exact minimum timestamp slot under unique_lock.
    struct SharedWarmLru {
        static constexpr std::uint64_t kInvalidKey = 0xFFFFFFFFFFFFFFFFULL;
        std::uint32_t capacity_ = 0;
        std::vector<std::uint64_t> warm_to_key_;
        std::unordered_map<std::uint64_t, std::uint32_t> key_to_warm_;
        std::unique_ptr<std::atomic<std::uint64_t>[]> slot_ticks_;
        mutable std::atomic<std::uint64_t> lru_clock_{0};

        void reset(std::uint32_t cap);
        void clear();
        std::uint32_t capacity() const noexcept { return capacity_; }
        std::uint32_t resident_count() const noexcept { return static_cast<std::uint32_t>(key_to_warm_.size()); }
        bool lookup(std::uint64_t key, std::uint32_t & warm_slot_out) const noexcept;
        bool lookup_and_touch_concurrent(std::uint64_t key, std::uint32_t & warm_slot_out) const noexcept;
        void invalidate(std::uint64_t key);
        bool touch_or_allocate(std::uint64_t key, std::uint32_t & warm_slot_out, bool & was_hit_out);
    };

    struct LayerStore {
        std::int32_t il = 0;
        std::uint32_t n_embd_k_gqa = 0;
        std::uint32_t n_embd_v_gqa = 0;
        KvB3QuantSpec k_spec;
        KvB3QuantSpec v_spec;
        std::size_t k_row_bytes = 0;
        std::size_t v_row_bytes = 0;
        std::size_t k_page_bytes = 0;
        std::size_t v_page_bytes = 0;
        // Per-slot compressed buffers (allocated on store; stable pointer during read)
        std::vector<std::vector<std::uint8_t>> k_pages;
        std::vector<std::vector<std::uint8_t>> v_pages;
        std::vector<std::uint8_t> valid;        // 1 if logically stored (in RAM or on disk)
        std::vector<std::uint8_t> in_ram;       // 1 if currently resident in RAM
        std::vector<std::uint8_t> in_fifo;             // P2-5: 1 if currently enqueued in resident_fifo_
        std::vector<std::uint8_t> disk_committed_once; // Opt 1a/1b: 1 once first evicted to disk (distinguishes reuse)
        std::vector<std::uint64_t> disk_handle;        // >0 if submitted/committed in KvSpillArena
        std::vector<std::uint64_t> slot_gen;           // Opt 1b: monotonic generation counter per slot (guards reuse)

        // Optional Stage 2A Host F16 Warm LRU storage (per-layer fallback when layer geometries differ)
        mutable std::shared_mutex warm_mu;
        mutable SharedWarmLru warm_lru;
        mutable std::vector<std::uint16_t> warm_k_f16; // [W * page_tokens * n_embd_k_gqa]
        mutable std::vector<std::uint16_t> warm_v_f16; // [W * page_tokens * n_embd_v_gqa]
    };

private:
    struct PendingAsyncSpill {
        std::int32_t  il = 0;
        std::uint32_t slot = 0;
        std::uint64_t handle = 0;
        std::uint64_t gen = 0;
        std::uint64_t blob_bytes = 0;
    };

    bool load_slot_encoded_offlock(LayerStore & ls,
                                   std::uint32_t slot,
                                   bool need_v,
                                   std::vector<std::uint8_t> & scratch_k,
                                   std::vector<std::uint8_t> & scratch_v,
                                   KvSegmentedRecord & disk_rec,
                                   const std::uint8_t *& out_k_ptr,
                                   const std::uint8_t *& out_v_ptr,
                                   bool & out_invalid) const;
    bool ensure_slot_in_ram_locked(LayerStore & ls, std::uint32_t slot, bool * was_reloaded_out = nullptr) const;
    void release_over_cap_reload_locked(LayerStore & ls, std::uint32_t slot, bool was_reloaded) const;
    void evict_to_disk_down_to_locked(std::uint64_t target_cap_bytes,
                                      std::int32_t protect_il,
                                      std::uint32_t protect_slot) const;
    void evict_to_disk_if_needed_locked(std::int32_t protect_il, std::uint32_t protect_slot) const;
    bool ensure_ram_headroom_for_store_locked(std::uint64_t additional_bytes,
                                              std::int32_t protect_il,
                                              std::uint32_t protect_slot) const;
    bool commit_spill_through_locked(LayerStore & ls,
                                     std::int32_t il,
                                     std::uint32_t cold_slot,
                                     const std::uint8_t * new_k_ptr,
                                     std::size_t new_k_len,
                                     const std::uint8_t * new_v_ptr,
                                     std::size_t new_v_len);
    void enqueue_fifo_if_spilling_locked(LayerStore & ls, std::uint32_t slot) const;
    void reap_committed_async_locked() const;
    std::uint64_t effective_staging_cap_locked() const noexcept;
    void proactive_async_spill_locked(std::int32_t protect_il, std::uint32_t protect_slot) const;

    KvB3ColdDtype cold_dtype_ = KvB3ColdDtype::q3_ppr;
    std::uint32_t page_tokens_ = 64;
    std::uint32_t total_pages_ = 0;
    std::uint8_t  k_bits_ = 3;
    std::uint8_t  v_bits_ = 3;

    mutable std::shared_mutex mu_;
    std::unordered_map<std::int32_t, std::unique_ptr<LayerStore>> layers_;
    std::unordered_map<std::int32_t, std::unique_ptr<LayerGatherCtx>> gather_ctxs_;
    mutable std::atomic<std::uint64_t> decoded_rows_total_{0};

    // Optional bounded-RAM disk spill state (zero overhead when spill_enabled_ == false)
    std::atomic<bool> spill_enabled_{false};
    std::shared_ptr<KvSpillArena> spill_arena_;
    std::uint64_t ram_cap_bytes_ = 0;
    std::uint64_t staging_cap_bytes_ = 0; // 0 => auto min(ram_cap_bytes_ / 4, 8 MiB)
    mutable std::uint64_t resident_ram_bytes_ = 0;
    mutable std::uint64_t async_inflight_bytes_ = 0;
    mutable std::deque<std::pair<std::int32_t, std::uint32_t>> resident_fifo_;
    mutable std::deque<PendingAsyncSpill> pending_async_spills_;
    mutable std::atomic<std::uint64_t> disk_spilled_pages_{0};
    mutable std::atomic<std::uint64_t> disk_reloads_total_{0};
    mutable std::atomic<std::uint64_t> disk_copy_reused_evictions_{0};
    mutable std::atomic<std::uint64_t> serialized_bytes_total_{0};
    mutable std::atomic<std::uint64_t> async_writebacks_submitted_{0};
    mutable std::atomic<std::uint64_t> async_evictions_zero_wait_{0};
    mutable std::atomic<std::uint64_t> sync_evict_flushes_{0};
    mutable std::atomic<std::uint64_t> reload_transient_drops_{0};
    mutable std::uint64_t peak_reload_workspace_bytes_ = 0;
    mutable double evict_sync_wait_ms_ = 0.0;

    static constexpr std::uint64_t make_shared_warm_key(std::int32_t il, std::uint32_t cold_slot) noexcept {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(il)) << 32) |
               static_cast<std::uint64_t>(cold_slot);
    }

    void rebuild_host_warm_locked();
    void invalidate_host_warm_slot_locked(LayerStore & ls, std::uint32_t cold_slot);

    // Route 2 Stage 2A opt-in Host Warm LRU config & counters
    std::uint32_t host_warm_pages_ = 0;
    std::atomic<bool> host_warm_enabled_{false};
    std::atomic<bool> shared_warm_active_{false};
    mutable std::shared_mutex shared_warm_mu_;
    mutable SharedWarmLru shared_warm_lru_;
    std::uint32_t shared_warm_embd_k_ = 0;
    std::uint32_t shared_warm_embd_v_ = 0;
    mutable std::vector<std::uint16_t> shared_warm_k_f16_;
    mutable std::vector<std::uint16_t> shared_warm_v_f16_;
    mutable std::atomic<std::uint64_t> warm_hits_total_{0};
    mutable std::atomic<std::uint64_t> warm_misses_total_{0};
    mutable std::atomic<std::uint64_t> warm_prefill_warmups_{0};
    mutable std::atomic<std::uint64_t> decode_io_errors_{0};
};

} // namespace ppr
