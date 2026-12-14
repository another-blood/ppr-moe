#pragma once

#include "ppr/kv_paged_pool.hpp"
#include "ppr/kv_spill_arena.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ppr {

// Deterministic identity key for a sealed KV page residing across Host HS <-> Disk pinned_live Arena (§4.2.4).
struct KvPageSwapKey {
    std::int32_t  seq_id = 0;
    std::uint32_t logical_page_idx = 0;
    std::int32_t  phys_layer = 0;
    std::uint64_t slot_epoch = 0;
    std::uint32_t repr_version = 1;

    bool operator==(const KvPageSwapKey & o) const noexcept {
        return seq_id == o.seq_id &&
               logical_page_idx == o.logical_page_idx &&
               phys_layer == o.phys_layer &&
               slot_epoch == o.slot_epoch &&
               repr_version == o.repr_version;
    }
};

struct KvPageSwapKeyHash {
    std::size_t operator()(const KvPageSwapKey & k) const noexcept {
        std::size_t h = std::hash<std::int32_t>{}(k.seq_id);
        h ^= std::hash<std::uint32_t>{}(k.logical_page_idx) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<std::int32_t>{}(k.phys_layer) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<std::uint64_t>{}(k.slot_epoch) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<std::uint32_t>{}(k.repr_version) + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

struct KvPageSwapConfig {
    // Host HS RAM budget for offloaded sealed KV pages (bytes).
    std::uint64_t host_hs_budget_bytes = 256ULL << 20;
    // Fraction of host_hs_budget_bytes allocated to 2Q probation queue A1_in (default 25%).
    double a1_in_ratio = 0.25;
    // Maximum ghost entries retained in 2Q A1_out history.
    std::size_t a1_out_max_entries = 4096;

    // Deterministic zero-training prefetch settings (§4.2.4)
    bool prefetch_enabled = true;
    std::uint64_t max_prefetch_inflight_bytes = 32ULL << 20;
    std::uint32_t max_prefetch_concurrency = 2;
    std::uint32_t circuit_eval_window = 16;
    double circuit_min_hit_rate = 0.25;
    double circuit_max_waste_ratio = 0.75;

    // Compatible non-SWA, non-recurrent attention layer indices (in execution order) for cross-layer prefetch.
    // SWA, recurrent, and different KV source layers MUST be omitted here (§4.2.4).
    std::vector<std::int32_t> compatible_attn_layers;

    // Optional P0 MoE I/O probe: background prefetch yields while P0 MoE disk reads are active.
    std::shared_ptr<P0IoProbe> p0_io_probe;
};

struct KvPageSwapStats {
    std::uint64_t host_hs_budget_bytes = 0;
    std::uint64_t host_hs_used_bytes = 0;
    std::uint64_t hs_pages_a1_in = 0;
    std::uint64_t hs_pages_am = 0;
    std::uint64_t ghost_pages_a1_out = 0;
    std::uint64_t disk_pinned_pages = 0;

    std::uint64_t hs_hits = 0;
    std::uint64_t hs_promotions_a1_to_am = 0;
    std::uint64_t disk_swaps_out = 0;
    std::uint64_t disk_swaps_in = 0;
    std::uint64_t swap_out_refusals = 0;
    std::uint64_t disk_corrupt_failures = 0;

    std::uint64_t prefetch_enqueued = 0;
    std::uint64_t prefetch_completed = 0;
    std::uint64_t prefetch_hits = 0;
    std::uint64_t prefetch_wasted = 0;
    std::uint64_t prefetch_blocked_eviction = 0;
    std::uint64_t prefetch_blocked_p0 = 0;
    std::uint64_t prefetch_skipped_incompat = 0;
    bool          prefetch_circuit_open = false;
};

// Application-layer 2Q Large-Page Swap Engine (Host HS <-> Disk KvSpillArena pinned_live)
// with deterministic cross-layer + margin prefetch and automatic circuit breaker (§4.2.4).
//
// Invariants:
// 1. When Host HS fits all pages (or arena == nullptr), produces 0 disk writes and 0 disk reads.
// 2. Sole live pages use EvictionClass::pinned_live: Host copy is NEVER freed until committed to disk!
// 3. Margin/cross-layer prefetch NEVER evicts hot pages (blocked whenever host_hs_used + page > budget).
// 4. Corrupt disk pages fail closed (never returns unverified bytes).
class KvPageSwapEngine {
public:
    KvPageSwapEngine(KvPageSwapConfig cfg, std::shared_ptr<KvSpillArena> arena = nullptr);
    ~KvPageSwapEngine();

    KvPageSwapEngine(const KvPageSwapEngine &) = delete;
    KvPageSwapEngine & operator=(const KvPageSwapEngine &) = delete;

    // Admits a sealed KV page payload (K+V bytes) into Host HS (A1_in, or A_m if present in A1_out ghost).
    // If over host_hs_budget_bytes, swaps out cold victims to disk via pinned_live (commit-before-release).
    // Returns false (fail-closed, zero data loss) if Host HS is full and no victim can be safely committed to disk.
    bool put_sealed_page(const KvPageSwapKey & key, std::vector<std::uint8_t> && payload);

    // Demand-fetches a page's K+V payload (highest priority).
    // - Host HS hit: promotes A1_in -> A_m (or MRU in A_m), returns true with 0 disk I/O.
    // - Disk hit: restores via KvSpillArena with full SHA-256 verification and re-admits into Host HS.
    // Also triggers deterministic cross-layer same-position prefetch for the next compatible attention layer
    // (if prefetch is enabled and circuit breaker is closed).
    bool fetch_page(const KvPageSwapKey & key, std::vector<std::uint8_t> & out_payload);

    // Enqueues idle margin prefetch (e.g. Top-K+1..K+4 pages on disk) strictly with ZERO hot-page eviction.
    void enqueue_margin_prefetch(const std::vector<KvPageSwapKey> & margin_keys);

    // Pins / unpins a page against eviction while GPU/Scratch transfer is in-flight.
    bool acquire_in_flight(const KvPageSwapKey & key);
    void release_in_flight(const KvPageSwapKey & key);

    // Erases a single page or all pages of a sequence (releases Host HS + unpins disk arena entry).
    bool erase_page(const KvPageSwapKey & key);
    void erase_sequence(std::int32_t seq_id);
    void clear();

    // Blocks until currently queued background prefetches finish (useful for deterministic teardown/tests).
    void drain_prefetch();
    void stop_and_join() noexcept;

    KvPageTier page_tier(const KvPageSwapKey & key) const noexcept;
    KvPageSwapStats stats() const noexcept;
    // Test / fault-injection helper: returns KvSpillArena entry_id (0 if not on disk).
    std::uint64_t debug_arena_entry_id(const KvPageSwapKey & key) const noexcept;

private:
    enum class QueueKind : std::uint8_t {
        none = 0,
        a1_in = 1,
        a_m = 2,
    };

    struct PageRec {
        KvPageSwapKey key;
        KvPageTier tier = KvPageTier::host_hs;
        QueueKind queue = QueueKind::none;
        std::list<KvPageSwapKey>::iterator q_it;
        std::uint64_t bytes = 0;
        std::vector<std::uint8_t> hs_payload;
        std::uint64_t arena_entry_id = 0; // non-zero once committed to KvSpillArena (pinned_live)
        std::uint32_t in_flight_refs = 0;
        bool prefetched_unused = false;
    };

    bool make_room_for_locked(std::unique_lock<std::mutex> & lk,
                              std::uint64_t need_bytes,
                              const KvPageSwapKey * protect_key);
    void remove_from_queue_locked(PageRec & rec);
    void push_a1_in_locked(PageRec & rec);
    void push_am_mru_locked(PageRec & rec);
    void record_a1_out_ghost_locked(const KvPageSwapKey & key);
    bool consume_a1_out_ghost_locked(const KvPageSwapKey & key);
    void maybe_trip_circuit_breaker_locked();
    std::optional<std::int32_t> next_compatible_layer_locked(std::int32_t phys_layer) const;
    void enqueue_prefetch_locked(const KvPageSwapKey & key);
    void prefetch_loop();

    KvPageSwapConfig cfg_;
    std::shared_ptr<KvSpillArena> arena_;
    std::unordered_map<std::int32_t, std::int32_t> next_compat_layer_;
    std::unordered_set<std::int32_t> compat_layer_set_;

    mutable std::mutex mu_;
    std::condition_variable pf_cv_;
    std::condition_variable pf_drain_cv_;
    bool stop_ = false;
    bool stopped_ = false;
    bool pf_busy_ = false;

    std::unordered_map<KvPageSwapKey, std::unique_ptr<PageRec>, KvPageSwapKeyHash> pages_;
    std::list<KvPageSwapKey> a1_in_;   // front = newest, back = oldest (FIFO victim)
    std::list<KvPageSwapKey> a_m_;     // front = MRU, back = LRU victim
    std::uint64_t a1_in_bytes_ = 0;
    std::uint64_t a_m_bytes_ = 0;

    std::list<KvPageSwapKey> a1_out_order_;
    std::unordered_map<KvPageSwapKey, std::list<KvPageSwapKey>::iterator, KvPageSwapKeyHash> a1_out_map_;

    struct PrefetchJob {
        KvPageSwapKey key;
        std::uint64_t bytes = 0;
    };
    std::list<PrefetchJob> pf_queue_;
    std::unordered_set<KvPageSwapKey, KvPageSwapKeyHash> pf_queued_set_;
    std::uint64_t pf_inflight_bytes_ = 0;

    KvPageSwapStats stats_{};
    std::thread pf_thread_;
};

} // namespace ppr
