#pragma once

#include "ppr/runtime_config.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ppr {

// Hard namespace isolation between exact prefix states and approximate (B2 sparse) states.
enum class KvNamespace : std::uint8_t {
    exact = 0,
    approx_b2 = 1,
};

// Dual eviction semantics shared by Granularity A (ephemeral prompt cache) and
// Granularity B2 (sole live KV page that MUST NOT be dropped before committed to disk).
enum class EvictionClass : std::uint8_t {
    ephemeral_cache = 0,
    pinned_live = 1,
};

// Strict 4-state lifecycle for every arena entry (no in-flight lookup blackout window).
enum class KvEntryState : std::uint8_t {
    staged = 0,
    in_flight = 1,
    committed = 2,
    invalid = 3,
};

struct SlotExtent {
    std::uint32_t start_slot = 0;
    std::uint32_t count = 0;
};

// Move-only checkpoint segment (eliminates 2-3x redundant memory copies).
struct KvSegmentedCheckpoint {
    std::int64_t n_tokens = 0;
    std::int32_t pos_min = 0;
    std::int32_t pos_max = 0;
    std::vector<std::uint8_t> data_tgt;
    std::vector<std::uint8_t> data_dft;
    std::vector<std::uint8_t> data_spec;

    KvSegmentedCheckpoint() = default;
    KvSegmentedCheckpoint(const KvSegmentedCheckpoint &) = delete;
    KvSegmentedCheckpoint & operator=(const KvSegmentedCheckpoint &) = delete;
    KvSegmentedCheckpoint(KvSegmentedCheckpoint &&) noexcept = default;
    KvSegmentedCheckpoint & operator=(KvSegmentedCheckpoint &&) noexcept = default;

    KvSegmentedCheckpoint clone() const;
    std::size_t serialized_bytes() const noexcept;
    std::size_t ram_footprint_bytes() const noexcept;
};

// Move-only segmented KV snapshot/page record (zero-copy move into staged + scatter-gather pwritev).
struct KvSegmentedRecord {
    std::vector<std::int32_t> token_ids;
    std::vector<std::uint8_t> tokens_meta;
    std::string lora_key;
    std::string compat_key;
    KvNamespace kv_namespace = KvNamespace::exact;
    EvictionClass eviction_class = EvictionClass::ephemeral_cache;
    std::vector<std::uint8_t> main_data;
    std::vector<std::uint8_t> drft_data;
    std::vector<KvSegmentedCheckpoint> checkpoints;

    KvSegmentedRecord() = default;
    KvSegmentedRecord(const KvSegmentedRecord &) = delete;
    KvSegmentedRecord & operator=(const KvSegmentedRecord &) = delete;
    KvSegmentedRecord(KvSegmentedRecord &&) noexcept = default;
    KvSegmentedRecord & operator=(KvSegmentedRecord &&) noexcept = default;

    KvSegmentedRecord clone() const;
    std::size_t payload_bytes() const noexcept;
    std::size_t ram_footprint_bytes() const noexcept;
};

// Lifecycle-decoupled P0 MoE I/O activity probe.
// Caller invokes detach() BEFORE releasing llama_context; detach() synchronizes with any
// concurrent is_busy() call so the callback can never execute after detach() returns.
class P0IoProbe {
public:
    explicit P0IoProbe(std::function<bool()> fn);

    bool is_busy() noexcept;
    void detach() noexcept;
    bool is_alive() const noexcept;

private:
    mutable std::mutex mu_;
    bool alive_ = true;
    std::function<bool()> fn_;
};

// Ordered coalescing extent allocator for fixed-size arena block slots.
// - Multi-slot allocations (Granularity A): contiguous-run first (best-fit single extent,
//   falling back to largest runs) to preserve sequential large-batch pwritev and prevent fragmentation.
// - Single-slot allocations (Granularity B2): pops 1 slot from smallest/tail extent in O(1).
class ArenaExtentAllocator {
public:
    ArenaExtentAllocator(std::uint32_t total_slots, std::uint64_t slot_size_bytes);

    bool allocate(std::uint32_t need_slots, std::vector<SlotExtent> & out, std::uint64_t & out_epoch);
    void release(const std::vector<SlotExtent> & extents);

    std::uint32_t total_slots() const noexcept { return total_slots_; }
    std::uint32_t free_slots() const noexcept { return free_slots_; }
    std::uint32_t used_slots() const noexcept { return total_slots_ - free_slots_; }
    std::uint64_t slot_size_bytes() const noexcept { return slot_size_bytes_; }
    std::size_t free_extent_count() const noexcept { return free_extents_.size(); }

private:
    std::uint32_t total_slots_ = 0;
    std::uint32_t free_slots_ = 0;
    std::uint64_t slot_size_bytes_ = 256ULL << 10;
    std::uint64_t next_epoch_ = 1;
    std::map<std::uint32_t, std::uint32_t> free_extents_; // start_slot -> count
};

struct KvSpillArenaConfig {
    // Empty = disk spill disabled (default RAM-only offload, 0 disk I/O).
    std::string disk_dir;
    std::string model_fingerprint;
    std::uint64_t disk_budget_bytes = 4ULL << 30;
    std::uint64_t slot_size_bytes = 256ULL << 10; // 256 KiB fixed block slots (power of 2 >= 4 KiB)
    std::uint64_t coalesce_bytes = 64ULL << 20;
    std::uint64_t max_staged_bytes = 512ULL << 20;
    std::size_t min_tokens = 256;
    bool flush_on_exit = false;
    bool cleanup_stale_arenas = true;
    // Safe lifecycle-decoupled P0 MoE I/O probe (optional).
    std::shared_ptr<P0IoProbe> p0_io_probe;

    // Bounded single background write batch & per-physical-device shared in-flight cap.
    // p0_device_ref_path (optional model file path): if non-empty, resolves physical disk identity
    // to distinguish same-disk (shared queue + yield to P0) vs split-disk (independent full quota).
    std::string p0_device_ref_path;
    std::uint64_t max_batch_bytes = 16ULL << 20;           // 16 MiB cap per background pwritev batch (0 = unlimited)
    std::uint64_t max_device_inflight_bytes = 32ULL << 20; // 32 MiB shared in-flight cap per physical disk (0 = unlimited)
    bool share_device_budget = true;
    // Time-bounded recovery probe interval after write_fault_halted_ (default 2s; 0 = disable).
    // Prevents permanent lockout if the very first spill fails with ENOSPC (0 committed pages on disk)
    // while keeping worst-case retry rate strictly bounded to <= 1 probe per interval.
    std::uint64_t fault_recovery_probe_ms = 2000;
    // Optional 4 KiB-aligned O_DIRECT mode for cold KV arena I/O.
    // Prevents OS page-cache pollution during sustained cold KV spilling/reloading.
    // Automatically falls back to buffered I/O + POSIX_FADV_DONTNEED if the target FS lacks O_DIRECT.
    bool direct_io = false;
};

// Resolves a filesystem path to its underlying physical block-device identifier (e.g. "nvme2n1", "nvme0n1",
// or "dev:<major>:<minor>" on virtual filesystems / non-Linux).
std::string resolve_physical_disk_id(const std::string & path);

// Parses PPR_KV_SPILL_DIRECT_IO env var ("1"/"on"/"true"/"auto" -> true, "0"/"off"/"false" -> false).
bool parse_kv_spill_direct_io_env(bool default_val = false) noexcept;

// Builds optional KvSpillArenaConfig from single-source ResolvedRuntimeConfig.
// Returns std::nullopt when kv_disk_dir is empty (default RAM-only, 0 disk I/O).
// Optional budget_override_bytes lets callers partition the total disk budget across multiple arenas.
std::optional<KvSpillArenaConfig> build_kv_spill_arena_config(const ResolvedRuntimeConfig & rt,
                                                              std::string model_fingerprint,
                                                              std::uint64_t budget_override_bytes = 0);

struct KvSpillArenaStats {
    bool enabled = false;
    std::uint64_t entries_submitted = 0;
    std::uint64_t entries_deduplicated = 0;
    std::uint64_t entries_absorbed_in_place = 0;
    std::uint64_t entries_dropped_small = 0;
    std::uint64_t entries_dropped_oversize = 0;
    std::uint64_t entries_dropped_pressure = 0;
    std::uint64_t staged_ram_hits = 0;
    std::uint64_t in_flight_ram_hits = 0;
    std::uint64_t disk_hits = 0;
    std::uint64_t batches_flushed = 0;
    std::uint64_t entries_written = 0;
    std::uint64_t write_syscalls = 0;
    std::uint64_t bytes_written = 0;
    std::uint64_t bytes_read = 0;
    std::uint64_t p0_yields = 0;
    std::uint64_t read_priority_yields = 0;
    std::uint64_t read_wakeups = 0;             // Writer woken immediately upon read completion
    std::uint64_t starvation_guard_grants = 0;  // Urgent RAM-release writeback granted under sustained reads
    double        max_staged_wait_ms = 0.0;     // Max observed wait time of oldest staged entry before write
    std::string   physical_device_id;           // Resolved physical block device id
    bool          same_disk_as_p0 = true;       // True if arena shares physical disk with P0 model (or unknown)
    std::uint64_t batch_cap_splits = 0;         // Times staged_queue was split to honor max_batch_bytes
    std::uint64_t device_budget_waits = 0;      // Times writer waited on shared per-device in-flight cap
    std::uint64_t entries_evicted = 0;
    std::uint64_t pinned_evict_refusals = 0;
    std::uint64_t corrupt_entries_pruned = 0;
    std::uint64_t checksum_errors = 0;
    std::uint64_t io_errors = 0;
    int           last_write_errno = 0;         // Last errno observed from pwritev writeback failure
    std::uint64_t write_retry_backoffs = 0;     // Transient write failures backed off before retry
    bool          write_fault_halted = false;   // Persistent write fault halted background retry loop
    bool          direct_io_active = false;     // True when arena fd uses 4K-aligned O_DIRECT
    std::size_t   direct_io_align_bytes = 4096; // Probed O_DIRECT alignment granularity
    std::uint64_t live_direct_bounce_bytes = 0; // Reserved O_DIRECT write bounce cap counted against staging budget

    // Live full-scope RAM accounting (staged + in_flight + readback + index)
    std::uint64_t live_staged_bytes = 0;
    std::uint64_t live_in_flight_bytes = 0;
    std::uint64_t live_readback_bytes = 0;
    std::uint64_t live_index_bytes = 0;

    std::size_t live_entries = 0;
    std::uint32_t total_slots = 0;
    std::uint32_t used_slots = 0;
    std::size_t free_extent_count = 0;
};

struct KvArenaMatch {
    std::uint64_t entry_id = 0;
    int lcp_tokens = 0;
    KvEntryState state = KvEntryState::invalid;
    std::size_t total_tokens = 0;
};

// Unified A/B Fixed-Extent Slot Virtual Image Engine.
// Supports zero-copy move-only segmented buffers, 4-state machine, dual eviction semantics,
// contiguous-run scatter-gather pwritev, instant corrupt-entry pruning, and 3-tier I/O priority.
class KvSpillArena {
public:
    explicit KvSpillArena(KvSpillArenaConfig cfg);
    ~KvSpillArena();

    KvSpillArena(const KvSpillArena &) = delete;
    KvSpillArena & operator=(const KvSpillArena &) = delete;

    bool enabled() const noexcept { return enabled_; }
    bool direct_io_active() const noexcept { return direct_io_active_; }
    std::uint64_t direct_write_chunk_cap_bytes() const noexcept { return direct_write_chunk_cap_bytes_; }
    const std::string & arena_file_path() const noexcept { return arena_path_; }
    const std::string & physical_device_id() const noexcept { return physical_device_id_; }
    bool same_disk_as_p0() const noexcept { return same_disk_as_p0_; }

    // Submits a move-only segmented KV record (0 copy!).
    // Returns entry_id (> 0) if accepted/deduplicated, or 0 if skipped/dropped.
    std::uint64_t submit(KvSegmentedRecord && record);

    // Zero-disk-I/O metadata LCP lookup across staged + in_flight + committed entries.
    // Strictly enforces namespace (exact vs approx_b2), lora_key, and compat_key isolation.
    std::optional<KvArenaMatch> find_best_lcp(const std::vector<std::int32_t> & query_tokens,
                                              KvNamespace kv_namespace,
                                              const std::string & lora_key,
                                              const std::string & compat_key = "",
                                              int min_lcp = 1) const;

    // Server-compatible similarity filter (f_keep >= 0.25 && f_keep > base_f_keep && f_sim > base_f_sim).
    std::optional<KvArenaMatch> find_better(const std::vector<std::int32_t> & query_tokens,
                                            KvNamespace kv_namespace,
                                            const std::string & lora_key,
                                            const std::string & compat_key,
                                            float base_f_keep,
                                            float base_f_sim) const;

    std::string summary_line() const;

    // Restores an entry by entry_id (highest I/O priority; never blocked by in-flight writes).
    // - staged hit: cancels disk write (if consume_ephemeral) and moves record out (0 copy, 0 disk I/O).
    // - in_flight hit: reads directly from RAM (0 disk read, 0 blackout window).
    // - committed hit: pread across extents + full SHA-256 verification; corrupt entries pruned immediately!
    bool restore(std::uint64_t entry_id,
                 KvSegmentedRecord & out_record,
                 bool * from_ram_out = nullptr,
                 bool consume_ephemeral = true);

    // Explicit release of a pinned_live entry once caller no longer needs it (e.g. sequence closed).
    bool unpin_and_erase(std::uint64_t entry_id);

    // Synchronously flushes all currently staged entries to disk.
    void flush_sync();

    // Returns true iff entry_id is currently in KvEntryState::committed on disk.
    // Used by KvPageSwapEngine to strictly enforce pinned_live commit-before-release even on ENOSPC.
    bool is_committed(std::uint64_t entry_id) const noexcept;

    // Idempotent deterministic teardown: detaches P0IoProbe, stops & joins writer thread,
    // and unlinks arena file. MUST be called BEFORE freeing llama_context.
    void stop_and_join() noexcept;

    KvSpillArenaStats stats() const;

    // Test / fault-injection helper: returns byte offsets of committed extents for an entry.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> debug_entry_byte_ranges(std::uint64_t entry_id) const;

    // Test / fault-injection helper: forces the next `remaining_faults` background writeback runs
    // to fail with `err_no` (optionally performing a partial/short write first). Pass err_no == 0 to clear.
    void set_test_write_fault(int err_no, bool simulate_short_write = false, std::uint32_t remaining_faults = 1u) noexcept;

private:
    using HashKey = std::array<std::uint8_t, 32>;
    struct HashKeyHash {
        std::size_t operator()(const HashKey & k) const noexcept;
    };

    struct Entry {
        std::uint64_t id = 0;
        HashKey content_hash{};
        std::vector<std::int32_t> token_ids;
        std::string lora_key;
        std::string compat_key;
        KvNamespace kv_namespace = KvNamespace::exact;
        EvictionClass eviction_class = EvictionClass::ephemeral_cache;
        KvEntryState state = KvEntryState::staged;

        std::uint64_t ram_bytes = 0;
        std::uint64_t index_bytes = 0;
        std::int64_t  staged_since_ns = 0;
        std::shared_ptr<KvSegmentedRecord> ram_payload; // present in staged & in_flight

        // Disk placement (present in in_flight & committed)
        std::uint64_t slot_epoch = 0;
        std::uint64_t payload_bytes = 0;
        std::uint64_t disk_total_bytes = 0;
        std::vector<SlotExtent> extents;
        std::uint32_t in_flight_refs = 0;
        bool deferred_free_extents = false;

        std::list<std::uint64_t>::iterator lru_it;
        bool in_lru = false;
    };

    static HashKey compute_content_hash(const std::string & model_fp,
                                        KvNamespace kv_namespace,
                                        const std::string & lora_key,
                                        const std::string & compat_key,
                                        const std::vector<std::int32_t> & token_ids);

    void cleanup_stale_arena_files_locked();
    void writer_loop();
    bool evict_ephemeral_for_slots_locked(std::uint32_t need_slots);
    void remove_entry_locked(Entry & e, bool free_disk_now);
    void release_extents_if_idle_locked(Entry & e, bool allow_clear_disk_full = true);

    KvSpillArenaConfig cfg_;
    bool enabled_ = false;
    bool direct_io_active_ = false;
    std::size_t direct_io_align_bytes_ = 4096;
    std::uint64_t direct_write_chunk_cap_bytes_ = 0;
    int fd_ = -1;
    std::string arena_path_;
    std::string physical_device_id_;
    bool same_disk_as_p0_ = true;
    std::unique_ptr<ArenaExtentAllocator> allocator_;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable flush_done_cv_;
    bool stop_ = false;
    std::atomic<bool> stop_atomic_{false};
    bool stopped_ = false;
    bool flush_requested_ = false;
    bool writer_busy_ = false;
    bool pinned_disk_full_ = false;
    bool write_fault_halted_ = false;
    std::uint32_t consecutive_write_failures_ = 0;
    std::chrono::steady_clock::time_point next_write_retry_at_{};
    std::chrono::steady_clock::time_point next_fault_probe_at_{};
    std::atomic<std::uint32_t> active_reads_{0};
    std::atomic<bool> writer_waiting_for_read_{false};

    std::uint64_t next_id_ = 1;
    std::unordered_map<std::uint64_t, std::unique_ptr<Entry>> entries_;
    std::unordered_map<HashKey, std::uint64_t, HashKeyHash> hash_to_id_;
    std::list<std::uint64_t> staged_queue_;
    std::list<std::uint64_t> lru_order_; // front = MRU, back = LRU (committed entries)

    KvSpillArenaStats stats_{};
    int test_write_fault_errno_ = 0;
    bool test_write_fault_short_write_ = false;
    std::uint32_t test_write_fault_remaining_ = 0;
    std::thread writer_thread_;
};

// ============================================================================
// Coalesced Atomic File Writer (shared by state_seq_save_file & SLOT_SAVE)
// ============================================================================

struct WriteSpan {
    const void * data = nullptr;
    std::size_t size = 0;
};

bool atomic_write_file_coalesced(const std::string & filepath,
                                 const std::vector<WriteSpan> & spans,
                                 std::size_t * bytes_written_out = nullptr,
                                 std::size_t * syscalls_out = nullptr,
                                 std::string * error_out = nullptr,
                                 bool fsync_durable = false);

// Single-open immutable snapshot file reader (prevents cross-version restore tearing
// when a concurrent atomic rename replaces filepath between multiple opens).
bool read_file_snapshot_single_open(const std::string & filepath,
                                    std::vector<std::uint8_t> & out_bytes,
                                    std::string * error_out = nullptr);

} // namespace ppr
