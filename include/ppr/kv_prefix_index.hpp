#pragma once

#include "ppr/kv_spill_arena.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace ppr {

enum class KvTier : std::uint8_t {
    ram = 0,
    arena_staged = 1,
    arena_in_flight = 2,
    arena_disk = 3,
};

// Hard compatibility key enforcing model/draft/dtype/RoPE/LoRA/multimodal and exact vs approx_b2 isolation.
struct KvCompatKey {
    std::string model_fingerprint;
    std::string kv_dtype_sig;
    std::string rope_sig;
    std::string lora_key;
    bool has_draft = false;
    bool has_mtmd = false;
    KvNamespace kv_namespace = KvNamespace::exact;

    bool operator==(const KvCompatKey & o) const noexcept {
        return kv_namespace == o.kv_namespace &&
               has_draft == o.has_draft &&
               has_mtmd == o.has_mtmd &&
               model_fingerprint == o.model_fingerprint &&
               kv_dtype_sig == o.kv_dtype_sig &&
               rope_sig == o.rope_sig &&
               lora_key == o.lora_key;
    }

    // Compact canonical serialization used as compat_key inside KvSpillArena.
    std::string canonical_string() const;
};

struct KvIndexEntry {
    std::uint64_t index_id = 0;
    std::uint64_t backend_handle = 0; // Caller RAM id or KvSpillArena entry_id
    KvTier tier = KvTier::ram;
    std::vector<std::int32_t> token_ids;
    std::vector<std::int64_t> checkpoint_n_tokens; // For get_reuse() recoverability check
    KvCompatKey compat;
};

struct KvIndexMatch {
    std::uint64_t index_id = 0;
    std::uint64_t backend_handle = 0;
    KvTier tier = KvTier::ram;
    int lcp_tokens = 0;
    std::size_t entry_tokens = 0;
    float f_keep = 0.0f;
    float f_sim = 0.0f;
};

// Recoverability predicate matching server_prompt::get_reuse() semantics:
// returns true if a candidate with (lcp_tokens, entry_tokens, checkpoint_n_tokens) can actually
// be rewound/reused (prevents selecting an unrecoverable long prefix on recurrent/DeltaNet models).
using KvRecoverabilityFn = std::function<bool(int lcp_tokens,
                                              std::size_t entry_tokens,
                                              const std::vector<std::int64_t> & checkpoint_n_tokens)>;

class KvPrefixIndex;

// RAII borrow-before-consume lease (fixes P1-06):
// Entry remains pinned in KvPrefixIndex while caller restores target + draft + checkpoints + spec.
// - commit_consume(): finalizes consumption (removes ephemeral entry if requested) after full restore succeeds.
// - destructor without commit: automatically rolls back pin so entry is never lost on partial failure.
class KvBorrowLease {
public:
    KvBorrowLease() = default;
    KvBorrowLease(KvPrefixIndex * owner, std::uint64_t index_id, KvIndexMatch match) noexcept;
    ~KvBorrowLease() noexcept;

    KvBorrowLease(const KvBorrowLease &) = delete;
    KvBorrowLease & operator=(const KvBorrowLease &) = delete;
    KvBorrowLease(KvBorrowLease && o) noexcept;
    KvBorrowLease & operator=(KvBorrowLease && o) noexcept;

    explicit operator bool() const noexcept { return owner_ != nullptr && index_id_ != 0; }
    const KvIndexMatch & match() const noexcept { return match_; }

    // Call ONLY after target + draft + checkpoints + spec restore ALL succeed.
    void commit_consume(bool erase_from_index = true) noexcept;
    // Explicitly release borrow without consuming (rollback on failure).
    void rollback() noexcept;

private:
    KvPrefixIndex * owner_ = nullptr;
    std::uint64_t index_id_ = 0;
    KvIndexMatch match_{};
};

// Single-layer unified prefix index across RAM / staged / in-flight / disk tiers.
class KvPrefixIndex {
public:
    KvPrefixIndex() = default;

    // Registers an entry in the unified index. Returns unique index_id (> 0).
    std::uint64_t insert(KvIndexEntry entry);

    // Updates an entry's tier & backend_handle (e.g., RAM evicted -> arena_staged -> arena_disk).
    bool update_tier(std::uint64_t index_id, KvTier new_tier, std::uint64_t new_backend_handle);

    // Erases an entry if not currently pinned; if pinned, marks deferred removal upon unpin.
    bool erase(std::uint64_t index_id);

    // Erases by (tier, backend_handle).
    bool erase_by_backend(KvTier tier, std::uint64_t backend_handle);

    // Single global best-LCP lookup across ALL 4 tiers with strict compatibility, namespace isolation,
    // and optional get_reuse() recoverability predicate.
    std::optional<KvIndexMatch> find_best(const std::vector<std::int32_t> & query_tokens,
                                          const KvCompatKey & query_compat,
                                          float base_f_keep,
                                          float base_f_sim,
                                          const KvRecoverabilityFn & recover_ok = nullptr) const;

    // Atomically finds the best candidate AND pins a borrow-before-consume lease!
    KvBorrowLease pin_best(const std::vector<std::int32_t> & query_tokens,
                           const KvCompatKey & query_compat,
                           float base_f_keep,
                           float base_f_sim,
                           const KvRecoverabilityFn & recover_ok = nullptr);

    // Pins a specific index_id for borrow-before-consume.
    KvBorrowLease pin_read(std::uint64_t index_id);

    std::size_t size() const noexcept;
    bool is_pinned(std::uint64_t index_id) const noexcept;
    void clear() noexcept;

private:
    friend class KvBorrowLease;

    struct Slot {
        KvIndexEntry meta;
        std::uint32_t pin_count = 0;
        bool deferred_erase = false;
    };

    void release_borrow(std::uint64_t index_id, bool erase_entry) noexcept;

    mutable std::mutex mu_;
    std::uint64_t next_id_ = 1;
    std::unordered_map<std::uint64_t, Slot> slots_;
};

} // namespace ppr
