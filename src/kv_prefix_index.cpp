#include "ppr/kv_prefix_index.hpp"

#include <algorithm>
#include <sstream>
#include <utility>

namespace ppr {
namespace {

int prefix_lcp(const std::vector<std::int32_t> & a, const std::vector<std::int32_t> & b) noexcept {
    const std::size_t n = std::min(a.size(), b.size());
    std::size_t i = 0;
    while (i < n && a[i] == b[i]) {
        ++i;
    }
    return static_cast<int>(i);
}

int tier_preference_rank(KvTier t) noexcept {
    // Lower rank is preferred on equal (f_keep, f_sim)
    switch (t) {
        case KvTier::ram: return 0;
        case KvTier::arena_staged: return 1;
        case KvTier::arena_in_flight: return 2;
        case KvTier::arena_disk: return 3;
    }
    return 4;
}

} // namespace

std::string KvCompatKey::canonical_string() const {
    std::ostringstream oss;
    oss << "ns=" << static_cast<int>(kv_namespace)
        << "|dft=" << (has_draft ? 1 : 0)
        << "|mtmd=" << (has_mtmd ? 1 : 0)
        << "|dt=" << kv_dtype_sig
        << "|rope=" << rope_sig
        << "|lora=" << lora_key;
    return oss.str();
}

KvBorrowLease::KvBorrowLease(KvPrefixIndex * owner, std::uint64_t index_id, KvIndexMatch match) noexcept
    : owner_(owner), index_id_(index_id), match_(match) {}

KvBorrowLease::~KvBorrowLease() noexcept {
    rollback();
}

KvBorrowLease::KvBorrowLease(KvBorrowLease && o) noexcept
    : owner_(o.owner_), index_id_(o.index_id_), match_(o.match_) {
    o.owner_ = nullptr;
    o.index_id_ = 0;
}

KvBorrowLease & KvBorrowLease::operator=(KvBorrowLease && o) noexcept {
    if (this != &o) {
        rollback();
        owner_ = o.owner_;
        index_id_ = o.index_id_;
        match_ = o.match_;
        o.owner_ = nullptr;
        o.index_id_ = 0;
    }
    return *this;
}

void KvBorrowLease::commit_consume(bool erase_from_index) noexcept {
    if (owner_ != nullptr && index_id_ != 0) {
        KvPrefixIndex * own = owner_;
        const std::uint64_t id = index_id_;
        owner_ = nullptr;
        index_id_ = 0;
        own->release_borrow(id, erase_from_index);
    }
}

void KvBorrowLease::rollback() noexcept {
    if (owner_ != nullptr && index_id_ != 0) {
        KvPrefixIndex * own = owner_;
        const std::uint64_t id = index_id_;
        owner_ = nullptr;
        index_id_ = 0;
        own->release_borrow(id, /*erase_entry=*/false);
    }
}

std::uint64_t KvPrefixIndex::insert(KvIndexEntry entry) {
    std::lock_guard<std::mutex> lk(mu_);
    const std::uint64_t id = next_id_++;
    entry.index_id = id;
    Slot s;
    s.meta = std::move(entry);
    slots_[id] = std::move(s);
    return id;
}

bool KvPrefixIndex::update_tier(std::uint64_t index_id, KvTier new_tier, std::uint64_t new_backend_handle) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(index_id);
    if (it == slots_.end() || it->second.deferred_erase) {
        return false;
    }
    it->second.meta.tier = new_tier;
    it->second.meta.backend_handle = new_backend_handle;
    return true;
}

bool KvPrefixIndex::erase(std::uint64_t index_id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(index_id);
    if (it == slots_.end()) {
        return false;
    }
    if (it->second.pin_count > 0) {
        it->second.deferred_erase = true;
        return true;
    }
    slots_.erase(it);
    return true;
}

bool KvPrefixIndex::erase_by_backend(KvTier tier, std::uint64_t backend_handle) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = slots_.begin(); it != slots_.end(); ++it) {
        if (it->second.meta.tier == tier && it->second.meta.backend_handle == backend_handle) {
            if (it->second.pin_count > 0) {
                it->second.deferred_erase = true;
            } else {
                slots_.erase(it);
            }
            return true;
        }
    }
    return false;
}

std::optional<KvIndexMatch> KvPrefixIndex::find_best(const std::vector<std::int32_t> & query_tokens,
                                                     const KvCompatKey & query_compat,
                                                     float base_f_keep,
                                                     float base_f_sim,
                                                     const KvRecoverabilityFn & recover_ok) const {
    if (query_tokens.empty()) {
        return std::nullopt;
    }
    std::lock_guard<std::mutex> lk(mu_);
    float best_f_keep = base_f_keep;
    float best_f_sim = base_f_sim;
    int best_rank = 99;
    std::optional<KvIndexMatch> best;

    for (const auto & kv : slots_) {
        const Slot & s = kv.second;
        if (s.deferred_erase || s.meta.token_ids.empty()) {
            continue;
        }
        if (!(s.meta.compat == query_compat)) {
            continue;
        }
        const int lcp = prefix_lcp(query_tokens, s.meta.token_ids);
        if (lcp <= 0) {
            continue;
        }
        if (recover_ok && !recover_ok(lcp, s.meta.token_ids.size(), s.meta.checkpoint_n_tokens)) {
            continue;
        }
        const float f_keep = static_cast<float>(lcp) / static_cast<float>(s.meta.token_ids.size());
        const float f_sim = static_cast<float>(lcp) / static_cast<float>(query_tokens.size());
        if (f_keep < 0.25f) {
            continue;
        }
        const int rank = tier_preference_rank(s.meta.tier);
        const bool strictly_better = (best_f_keep < f_keep && best_f_sim < f_sim);
        const bool tie_faster_tier = best.has_value() &&
                                     (f_keep == best_f_keep && f_sim == best_f_sim && rank < best_rank);
        if (strictly_better || tie_faster_tier) {
            best_f_keep = f_keep;
            best_f_sim = f_sim;
            best_rank = rank;
            best = KvIndexMatch{
                s.meta.index_id,
                s.meta.backend_handle,
                s.meta.tier,
                lcp,
                s.meta.token_ids.size(),
                f_keep,
                f_sim,
            };
        }
    }
    return best;
}

KvBorrowLease KvPrefixIndex::pin_best(const std::vector<std::int32_t> & query_tokens,
                                      const KvCompatKey & query_compat,
                                      float base_f_keep,
                                      float base_f_sim,
                                      const KvRecoverabilityFn & recover_ok) {
    if (query_tokens.empty()) {
        return {};
    }
    std::lock_guard<std::mutex> lk(mu_);
    float best_f_keep = base_f_keep;
    float best_f_sim = base_f_sim;
    int best_rank = 99;
    std::optional<KvIndexMatch> best;

    for (const auto & kv : slots_) {
        const Slot & s = kv.second;
        if (s.deferred_erase || s.meta.token_ids.empty()) continue;
        if (!(s.meta.compat == query_compat)) continue;
        const int lcp = prefix_lcp(query_tokens, s.meta.token_ids);
        if (lcp <= 0) continue;
        if (recover_ok && !recover_ok(lcp, s.meta.token_ids.size(), s.meta.checkpoint_n_tokens)) continue;
        const float f_keep = static_cast<float>(lcp) / static_cast<float>(s.meta.token_ids.size());
        const float f_sim = static_cast<float>(lcp) / static_cast<float>(query_tokens.size());
        if (f_keep < 0.25f) continue;
        const int rank = tier_preference_rank(s.meta.tier);
        const bool strictly_better = (best_f_keep < f_keep && best_f_sim < f_sim);
        const bool tie_faster_tier = best.has_value() &&
                                     (f_keep == best_f_keep && f_sim == best_f_sim && rank < best_rank);
        if (strictly_better || tie_faster_tier) {
            best_f_keep = f_keep;
            best_f_sim = f_sim;
            best_rank = rank;
            best = KvIndexMatch{
                s.meta.index_id,
                s.meta.backend_handle,
                s.meta.tier,
                lcp,
                s.meta.token_ids.size(),
                f_keep,
                f_sim,
            };
        }
    }
    if (!best.has_value()) {
        return {};
    }
    auto it = slots_.find(best->index_id);
    if (it == slots_.end()) {
        return {};
    }
    ++it->second.pin_count;
    return KvBorrowLease(this, best->index_id, *best);
}

KvBorrowLease KvPrefixIndex::pin_read(std::uint64_t index_id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(index_id);
    if (it == slots_.end() || it->second.deferred_erase) {
        return {};
    }
    ++it->second.pin_count;
    KvIndexMatch m;
    m.index_id = it->second.meta.index_id;
    m.backend_handle = it->second.meta.backend_handle;
    m.tier = it->second.meta.tier;
    m.entry_tokens = it->second.meta.token_ids.size();
    return KvBorrowLease(this, index_id, m);
}

void KvPrefixIndex::release_borrow(std::uint64_t index_id, bool erase_entry) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(index_id);
    if (it == slots_.end()) {
        return;
    }
    if (it->second.pin_count > 0) {
        --it->second.pin_count;
    }
    if (erase_entry) {
        it->second.deferred_erase = true;
    }
    if (it->second.deferred_erase && it->second.pin_count == 0) {
        slots_.erase(it);
    }
}

std::size_t KvPrefixIndex::size() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    std::size_t n = 0;
    for (const auto & kv : slots_) {
        if (!kv.second.deferred_erase) {
            ++n;
        }
    }
    return n;
}

bool KvPrefixIndex::is_pinned(std::uint64_t index_id) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(index_id);
    return it != slots_.end() && it->second.pin_count > 0;
}

void KvPrefixIndex::clear() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    slots_.clear();
}

} // namespace ppr
