#include "ppr/kv_page_swap.hpp"

#include <algorithm>
#include <cstring>

namespace ppr {

namespace {

std::string make_page_compat_key(const KvPageSwapKey & k) {
    return "b2p:" + std::to_string(k.seq_id) +
           ":p" + std::to_string(k.logical_page_idx) +
           ":l" + std::to_string(k.phys_layer) +
           ":e" + std::to_string(k.slot_epoch) +
           ":r" + std::to_string(k.repr_version);
}

} // namespace

KvPageSwapEngine::KvPageSwapEngine(KvPageSwapConfig cfg, std::shared_ptr<KvSpillArena> arena)
    : cfg_(std::move(cfg)), arena_(std::move(arena)) {
    if (cfg_.a1_in_ratio <= 0.0 || cfg_.a1_in_ratio >= 1.0) {
        cfg_.a1_in_ratio = 0.25;
    }
    stats_.host_hs_budget_bytes = cfg_.host_hs_budget_bytes;

    for (std::size_t i = 0; i < cfg_.compatible_attn_layers.size(); ++i) {
        const std::int32_t cur = cfg_.compatible_attn_layers[i];
        compat_layer_set_.insert(cur);
        if (i + 1 < cfg_.compatible_attn_layers.size()) {
            next_compat_layer_[cur] = cfg_.compatible_attn_layers[i + 1];
        }
    }

    if (cfg_.prefetch_enabled && arena_ && arena_->enabled()) {
        pf_thread_ = std::thread(&KvPageSwapEngine::prefetch_loop, this);
    }
}

KvPageSwapEngine::~KvPageSwapEngine() {
    stop_and_join();
}

void KvPageSwapEngine::stop_and_join() noexcept {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stopped_) {
            return;
        }
        stop_ = true;
        pf_queue_.clear();
        pf_queued_set_.clear();
    }
    pf_cv_.notify_all();
    if (pf_thread_.joinable()) {
        pf_thread_.join();
    }
    std::lock_guard<std::mutex> lk(mu_);
    stopped_ = true;
}

void KvPageSwapEngine::drain_prefetch() {
    std::unique_lock<std::mutex> lk(mu_);
    pf_drain_cv_.wait(lk, [&]() { return (pf_queue_.empty() && !pf_busy_) || stop_; });
}

void KvPageSwapEngine::remove_from_queue_locked(PageRec & rec) {
    if (rec.queue == QueueKind::a1_in) {
        a1_in_.erase(rec.q_it);
        a1_in_bytes_ -= rec.bytes;
        stats_.hs_pages_a1_in = a1_in_.size();
    } else if (rec.queue == QueueKind::a_m) {
        a_m_.erase(rec.q_it);
        a_m_bytes_ -= rec.bytes;
        stats_.hs_pages_am = a_m_.size();
    }
    rec.queue = QueueKind::none;
    stats_.host_hs_used_bytes = a1_in_bytes_ + a_m_bytes_;
}

void KvPageSwapEngine::push_a1_in_locked(PageRec & rec) {
    remove_from_queue_locked(rec);
    a1_in_.push_front(rec.key);
    rec.q_it = a1_in_.begin();
    rec.queue = QueueKind::a1_in;
    a1_in_bytes_ += rec.bytes;
    stats_.hs_pages_a1_in = a1_in_.size();
    stats_.host_hs_used_bytes = a1_in_bytes_ + a_m_bytes_;
}

void KvPageSwapEngine::push_am_mru_locked(PageRec & rec) {
    remove_from_queue_locked(rec);
    a_m_.push_front(rec.key);
    rec.q_it = a_m_.begin();
    rec.queue = QueueKind::a_m;
    a_m_bytes_ += rec.bytes;
    stats_.hs_pages_am = a_m_.size();
    stats_.host_hs_used_bytes = a1_in_bytes_ + a_m_bytes_;
}

void KvPageSwapEngine::record_a1_out_ghost_locked(const KvPageSwapKey & key) {
    if (cfg_.a1_out_max_entries == 0) {
        return;
    }
    auto it = a1_out_map_.find(key);
    if (it != a1_out_map_.end()) {
        a1_out_order_.erase(it->second);
        a1_out_map_.erase(it);
    }
    a1_out_order_.push_front(key);
    a1_out_map_[key] = a1_out_order_.begin();
    while (a1_out_order_.size() > cfg_.a1_out_max_entries) {
        const auto victim = a1_out_order_.back();
        a1_out_order_.pop_back();
        a1_out_map_.erase(victim);
    }
    stats_.ghost_pages_a1_out = a1_out_order_.size();
}

bool KvPageSwapEngine::consume_a1_out_ghost_locked(const KvPageSwapKey & key) {
    auto it = a1_out_map_.find(key);
    if (it == a1_out_map_.end()) {
        return false;
    }
    a1_out_order_.erase(it->second);
    a1_out_map_.erase(it);
    stats_.ghost_pages_a1_out = a1_out_order_.size();
    return true;
}

void KvPageSwapEngine::maybe_trip_circuit_breaker_locked() {
    if (stats_.prefetch_circuit_open) {
        return;
    }
    const std::uint64_t total_eval = stats_.prefetch_hits + stats_.prefetch_wasted;
    if (total_eval < cfg_.circuit_eval_window) {
        return;
    }
    const double hit_rate = static_cast<double>(stats_.prefetch_hits) / static_cast<double>(total_eval);
    const double waste_ratio = static_cast<double>(stats_.prefetch_wasted) / static_cast<double>(total_eval);
    if (hit_rate < cfg_.circuit_min_hit_rate || waste_ratio > cfg_.circuit_max_waste_ratio) {
        stats_.prefetch_circuit_open = true;
        pf_queue_.clear();
        pf_queued_set_.clear();
    }
}

bool KvPageSwapEngine::make_room_for_locked(std::unique_lock<std::mutex> & lk,
                                            std::uint64_t need_bytes,
                                            const KvPageSwapKey * protect_key) {
    if (need_bytes > cfg_.host_hs_budget_bytes) {
        stats_.swap_out_refusals += 1;
        return false;
    }

    const std::uint64_t a1_target = static_cast<std::uint64_t>(
        static_cast<double>(cfg_.host_hs_budget_bytes) * cfg_.a1_in_ratio);

    while (a1_in_bytes_ + a_m_bytes_ + need_bytes > cfg_.host_hs_budget_bytes) {
        PageRec * victim = nullptr;

        auto pick_from = [&](std::list<KvPageSwapKey> & q) -> PageRec * {
            for (auto it = q.rbegin(); it != q.rend(); ++it) {
                if (protect_key && *it == *protect_key) {
                    continue;
                }
                auto pit = pages_.find(*it);
                if (pit == pages_.end()) {
                    continue;
                }
                if (pit->second->in_flight_refs > 0) {
                    continue;
                }
                return pit->second.get();
            }
            return nullptr;
        };

        // 2Q eviction order: evict A1_in when above threshold, else A_m LRU, falling back to the other queue.
        if (a1_in_bytes_ >= a1_target) {
            victim = pick_from(a1_in_);
            if (!victim) victim = pick_from(a_m_);
        } else {
            victim = pick_from(a_m_);
            if (!victim) victim = pick_from(a1_in_);
        }

        if (!victim) {
            stats_.swap_out_refusals += 1;
            return false;
        }

        // Strict pinned_live commit-before-release invariant (§3.3.3):
        // Never release sole Host RAM copy unless KvSpillArena has committed it to disk!
        if (!arena_ || !arena_->enabled()) {
            stats_.swap_out_refusals += 1;
            return false;
        }

        const KvPageSwapKey vkey = victim->key;
        const bool was_a1_in = (victim->queue == QueueKind::a1_in);
        const bool was_unused_pf = victim->prefetched_unused;
        std::uint64_t existing_entry_id = victim->arena_entry_id;
        std::vector<std::uint8_t> payload_copy;
        if (existing_entry_id == 0) {
            payload_copy = victim->hs_payload;
        }
        // Pin victim in-flight while committing to disk outside lock
        victim->in_flight_refs += 1;
        lk.unlock();

        std::uint64_t committed_id = existing_entry_id;
        bool disk_committed = false;
        if (committed_id == 0) {
            KvSegmentedRecord rec;
            rec.token_ids = {
                vkey.seq_id,
                static_cast<std::int32_t>(vkey.logical_page_idx),
                vkey.phys_layer,
                static_cast<std::int32_t>(vkey.slot_epoch & 0x7FFFFFFFu),
            };
            rec.compat_key = make_page_compat_key(vkey);
            rec.kv_namespace = KvNamespace::approx_b2;
            rec.eviction_class = EvictionClass::pinned_live;
            rec.main_data = std::move(payload_copy);
            committed_id = arena_->submit(std::move(rec));
            if (committed_id != 0) {
                arena_->flush_sync();
                disk_committed = arena_->is_committed(committed_id);
                if (!disk_committed) {
                    // Disk full / ENOSPC / I/O error: clean up uncommitted staged entry and keep sole Host copy!
                    arena_->unpin_and_erase(committed_id);
                    committed_id = 0;
                }
            }
        } else {
            disk_committed = arena_->is_committed(committed_id);
        }

        lk.lock();
        auto vit = pages_.find(vkey);
        if (vit == pages_.end()) {
            if (committed_id != 0 && existing_entry_id == 0) {
                arena_->unpin_and_erase(committed_id);
            }
            continue;
        }
        PageRec * vrec = vit->second.get();
        if (vrec->in_flight_refs > 0) {
            vrec->in_flight_refs -= 1;
        }
        if (!disk_committed || committed_id == 0) {
            stats_.swap_out_refusals += 1;
            return false;
        }

        // Now safely committed on disk -> release Host RAM payload & update tier!
        if (vrec->arena_entry_id == 0) {
            vrec->arena_entry_id = committed_id;
            stats_.disk_pinned_pages += 1;
        }
        remove_from_queue_locked(*vrec);
        vrec->hs_payload.clear();
        vrec->hs_payload.shrink_to_fit();
        vrec->tier = KvPageTier::disk_arena;
        stats_.disk_swaps_out += 1;
        if (was_a1_in) {
            record_a1_out_ghost_locked(vkey);
        }
        if (was_unused_pf) {
            vrec->prefetched_unused = false;
            stats_.prefetch_wasted += 1;
            maybe_trip_circuit_breaker_locked();
        }
    }
    return true;
}

bool KvPageSwapEngine::put_sealed_page(const KvPageSwapKey & key, std::vector<std::uint8_t> && payload) {
    const std::uint64_t bytes = payload.size();
    if (bytes == 0) {
        return false;
    }

    std::unique_lock<std::mutex> lk(mu_);
    auto it = pages_.find(key);
    if (it != pages_.end()) {
        PageRec & rec = *it->second;
        if (rec.tier == KvPageTier::host_hs) {
            // Already resident in Host HS: update in-place if sizes match
            if (rec.bytes == bytes) {
                rec.hs_payload = std::move(payload);
                return true;
            }
            remove_from_queue_locked(rec);
        }
        if (!make_room_for_locked(lk, bytes, &key)) {
            return false;
        }
        rec.bytes = bytes;
        rec.hs_payload = std::move(payload);
        rec.tier = KvPageTier::host_hs;
        rec.prefetched_unused = false;
        if (consume_a1_out_ghost_locked(key)) {
            push_am_mru_locked(rec);
        } else {
            push_a1_in_locked(rec);
        }
        return true;
    }

    if (!make_room_for_locked(lk, bytes, &key)) {
        return false;
    }

    auto rec = std::make_unique<PageRec>();
    rec->key = key;
    rec->bytes = bytes;
    rec->hs_payload = std::move(payload);
    rec->tier = KvPageTier::host_hs;
    const bool in_ghost = consume_a1_out_ghost_locked(key);
    PageRec * ptr = rec.get();
    pages_.emplace(key, std::move(rec));
    if (in_ghost) {
        push_am_mru_locked(*ptr);
    } else {
        push_a1_in_locked(*ptr);
    }
    return true;
}

std::optional<std::int32_t> KvPageSwapEngine::next_compatible_layer_locked(std::int32_t phys_layer) const {
    auto it = next_compat_layer_.find(phys_layer);
    if (it == next_compat_layer_.end()) {
        return std::nullopt;
    }
    return it->second;
}

void KvPageSwapEngine::enqueue_prefetch_locked(const KvPageSwapKey & key) {
    if (!cfg_.prefetch_enabled || stats_.prefetch_circuit_open || !arena_ || !arena_->enabled() || stop_) {
        return;
    }
    if (!compat_layer_set_.empty() && compat_layer_set_.count(key.phys_layer) == 0) {
        stats_.prefetch_skipped_incompat += 1;
        return;
    }
    auto pit = pages_.find(key);
    if (pit == pages_.end() || pit->second->tier != KvPageTier::disk_arena || pit->second->arena_entry_id == 0) {
        return;
    }
    if (pf_queued_set_.count(key) != 0) {
        return;
    }
    if (pf_inflight_bytes_ + pit->second->bytes > cfg_.max_prefetch_inflight_bytes) {
        return;
    }
    // Zero-eviction invariant (§4.2.4): never enqueue prefetch if Host HS has no free headroom!
    if (a1_in_bytes_ + a_m_bytes_ + pf_inflight_bytes_ + pit->second->bytes > cfg_.host_hs_budget_bytes) {
        stats_.prefetch_blocked_eviction += 1;
        return;
    }
    pf_queue_.push_back(PrefetchJob{ key, pit->second->bytes });
    pf_queued_set_.insert(key);
    pf_inflight_bytes_ += pit->second->bytes;
    stats_.prefetch_enqueued += 1;
    pf_cv_.notify_one();
}

bool KvPageSwapEngine::fetch_page(const KvPageSwapKey & key, std::vector<std::uint8_t> & out_payload) {
    out_payload.clear();
    std::unique_lock<std::mutex> lk(mu_);
    auto it = pages_.find(key);
    if (it == pages_.end()) {
        return false;
    }
    PageRec * rec = it->second.get();

    // Schedule deterministic cross-layer same-position prefetch for next compatible attention layer.
    if (auto next_il = next_compatible_layer_locked(key.phys_layer)) {
        KvPageSwapKey next_key = key;
        next_key.phys_layer = *next_il;
        enqueue_prefetch_locked(next_key);
    }

    if (rec->tier == KvPageTier::host_hs) {
        stats_.hs_hits += 1;
        if (rec->prefetched_unused) {
            rec->prefetched_unused = false;
            stats_.prefetch_hits += 1;
            maybe_trip_circuit_breaker_locked();
        }
        if (rec->queue == QueueKind::a1_in) {
            // 2Q second access promotes probation A1_in -> protected A_m!
            push_am_mru_locked(*rec);
            stats_.hs_promotions_a1_to_am += 1;
        } else if (rec->queue == QueueKind::a_m) {
            push_am_mru_locked(*rec);
        }
        out_payload = rec->hs_payload;
        return true;
    }

    // Disk hit -> highest-priority demand restore via KvSpillArena (full SHA-256 verification).
    if (!arena_ || !arena_->enabled() || rec->arena_entry_id == 0) {
        return false;
    }
    const std::uint64_t eid = rec->arena_entry_id;
    rec->in_flight_refs += 1;
    lk.unlock();

    KvSegmentedRecord restored;
    bool from_ram = false;
    const bool ok = arena_->restore(eid, restored, &from_ram, /*consume_ephemeral=*/false);

    lk.lock();
    auto it2 = pages_.find(key);
    if (it2 == pages_.end()) {
        return false;
    }
    PageRec * rec2 = it2->second.get();
    if (rec2->in_flight_refs > 0) {
        rec2->in_flight_refs -= 1;
    }
    if (!ok) {
        stats_.disk_corrupt_failures += 1;
        rec2->arena_entry_id = 0;
        return false;
    }

    stats_.disk_swaps_in += 1;
    out_payload = restored.main_data;

    // Re-admit restored page into Host HS if room can be made (otherwise return bytes without evicting pinned pages).
    const std::uint64_t bytes = restored.main_data.size();
    if (rec2->tier == KvPageTier::disk_arena && make_room_for_locked(lk, bytes, &key)) {
        rec2->bytes = bytes;
        rec2->hs_payload = std::move(restored.main_data);
        rec2->tier = KvPageTier::host_hs;
        rec2->prefetched_unused = false;
        if (consume_a1_out_ghost_locked(key)) {
            push_am_mru_locked(*rec2);
        } else {
            push_a1_in_locked(*rec2);
        }
    }
    return true;
}

void KvPageSwapEngine::enqueue_margin_prefetch(const std::vector<KvPageSwapKey> & margin_keys) {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto & k : margin_keys) {
        enqueue_prefetch_locked(k);
    }
}

void KvPageSwapEngine::prefetch_loop() {
    std::unique_lock<std::mutex> lk(mu_);
    while (!stop_) {
        pf_cv_.wait(lk, [&]() { return stop_ || !pf_queue_.empty(); });
        if (stop_) {
            break;
        }
        const PrefetchJob job = pf_queue_.front();
        const KvPageSwapKey key = job.key;
        pf_queue_.pop_front();
        pf_queued_set_.erase(key);
        if (pf_inflight_bytes_ >= job.bytes) {
            pf_inflight_bytes_ -= job.bytes;
        } else {
            pf_inflight_bytes_ = 0;
        }

        auto it = pages_.find(key);
        if (it == pages_.end()) {
            if (pf_queue_.empty()) pf_drain_cv_.notify_all();
            continue;
        }
        PageRec * rec = it->second.get();
        const std::uint64_t bytes = rec->bytes;

        if (stats_.prefetch_circuit_open || rec->tier != KvPageTier::disk_arena || rec->arena_entry_id == 0) {
            if (pf_queue_.empty()) pf_drain_cv_.notify_all();
            continue;
        }
        // Yield to P0 MoE I/O (§4.2.4)
        if (cfg_.p0_io_probe && cfg_.p0_io_probe->is_busy()) {
            stats_.prefetch_blocked_p0 += 1;
            if (pf_queue_.empty()) pf_drain_cv_.notify_all();
            continue;
        }
        // Strict zero-eviction guard: never evict hot pages for a prefetch!
        if (a1_in_bytes_ + a_m_bytes_ + bytes > cfg_.host_hs_budget_bytes) {
            stats_.prefetch_blocked_eviction += 1;
            if (pf_queue_.empty()) pf_drain_cv_.notify_all();
            continue;
        }

        const std::uint64_t eid = rec->arena_entry_id;
        rec->in_flight_refs += 1;
        pf_busy_ = true;
        lk.unlock();

        KvSegmentedRecord restored;
        bool from_ram = false;
        const bool ok = arena_->restore(eid, restored, &from_ram, /*consume_ephemeral=*/false);

        lk.lock();
        pf_busy_ = false;
        auto it2 = pages_.find(key);
        if (it2 != pages_.end()) {
            PageRec * rec2 = it2->second.get();
            if (rec2->in_flight_refs > 0) {
                rec2->in_flight_refs -= 1;
            }
            if (ok && rec2->tier == KvPageTier::disk_arena &&
                a1_in_bytes_ + a_m_bytes_ + restored.main_data.size() <= cfg_.host_hs_budget_bytes) {
                rec2->bytes = restored.main_data.size();
                rec2->hs_payload = std::move(restored.main_data);
                rec2->tier = KvPageTier::host_hs;
                rec2->prefetched_unused = true;
                push_a1_in_locked(*rec2);
                stats_.prefetch_completed += 1;
            } else if (!ok) {
                stats_.disk_corrupt_failures += 1;
                rec2->arena_entry_id = 0;
            } else if (ok) {
                stats_.prefetch_blocked_eviction += 1;
            }
        }
        if (pf_queue_.empty()) {
            pf_drain_cv_.notify_all();
        }
    }
}

bool KvPageSwapEngine::acquire_in_flight(const KvPageSwapKey & key) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = pages_.find(key);
    if (it == pages_.end()) {
        return false;
    }
    it->second->in_flight_refs += 1;
    return true;
}

void KvPageSwapEngine::release_in_flight(const KvPageSwapKey & key) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = pages_.find(key);
    if (it != pages_.end() && it->second->in_flight_refs > 0) {
        it->second->in_flight_refs -= 1;
    }
}

bool KvPageSwapEngine::erase_page(const KvPageSwapKey & key) {
    std::uint64_t eid_to_unpin = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = pages_.find(key);
        if (it == pages_.end()) {
            return false;
        }
        PageRec & rec = *it->second;
        if (rec.prefetched_unused) {
            stats_.prefetch_wasted += 1;
            maybe_trip_circuit_breaker_locked();
        }
        remove_from_queue_locked(rec);
        eid_to_unpin = rec.arena_entry_id;
        if (eid_to_unpin != 0 && stats_.disk_pinned_pages > 0) {
            stats_.disk_pinned_pages -= 1;
        }
        pages_.erase(it);
    }
    if (eid_to_unpin != 0 && arena_ && arena_->enabled()) {
        arena_->unpin_and_erase(eid_to_unpin);
    }
    return true;
}

void KvPageSwapEngine::erase_sequence(std::int32_t seq_id) {
    std::vector<std::uint64_t> eids;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = pages_.begin(); it != pages_.end();) {
            if (it->first.seq_id == seq_id) {
                remove_from_queue_locked(*it->second);
                if (it->second->arena_entry_id != 0) {
                    eids.push_back(it->second->arena_entry_id);
                    if (stats_.disk_pinned_pages > 0) {
                        stats_.disk_pinned_pages -= 1;
                    }
                }
                it = pages_.erase(it);
            } else {
                ++it;
            }
        }
    }
    if (arena_ && arena_->enabled()) {
        for (std::uint64_t eid : eids) {
            arena_->unpin_and_erase(eid);
        }
    }
}

void KvPageSwapEngine::clear() {
    std::vector<std::uint64_t> eids;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto & [_, rec] : pages_) {
            if (rec->arena_entry_id != 0) {
                eids.push_back(rec->arena_entry_id);
            }
        }
        pages_.clear();
        a1_in_.clear();
        a_m_.clear();
        a1_in_bytes_ = 0;
        a_m_bytes_ = 0;
        a1_out_order_.clear();
        a1_out_map_.clear();
        pf_queue_.clear();
        pf_queued_set_.clear();
        pf_inflight_bytes_ = 0;
        stats_.host_hs_used_bytes = 0;
        stats_.hs_pages_a1_in = 0;
        stats_.hs_pages_am = 0;
        stats_.ghost_pages_a1_out = 0;
        stats_.disk_pinned_pages = 0;
        stats_.prefetch_circuit_open = false;
    }
    if (arena_ && arena_->enabled()) {
        for (std::uint64_t eid : eids) {
            arena_->unpin_and_erase(eid);
        }
    }
}

KvPageTier KvPageSwapEngine::page_tier(const KvPageSwapKey & key) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = pages_.find(key);
    if (it == pages_.end()) {
        return KvPageTier::vram_cs;
    }
    return it->second->tier;
}

KvPageSwapStats KvPageSwapEngine::stats() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

std::uint64_t KvPageSwapEngine::debug_arena_entry_id(const KvPageSwapKey & key) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = pages_.find(key);
    if (it == pages_.end()) {
        return 0;
    }
    return it->second->arena_entry_id;
}

} // namespace ppr
