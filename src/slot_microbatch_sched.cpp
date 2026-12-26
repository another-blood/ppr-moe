#include "ppr/slot_microbatch_sched.hpp"
#include "ppr/runtime_config.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <unordered_set>

namespace ppr {

const char * slot_microbatch_mode_name(SlotMicrobatchMode mode) noexcept {
    switch (mode) {
        case SlotMicrobatchMode::auto_select: return "auto";
        case SlotMicrobatchMode::on:          return "on";
        case SlotMicrobatchMode::off:         return "off";
    }
    return "auto";
}

SlotMicrobatchMode parse_slot_microbatch_mode(const char * s, SlotMicrobatchMode fallback) noexcept {
    if (!s || s[0] == '\0') {
        return fallback;
    }
    if (std::strcmp(s, "auto") == 0 || std::strcmp(s, "AUTO") == 0) {
        return SlotMicrobatchMode::auto_select;
    }
    if (std::strcmp(s, "on") == 0 || std::strcmp(s, "ON") == 0 ||
        std::strcmp(s, "1") == 0 || std::strcmp(s, "true") == 0) {
        return SlotMicrobatchMode::on;
    }
    if (std::strcmp(s, "off") == 0 || std::strcmp(s, "OFF") == 0 ||
        std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0) {
        return SlotMicrobatchMode::off;
    }
    return fallback;
}

std::uint64_t compute_slot_prefix_hash(const std::int32_t * tokens,
                                       std::size_t n_tokens,
                                       std::size_t max_prefix_tokens) noexcept {
    constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
    constexpr std::uint64_t kFnvPrime  = 1099511628211ULL;
    if (!tokens || n_tokens == 0 || max_prefix_tokens == 0) {
        return 0;
    }
    const std::size_t lim = std::min(n_tokens, max_prefix_tokens);
    std::uint64_t h = kFnvOffset;
    for (std::size_t i = 0; i < lim; ++i) {
        const auto v = static_cast<std::uint32_t>(tokens[i]);
        h ^= static_cast<std::uint64_t>(v & 0xFFU);
        h *= kFnvPrime;
        h ^= static_cast<std::uint64_t>((v >> 8) & 0xFFU);
        h *= kFnvPrime;
        h ^= static_cast<std::uint64_t>((v >> 16) & 0xFFU);
        h *= kFnvPrime;
        h ^= static_cast<std::uint64_t>((v >> 24) & 0xFFU);
        h *= kFnvPrime;
    }
    return h == 0 ? 1ULL : h;
}

namespace {

std::uint32_t parse_clamped_u32_env(const char * name,
                                    std::uint32_t fallback,
                                    std::uint32_t lo,
                                    std::uint32_t hi) noexcept {
    const char * v = std::getenv(name);
    if (!v || v[0] == '\0') {
        return fallback;
    }
    char * end = nullptr;
    const unsigned long parsed = std::strtoul(v, &end, 10);
    if (end == v) {
        return fallback;
    }
    return std::clamp<std::uint32_t>(static_cast<std::uint32_t>(parsed), lo, hi);
}

SlotMicrobatchConfig sanitize_config(SlotMicrobatchConfig cfg) noexcept {
    cfg.max_decode_batch = std::clamp<std::uint32_t>(cfg.max_decode_batch, 1U, 16U);
    cfg.cluster_quantum  = std::clamp<std::uint32_t>(cfg.cluster_quantum,  1U, 8U);
    cfg.max_slot_wait    = std::clamp<std::uint32_t>(cfg.max_slot_wait,    1U, 16U);
    cfg.max_prefill_wait = std::clamp<std::uint32_t>(cfg.max_prefill_wait, 1U, 16U);
    return cfg;
}

} // namespace

SlotMicrobatchScheduler::SlotMicrobatchScheduler(const SlotMicrobatchConfig & cfg)
    : cfg_(sanitize_config(cfg)) {}

SlotMicrobatchConfig SlotMicrobatchScheduler::config_from_env() {
    SlotMicrobatchConfig cfg{};
    cfg.mode             = parse_slot_microbatch_mode(std::getenv("PPR_SLOT_SCHED_EXPERT_AWARE"),
                                                      SlotMicrobatchMode::off);
    cfg.max_decode_batch = parse_clamped_u32_env("PPR_SLOT_SCHED_MAX_DECODE_BATCH", 16U, 1U, 16U);
    cfg.cluster_quantum  = parse_clamped_u32_env("PPR_SLOT_SCHED_CLUSTER_QUANTUM",  2U, 1U, 8U);
    cfg.max_slot_wait    = parse_clamped_u32_env("PPR_SLOT_SCHED_MAX_WAIT",         3U, 1U, 16U);
    cfg.max_prefill_wait = parse_clamped_u32_env("PPR_SLOT_SCHED_MAX_PREFILL_WAIT", 4U, 1U, 16U);
    return cfg;
}

SlotMicrobatchConfig SlotMicrobatchScheduler::config_from_runtime_config(const ResolvedRuntimeConfig & rt) {
    SlotMicrobatchConfig cfg = config_from_env();
    cfg.mode = parse_slot_microbatch_mode(rt.slot_sched_expert_aware.c_str(), SlotMicrobatchMode::off);
    if (rt.scattered.slot_sched_max_decode_batch.is_explicit_value()) {
        cfg.max_decode_batch = rt.scattered.slot_sched_max_decode_batch.value;
    } else if (rt.scattered.slot_sched_max_decode_batch.is_explicit_auto()) {
        cfg.max_decode_batch = 16U;
    }
    if (rt.scattered.slot_sched_cluster_quantum.is_explicit_value()) {
        cfg.cluster_quantum = rt.scattered.slot_sched_cluster_quantum.value;
    } else if (rt.scattered.slot_sched_cluster_quantum.is_explicit_auto()) {
        cfg.cluster_quantum = 2U;
    }
    if (rt.scattered.slot_sched_max_wait.is_explicit_value()) {
        cfg.max_slot_wait = rt.scattered.slot_sched_max_wait.value;
    } else if (rt.scattered.slot_sched_max_wait.is_explicit_auto()) {
        cfg.max_slot_wait = 3U;
    }
    if (rt.scattered.slot_sched_max_prefill_wait.is_explicit_value()) {
        cfg.max_prefill_wait = rt.scattered.slot_sched_max_prefill_wait.value;
    } else if (rt.scattered.slot_sched_max_prefill_wait.is_explicit_auto()) {
        cfg.max_prefill_wait = 4U;
    }
    return sanitize_config(cfg);
}

void SlotMicrobatchScheduler::configure(const SlotMicrobatchConfig & cfg) {
    cfg_ = sanitize_config(cfg);
    reset();
}

void SlotMicrobatchScheduler::refresh_current_max_wait() noexcept {
    std::uint32_t cur_max = 0U;
    for (const auto & kv : slot_wait_iters_) {
        if (kv.second > cur_max) {
            cur_max = kv.second;
        }
    }
    stats_.current_max_wait = cur_max;
}

void SlotMicrobatchScheduler::reset() noexcept {
    stats_ = {};
    slot_wait_iters_.clear();
    last_planned_prev_wait_.clear();
    prefill_wait_iters_ = 0;
    consec_prefill_streak_ = 0;
    active_cluster_hash_ = 0;
    has_active_cluster_ = false;
    active_cluster_streak_ = 0;
}

void SlotMicrobatchScheduler::reconcile_admitted_slots(const std::vector<int> & admitted_slot_ids) {
    if (last_planned_prev_wait_.empty()) {
        return;
    }
    std::unordered_set<int> admitted(admitted_slot_ids.begin(), admitted_slot_ids.end());
    for (const auto & kv : last_planned_prev_wait_) {
        if (admitted.find(kv.first) == admitted.end()) {
            const std::uint32_t w = kv.second + 1U;
            slot_wait_iters_[kv.first] = w;
            if (w > stats_.max_observed_wait) {
                stats_.max_observed_wait = w;
            }
        }
    }
    last_planned_prev_wait_.clear();
    refresh_current_max_wait();
}

bool SlotMicrobatchScheduler::is_enabled(bool is_paged_moe, std::size_t n_slots) const noexcept {
    if (n_slots <= 1 || cfg_.mode == SlotMicrobatchMode::off) {
        return false;
    }
    if (cfg_.mode == SlotMicrobatchMode::on) {
        return true;
    }
    return is_paged_moe;
}

SlotMicrobatchPlan SlotMicrobatchScheduler::plan(const std::vector<SlotCandidate> & candidates,
                                                 bool is_paged_moe,
                                                 std::size_t n_slots) {
    SlotMicrobatchPlan out{};
    if (!is_enabled(is_paged_moe, n_slots)) {
        out.active = false;
        out.run_decode = true;
        out.run_prefill = true;
        for (const auto & c : candidates) {
            if (c.is_generating) {
                out.decode_slot_ids.push_back(c.slot_id);
            } else {
                out.prefill_slot_ids.push_back(c.slot_id);
            }
        }
        slot_wait_iters_.clear();
        last_planned_prev_wait_.clear();
        stats_.current_max_wait = 0U;
        return out;
    }

    out.active = true;
    ++stats_.iterations;

    // Partition ready candidates and prune wait counters for cancelled/finished slots immediately.
    std::vector<SlotCandidate> dec_cands;
    std::vector<SlotCandidate> pre_cands;
    std::unordered_set<int> live_ids;
    live_ids.reserve(candidates.size());
    for (const auto & c : candidates) {
        live_ids.insert(c.slot_id);
        if (c.is_generating) {
            dec_cands.push_back(c);
        } else {
            pre_cands.push_back(c);
        }
    }
    for (auto it = slot_wait_iters_.begin(); it != slot_wait_iters_.end();) {
        if (live_ids.find(it->first) == live_ids.end()) {
            it = slot_wait_iters_.erase(it);
        } else {
            ++it;
        }
    }

    if (dec_cands.empty() && pre_cands.empty()) {
        out.run_decode = false;
        out.run_prefill = false;
        last_planned_prev_wait_.clear();
        prefill_wait_iters_ = 0;
        consec_prefill_streak_ = 0;
        has_active_cluster_ = false;
        active_cluster_streak_ = 0;
        stats_.current_max_wait = 0U;
        return out;
    }

    auto get_wait = [&](int id) -> std::uint32_t {
        const auto it = slot_wait_iters_.find(id);
        return (it != slot_wait_iters_.end()) ? it->second : 0U;
    };

    last_planned_prev_wait_.clear();

    // Rule 1: Phase separation with strict decode starvation prevention (P1-1).
    // Priority when both decode and prefill candidates are ready:
    //   1) Urgent decode slots (wait >= max_slot_wait) ALWAYS run decode first.
    //   2) Urgent un-admitted prefill slots (wait >= max_slot_wait) or prefill phase deadline
    //      (prefill_wait_iters_ >= max_prefill_wait) run prefill so large bursts that span
    //      multiple n_batch chunks join the full decode batch promptly without stalling.
    //   3) Burst prefill bias (pre_cands.size() > dec_cands.size()) is bounded to at most
    //      1 consecutive prefill turn (consec_prefill_streak_ == 0) before yielding back to
    //      decode so long chunked prompts or steady arrivals can never starve active streams.
    const bool has_both = (!dec_cands.empty() && !pre_cands.empty());
    bool any_decode_urgent = false;
    for (const auto & c : dec_cands) {
        if (get_wait(c.slot_id) >= cfg_.max_slot_wait) {
            any_decode_urgent = true;
            break;
        }
    }
    bool any_prefill_urgent = false;
    for (const auto & c : pre_cands) {
        if (get_wait(c.slot_id) >= cfg_.max_slot_wait) {
            any_prefill_urgent = true;
            break;
        }
    }
    bool choose_prefill = false;
    if (dec_cands.empty()) {
        choose_prefill = true;
    } else if (has_both) {
        ++stats_.phase_splits;
        const bool prefill_due = (any_prefill_urgent || prefill_wait_iters_ >= cfg_.max_prefill_wait);
        if (any_decode_urgent && prefill_due) {
            // When both decode and prefill have exceeded their wait bounds
            // (e.g. max_decode_batch=1 with many active decode slots keeps any_decode_urgent
            // permanently true), grant prefill one bounded turn once it reaches max_prefill_wait
            // (provided we did not just run prefill), then yield back to decode next round.
            if (consec_prefill_streak_ == 0U && prefill_wait_iters_ >= cfg_.max_prefill_wait) {
                choose_prefill = true;
            } else {
                choose_prefill = false;
                ++stats_.urgent_fairness_grants;
            }
        } else if (any_decode_urgent) {
            choose_prefill = false;
            ++stats_.urgent_fairness_grants;
        } else if (prefill_due) {
            choose_prefill = true;
        } else if (pre_cands.size() > dec_cands.size() && consec_prefill_streak_ == 0U) {
            choose_prefill = true;
        }
    }

    if (choose_prefill) {
        out.run_decode = false;
        out.run_prefill = true;
        ++stats_.prefill_pure_batches;
        prefill_wait_iters_ = 0;
        ++consec_prefill_streak_;

        // Order prefill slots by (urgent desc, active-cluster match desc, prefix_hash, slot_id)
        // so prompts sharing a prefix run together while their prefix experts are warm.
        std::stable_sort(pre_cands.begin(), pre_cands.end(), [&](const SlotCandidate & a, const SlotCandidate & b) {
            const std::uint32_t wa = get_wait(a.slot_id);
            const std::uint32_t wb = get_wait(b.slot_id);
            const bool ua = (wa >= cfg_.max_slot_wait);
            const bool ub = (wb >= cfg_.max_slot_wait);
            if (ua != ub) {
                return ua > ub;
            }
            if (has_active_cluster_) {
                const bool ma = (a.prefix_hash == active_cluster_hash_);
                const bool mb = (b.prefix_hash == active_cluster_hash_);
                if (ma != mb) {
                    return ma > mb;
                }
            }
            if (a.prefix_hash != b.prefix_hash) {
                return a.prefix_hash < b.prefix_hash;
            }
            return a.slot_id < b.slot_id;
        });

        out.prefill_slot_ids.reserve(pre_cands.size());
        for (const auto & c : pre_cands) {
            last_planned_prev_wait_[c.slot_id] = get_wait(c.slot_id);
            out.prefill_slot_ids.push_back(c.slot_id);
            slot_wait_iters_[c.slot_id] = 0;
        }
        // Deferred decode slots age by 1 iteration so fairness accounts for prefill turn.
        for (const auto & c : dec_cands) {
            const std::uint32_t w = ++slot_wait_iters_[c.slot_id];
            if (w > stats_.max_observed_wait) {
                stats_.max_observed_wait = w;
            }
        }
        refresh_current_max_wait();
        return out;
    }

    // Rule 2: Pure decode microbatch.
    out.run_decode = true;
    out.run_prefill = false;
    ++stats_.decode_pure_batches;
    consec_prefill_streak_ = 0;
    if (!pre_cands.empty()) {
        ++prefill_wait_iters_;
        for (const auto & c : pre_cands) {
            const std::uint32_t w = ++slot_wait_iters_[c.slot_id];
            if (w > stats_.max_observed_wait) {
                stats_.max_observed_wait = w;
            }
        }
    } else {
        prefill_wait_iters_ = 0;
    }

    const std::size_t cap = static_cast<std::size_t>(cfg_.max_decode_batch);
    if (dec_cands.size() <= cap) {
        // All ready decode slots fit in one microbatch: cluster-order for adjacent co-routing.
        std::stable_sort(dec_cands.begin(), dec_cands.end(), [](const SlotCandidate & a, const SlotCandidate & b) {
            if (a.prefix_hash != b.prefix_hash) {
                return a.prefix_hash < b.prefix_hash;
            }
            if (a.prompt_len != b.prompt_len) {
                return a.prompt_len < b.prompt_len;
            }
            return a.slot_id < b.slot_id;
        });
        out.decode_slot_ids.reserve(dec_cands.size());
        for (const auto & c : dec_cands) {
            last_planned_prev_wait_[c.slot_id] = get_wait(c.slot_id);
            out.decode_slot_ids.push_back(c.slot_id);
            slot_wait_iters_[c.slot_id] = 0;
        }
        if (!dec_cands.empty()) {
            const std::uint64_t h = dec_cands.front().prefix_hash;
            if (has_active_cluster_ && active_cluster_hash_ == h) {
                ++active_cluster_streak_;
            } else {
                active_cluster_hash_ = h;
                has_active_cluster_ = true;
                active_cluster_streak_ = 1;
            }
        }
        refresh_current_max_wait();
        return out;
    }

    // More ready decode slots than max_decode_batch (e.g. -np 8..10):
    // Build a coherent microbatch with prefix-cluster locality + hard starvation bound.
    ++stats_.cluster_grouped_batches;

    // Step A: Collect urgent slots (wait >= max_slot_wait), ordered by (wait desc, prefix_hash, slot_id).
    std::vector<SlotCandidate> urgent;
    std::vector<SlotCandidate> regular;
    urgent.reserve(dec_cands.size());
    regular.reserve(dec_cands.size());
    for (const auto & c : dec_cands) {
        if (get_wait(c.slot_id) >= cfg_.max_slot_wait) {
            urgent.push_back(c);
        } else {
            regular.push_back(c);
        }
    }
    std::stable_sort(urgent.begin(), urgent.end(), [&](const SlotCandidate & a, const SlotCandidate & b) {
        const std::uint32_t wa = get_wait(a.slot_id);
        const std::uint32_t wb = get_wait(b.slot_id);
        if (wa != wb) {
            return wa > wb;
        }
        if (a.prefix_hash != b.prefix_hash) {
            return a.prefix_hash < b.prefix_hash;
        }
        return a.slot_id < b.slot_id;
    });

    std::vector<SlotCandidate> chosen;
    chosen.reserve(cap);
    std::unordered_set<int> chosen_ids;
    chosen_ids.reserve(cap);

    for (const auto & c : urgent) {
        if (chosen.size() >= cap) {
            break;
        }
        chosen.push_back(c);
        chosen_ids.insert(c.slot_id);
        ++stats_.urgent_fairness_grants;
    }

    // Step B: Pick the target prefix cluster for the remaining seats.
    std::uint64_t target_cluster = 0;
    bool have_target_cluster = false;
    if (!chosen.empty()) {
        // Align remaining seats with the dominant urgent cluster to maximize expert sharing!
        target_cluster = chosen.front().prefix_hash;
        have_target_cluster = true;
    } else {
        // Check if active_cluster_hash_ still has ready slots and is within its temporal quantum.
        bool active_present = false;
        if (has_active_cluster_ && active_cluster_streak_ < cfg_.cluster_quantum) {
            for (const auto & c : dec_cands) {
                if (c.prefix_hash == active_cluster_hash_) {
                    active_present = true;
                    break;
                }
            }
        }
        if (active_present) {
            target_cluster = active_cluster_hash_;
            have_target_cluster = true;
        } else {
            // Choose cluster maximizing (max_wait_in_cluster, cluster_size, not_prev_active).
            struct ClusterScore {
                std::uint32_t max_wait = 0;
                std::uint32_t count = 0;
                int min_slot_id = INT32_MAX;
            };
            std::unordered_map<std::uint64_t, ClusterScore> scores;
            for (const auto & c : dec_cands) {
                auto & sc = scores[c.prefix_hash];
                sc.max_wait = std::max(sc.max_wait, get_wait(c.slot_id));
                ++sc.count;
                sc.min_slot_id = std::min(sc.min_slot_id, c.slot_id);
            }
            bool first = true;
            ClusterScore best_sc{};
            for (const auto & kv : scores) {
                const std::uint64_t h = kv.first;
                const auto & sc = kv.second;
                const bool is_prev = (has_active_cluster_ && h == active_cluster_hash_);
                const bool best_is_prev = (has_active_cluster_ && target_cluster == active_cluster_hash_);
                bool better = first;
                if (!first) {
                    if (sc.max_wait != best_sc.max_wait) {
                        better = sc.max_wait > best_sc.max_wait;
                    } else if (is_prev != best_is_prev) {
                        better = !is_prev;
                    } else if (sc.count != best_sc.count) {
                        better = sc.count > best_sc.count;
                    } else {
                        better = sc.min_slot_id < best_sc.min_slot_id;
                    }
                }
                if (better) {
                    first = false;
                    target_cluster = h;
                    best_sc = sc;
                    have_target_cluster = true;
                }
            }
        }
    }

    // Step C: Fill remaining seats first from target_cluster, then by (wait desc, prefix_hash, prompt_len).
    std::vector<SlotCandidate> remaining;
    remaining.reserve(dec_cands.size());
    for (const auto & c : dec_cands) {
        if (chosen_ids.find(c.slot_id) == chosen_ids.end()) {
            remaining.push_back(c);
        }
    }
    std::stable_sort(remaining.begin(), remaining.end(), [&](const SlotCandidate & a, const SlotCandidate & b) {
        if (have_target_cluster) {
            const bool ma = (a.prefix_hash == target_cluster);
            const bool mb = (b.prefix_hash == target_cluster);
            if (ma != mb) {
                return ma > mb;
            }
        }
        const std::uint32_t wa = get_wait(a.slot_id);
        const std::uint32_t wb = get_wait(b.slot_id);
        if (wa != wb) {
            return wa > wb;
        }
        if (a.prefix_hash != b.prefix_hash) {
            return a.prefix_hash < b.prefix_hash;
        }
        if (a.prompt_len != b.prompt_len) {
            return a.prompt_len < b.prompt_len;
        }
        return a.slot_id < b.slot_id;
    });

    for (const auto & c : remaining) {
        if (chosen.size() >= cap) {
            break;
        }
        chosen.push_back(c);
        chosen_ids.insert(c.slot_id);
    }

    // Final deterministic cluster-coherent ordering inside the chosen microbatch.
    std::stable_sort(chosen.begin(), chosen.end(), [](const SlotCandidate & a, const SlotCandidate & b) {
        if (a.prefix_hash != b.prefix_hash) {
            return a.prefix_hash < b.prefix_hash;
        }
        if (a.prompt_len != b.prompt_len) {
            return a.prompt_len < b.prompt_len;
        }
        return a.slot_id < b.slot_id;
    });

    out.decode_slot_ids.reserve(chosen.size());
    for (const auto & c : chosen) {
        last_planned_prev_wait_[c.slot_id] = get_wait(c.slot_id);
        out.decode_slot_ids.push_back(c.slot_id);
        slot_wait_iters_[c.slot_id] = 0;
    }
    for (const auto & c : dec_cands) {
        if (chosen_ids.find(c.slot_id) == chosen_ids.end()) {
            const std::uint32_t w = ++slot_wait_iters_[c.slot_id];
            if (w > stats_.max_observed_wait) {
                stats_.max_observed_wait = w;
            }
        }
    }

    if (have_target_cluster) {
        if (has_active_cluster_ && active_cluster_hash_ == target_cluster) {
            ++active_cluster_streak_;
        } else {
            active_cluster_hash_ = target_cluster;
            has_active_cluster_ = true;
            active_cluster_streak_ = 1;
        }
    }

    refresh_current_max_wait();
    return out;
}

std::string SlotMicrobatchScheduler::summary_line() const {
    std::ostringstream oss;
    oss << "[ppr-slot-sched] mode=" << slot_microbatch_mode_name(cfg_.mode)
        << " max_dec_batch=" << cfg_.max_decode_batch
        << " quantum=" << cfg_.cluster_quantum
        << " max_wait=" << cfg_.max_slot_wait
        << " iters=" << stats_.iterations
        << " dec_pure=" << stats_.decode_pure_batches
        << " pre_pure=" << stats_.prefill_pure_batches
        << " phase_splits=" << stats_.phase_splits
        << " cluster_grouped=" << stats_.cluster_grouped_batches
        << " urgent_grants=" << stats_.urgent_fairness_grants
        << " max_obs_wait=" << stats_.max_observed_wait;
    return oss.str();
}

} // namespace ppr
