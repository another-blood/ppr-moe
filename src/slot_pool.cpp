#include "ppr/slot_pool.hpp"
#include "ppr/startup_capacity.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <utility>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace ppr {
namespace {

std::size_t runtime_host_page_size() noexcept {
#if defined(__unix__) || defined(__APPLE__)
    const long ps = ::sysconf(_SC_PAGESIZE);
    if (ps >= 4096) {
        return static_cast<std::size_t>(ps);
    }
#endif
    return 4096u;
}

std::size_t align_up_role_bytes(std::size_t bytes, std::size_t align) {
    const std::size_t eff = std::max(allocation_alignment, align);
    if (bytes == 0) {
        return 0;
    }
    const std::size_t rem = bytes % eff;
    return rem == 0 ? bytes : capacity_add(bytes, eff - rem);
}

std::array<std::size_t, 3> compute_class_role_offsets(const BankClassKey & key, std::size_t slots,
                                                      std::size_t & out_total_bytes,
                                                      std::size_t role_align = allocation_alignment) {
    std::array<std::size_t, 3> offsets{};
    std::size_t cursor = 0;
    for (std::size_t r = 0; r < 3; ++r) {
        if (key.role_bytes[r] == 0) {
            offsets[r] = 0;
            continue;
        }
        offsets[r] = cursor;
        cursor = capacity_add(cursor, align_up_role_bytes(capacity_mul(slots, key.role_bytes[r]), role_align));
    }
    out_total_bytes = cursor;
    return offsets;
}

std::size_t class_bytes_for_slots(const BankClassKey & key, std::size_t slots,
                                  std::size_t role_align = allocation_alignment) {
    if (slots == 0) {
        return 0;
    }
    std::size_t total = 0;
    (void) compute_class_role_offsets(key, slots, total, role_align);
    return total;
}

std::size_t max_slots_fitting_budget(const BankClassKey & key, std::size_t budget, std::size_t cap,
                                     std::size_t role_align = allocation_alignment) {
    if (budget == 0 || cap == 0) {
        return 0;
    }
    const std::size_t stride = capacity_add(capacity_add(key.role_bytes[0], key.role_bytes[1]),
                                            key.role_bytes[2]);
    if (stride == 0) {
        return 0;
    }
    std::size_t n = std::min(cap, budget / stride);
    while (n > 0 && class_bytes_for_slots(key, n, role_align) > budget) {
        --n;
    }
    return n;
}

} // namespace

const char * slot_memory_domain_name(SlotMemoryDomain domain) noexcept {
    switch (domain) {
        case SlotMemoryDomain::unified_uma: return "unified_uma";
        case SlotMemoryDomain::host_hs: return "host_hs";
        case SlotMemoryDomain::device_vram: return "device_vram";
    }
    return "unified_uma";
}

std::vector<double> parse_slot_class_weights(std::string_view raw) {
    if (raw.empty()) {
        throw Error(Failure::invalid_group, "invalid slot class weights (empty)");
    }
    std::vector<double> out;
    std::size_t pos = 0;
    while (true) {
        const std::size_t comma = raw.find(',', pos);
        const std::string_view token =
            comma == std::string_view::npos ? raw.substr(pos) : raw.substr(pos, comma - pos);
        if (token.empty()) {
            throw Error(Failure::invalid_group,
                        "invalid slot class weights (empty entry or trailing comma)");
        }
        if (std::isspace(static_cast<unsigned char>(token.front())) ||
            std::isspace(static_cast<unsigned char>(token.back()))) {
            throw Error(Failure::invalid_group,
                        "invalid slot class weights entry '" + std::string(token) +
                        "' (unexpected whitespace)");
        }
        const std::string item(token);
        char * end = nullptr;
        const double v = std::strtod(item.c_str(), &end);
        if (!end || *end != '\0' || !std::isfinite(v) || v <= 0.0) {
            throw Error(Failure::invalid_group,
                        "invalid slot class weights entry '" + item +
                        "' (expected finite positive numbers)");
        }
        out.push_back(v);
        if (comma == std::string_view::npos) {
            break;
        }
        pos = comma + 1;
    }
    return out;
}

SlotPoolPlan plan_slot_pool(const ExpertSource & source, const SlotPoolConfig & config) {
    const auto & rc = config.residency;
    if (rc.policy == CsPolicy::single) {
        throw Error(Failure::invalid_group,
                    "PPR_SLOT_POOL=1 requires shared or fixed CS policy (cannot run with single)");
    }
    if (source.layers() == 0) {
        throw Error(Failure::invalid_group, "SlotPool requires model layers");
    }
    if (rc.policy == CsPolicy::shared && (!rc.budget || rc.layer_slots)) {
        throw Error(Failure::invalid_group, "shared SlotPool requires a byte budget and no layer_slots");
    }

    const std::size_t role_align =
        (config.domain == SlotMemoryDomain::host_hs) ? runtime_host_page_size() : allocation_alignment;

    SlotPoolPlan plan;
    plan.policy = rc.policy;
    plan.domain = config.domain;
    plan.layers.resize(source.layers());

    // 1. Discover all BankClasses in deterministic first-appearance layer order.
    for (std::size_t layer = 0; layer < source.layers(); ++layer) {
        if (!source.is_moe_layer(layer)) {
            plan.layers[layer] = SlotPoolLayerPlan{layer, SIZE_MAX, 0, 0, 0, 0, {0, 0, 0}};
            continue;
        }
        BankClassKey key;
        key.layout = source.layer_layout(layer);
        std::size_t stride = 0;
        for (const auto role : roles) {
            const auto r = static_cast<std::size_t>(role);
            if (!source.has_role(layer, role)) {
                key.role_types[r] = GGML_TYPE_COUNT;
                key.role_bytes[r] = 0;
                key.role_shapes[r] = {0, 0};
                continue;
            }
            const auto blk = source.block(layer, 0, role);
            if (!blk.bytes) {
                throw Error(Failure::invalid_group, "missing expert role block bytes for SlotPool");
            }
            key.role_types[r] = blk.type;
            key.role_bytes[r] = blk.bytes;
            key.role_shapes[r] = blk.shape;
            key.weight_scale_rows[r] = source.scale_info(layer, role, ScaleKind::weight).rows_per_expert;
            key.input_scale_rows[r] = source.scale_info(layer, role, ScaleKind::input).rows_per_expert;
            stride = capacity_add(stride, blk.bytes);
        }
        if (stride == 0) {
            throw Error(Failure::invalid_group, "zero expert stride for MoE layer in SlotPool");
        }
        std::size_t cid = SIZE_MAX;
        for (std::size_t i = 0; i < plan.classes.size(); ++i) {
            if (plan.classes[i].key == key) {
                cid = i;
                break;
            }
        }
        const std::size_t l_top_k = source.layer_top_k(layer);
        const std::size_t l_experts = source.layer_experts(layer);
        if (cid == SIZE_MAX) {
            cid = plan.classes.size();
            SlotPoolClassPlan cls;
            cls.class_id = cid;
            cls.key = key;
            cls.experts_per_layer = l_experts;
            cls.max_top_k = l_top_k;
            cls.stride = stride;
            plan.classes.push_back(std::move(cls));
        }
        auto & cls = plan.classes[cid];
        cls.layers.push_back(layer);
        cls.experts_per_layer = std::max(cls.experts_per_layer, l_experts);
        cls.max_top_k = std::max(cls.max_top_k, l_top_k);

        plan.layers[layer] = SlotPoolLayerPlan{
            layer, cid, l_experts, l_top_k, 0, 0, key.role_bytes
        };
    }

    const std::size_t num_classes = plan.classes.size();
    if (!config.class_weights.empty()) {
        if (config.class_weights.size() != num_classes) {
            throw Error(Failure::invalid_group,
                        "PPR_SLOT_CLASS_WEIGHTS count (" + std::to_string(config.class_weights.size()) +
                        ") does not match discovered BankClass count (" + std::to_string(num_classes) + ")");
        }
        for (std::size_t c = 0; c < num_classes; ++c) {
            const double w = config.class_weights[c];
            if (!std::isfinite(w) || w <= 0.0) {
                throw Error(Failure::invalid_group,
                            "PPR_SLOT_CLASS_WEIGHTS entries must be finite positive numbers");
            }
        }
    }

    if (rc.policy == CsPolicy::fixed) {
        for (std::size_t c = 0; c < num_classes; ++c) {
            auto & cls = plan.classes[c];
            std::size_t class_slots = 0;
            bool underfunded_layer = false;
            for (const auto layer : cls.layers) {
                auto & lp = plan.layers[layer];
                if (rc.layer_slots > lp.experts || lp.top_k == 0 || lp.top_k > lp.experts) {
                    throw Error(Failure::invalid_group,
                                "CS quota or Top-K exceeds model layer experts");
                }
                const auto scaled = capacity_mul(lp.top_k, rc.quota_percent) / 100;
                const auto target = rc.layer_slots
                    ? rc.layer_slots
                    : std::clamp<std::size_t>(scaled, 1, lp.experts);
                lp.target = target;
                if (target < lp.top_k) {
                    underfunded_layer = true;
                }
                lp.first_slot = class_slots;
                class_slots = capacity_add(class_slots, target);
            }
            if (underfunded_layer || class_slots < cls.max_top_k) {
                cls.fallback_to_bank = true;
                cls.slots = 0;
                cls.bytes = 0;
                for (const auto layer : cls.layers) {
                    plan.layers[layer].target = 0;
                    plan.layers[layer].first_slot = 0;
                }
            } else {
                cls.slots = class_slots;
                cls.role_offsets = compute_class_role_offsets(cls.key, cls.slots, cls.bytes, role_align);
            }
        }
        for (const auto & cls : plan.classes) {
            plan.total_slots = capacity_add(plan.total_slots, cls.slots);
            plan.total_bytes = capacity_add(plan.total_bytes, cls.bytes);
            if (cls.fallback_to_bank) {
                ++plan.fallback_classes;
            } else {
                ++plan.active_classes;
                plan.max_active_class_slots = std::max(plan.max_active_class_slots, cls.slots);
            }
        }
        if (plan.active_classes == 0) {
            throw Error(Failure::insufficient_budget,
                        "fixed SlotPool requires per-layer quota >= top_k (at least one active BankClass)");
        }
        if (rc.budget && plan.total_bytes > rc.budget) {
            throw Error(Failure::insufficient_budget,
                        "fixed SlotPool requires " + std::to_string(plan.total_bytes) +
                        " bytes, configured " + std::to_string(rc.budget) + " bytes");
        }
        return plan;
    }

    // CsPolicy::shared with Strategy A (tiny under-funded classes fall back to compact Bank).
    std::vector<double> weights(num_classes, 0.0);
    for (std::size_t c = 0; c < num_classes; ++c) {
        if (!config.class_weights.empty()) {
            weights[c] = config.class_weights[c];
        } else {
            // Default W_c = L_c * stride_c (equal average slots per layer across all classes).
            weights[c] = static_cast<double>(plan.classes[c].layers.size()) *
                         static_cast<double>(plan.classes[c].stride);
        }
        plan.classes[c].effective_weight = weights[c];
    }

    std::vector<bool> active(num_classes, true);
    std::vector<std::size_t> slots(num_classes, 0);
    std::vector<double> remainders(num_classes, 0.0);

    for (std::size_t iter = 0; iter <= num_classes; ++iter) {
        double max_w = 0.0;
        for (std::size_t c = 0; c < num_classes; ++c) {
            if (active[c] && weights[c] > max_w) {
                max_w = weights[c];
            }
        }
        if (!(max_w > 0.0)) {
            break;
        }
        double w_sum = 0.0;
        for (std::size_t c = 0; c < num_classes; ++c) {
            if (active[c]) {
                w_sum += weights[c] / max_w;
            }
        }
        if (!(w_sum > 0.0)) {
            break;
        }
        bool demoted_any = false;
        std::size_t worst_c = SIZE_MAX;
        double worst_ratio = 2.0;

        for (std::size_t c = 0; c < num_classes; ++c) {
            if (!active[c]) {
                slots[c] = 0;
                remainders[c] = 0.0;
                continue;
            }
            const auto & cls = plan.classes[c];
            const std::size_t max_cap = capacity_mul(cls.layers.size(), cls.experts_per_layer);
            const double frac = (weights[c] / max_w) / w_sum;
            const double exact_budget = static_cast<double>(rc.budget) * frac;
            std::size_t share_budget = 0;
            if (frac >= 1.0) {
                share_budget = rc.budget;
            } else {
                const double floored = std::floor(exact_budget);
                if (!(floored > 0.0)) {
                    share_budget = 0;
                } else if (floored >= static_cast<double>(rc.budget)) {
                    share_budget = rc.budget;
                } else {
                    share_budget = std::min(rc.budget, static_cast<std::size_t>(floored));
                }
            }
            const std::size_t n = max_slots_fitting_budget(cls.key, share_budget, max_cap, role_align);
            slots[c] = n;
            const double exact_slots = exact_budget / static_cast<double>(cls.stride);
            remainders[c] = std::max(0.0, exact_slots - static_cast<double>(n));
            if (n < cls.max_top_k) {
                const double ratio = static_cast<double>(n) / static_cast<double>(cls.max_top_k);
                if (ratio < worst_ratio) {
                    worst_ratio = ratio;
                    worst_c = c;
                }
            }
        }
        if (worst_c != SIZE_MAX) {
            active[worst_c] = false;
            slots[worst_c] = 0;
            demoted_any = true;
        }
        if (!demoted_any) {
            break;
        }
    }

    // Compute used bytes and pack leftover bytes via largest-remainder greedy pass.
    std::size_t used_bytes = 0;
    double max_active_w = 0.0;
    for (std::size_t c = 0; c < num_classes; ++c) {
        if (active[c]) {
            used_bytes = capacity_add(used_bytes, class_bytes_for_slots(plan.classes[c].key, slots[c], role_align));
            if (weights[c] > max_active_w) {
                max_active_w = weights[c];
            }
        }
    }
    while (used_bytes < rc.budget) {
        const std::size_t rem_bytes = rc.budget - used_bytes;
        std::size_t best_c = SIZE_MAX;
        double best_score = -1.0;
        for (std::size_t c = 0; c < num_classes; ++c) {
            if (!active[c]) {
                continue;
            }
            const auto & cls = plan.classes[c];
            const std::size_t max_cap = capacity_mul(cls.layers.size(), cls.experts_per_layer);
            if (slots[c] >= max_cap) {
                continue;
            }
            const std::size_t cur_b = class_bytes_for_slots(cls.key, slots[c], role_align);
            const std::size_t nxt_b = class_bytes_for_slots(cls.key, slots[c] + 1, role_align);
            if (nxt_b - cur_b <= rem_bytes) {
                const double norm_w = max_active_w > 0.0 ? (weights[c] / max_active_w) : 0.0;
                const double score = remainders[c] > 0.0
                    ? remainders[c] + 1.0
                    : norm_w / static_cast<double>(std::max<std::size_t>(1, slots[c] * cls.stride));
                if (score > best_score) {
                    best_score = score;
                    best_c = c;
                }
            }
        }
        if (best_c == SIZE_MAX) {
            break;
        }
        const std::size_t cur_b = class_bytes_for_slots(plan.classes[best_c].key, slots[best_c], role_align);
        const std::size_t nxt_b = class_bytes_for_slots(plan.classes[best_c].key, slots[best_c] + 1, role_align);
        ++slots[best_c];
        remainders[best_c] = 0.0;
        used_bytes = capacity_add(used_bytes, nxt_b - cur_b);
    }

    // Finalize class plans and distribute per-layer soft targets within each active class.
    for (std::size_t c = 0; c < num_classes; ++c) {
        auto & cls = plan.classes[c];
        if (!active[c] || slots[c] < cls.max_top_k) {
            cls.fallback_to_bank = true;
            cls.slots = 0;
            cls.bytes = 0;
            ++plan.fallback_classes;
            continue;
        }
        cls.fallback_to_bank = false;
        cls.slots = slots[c];
        cls.role_offsets = compute_class_role_offsets(cls.key, cls.slots, cls.bytes, role_align);
        plan.total_slots = capacity_add(plan.total_slots, cls.slots);
        plan.total_bytes = capacity_add(plan.total_bytes, cls.bytes);
        ++plan.active_classes;
        plan.max_active_class_slots = std::max(plan.max_active_class_slots, cls.slots);

        for (const auto layer : cls.layers) {
            plan.layers[layer].target = 0;
        }
        std::size_t remaining = cls.slots;
        while (remaining > 0) {
            const std::size_t before = remaining;
            for (const auto layer : cls.layers) {
                auto & lp = plan.layers[layer];
                if (lp.target < lp.top_k) {
                    ++lp.target;
                    if (--remaining == 0) {
                        break;
                    }
                }
            }
            if (remaining == before) {
                break;
            }
        }
    }

    if (plan.active_classes == 0 || plan.total_slots == 0 || plan.total_bytes > rc.budget) {
        throw Error(Failure::insufficient_budget,
                    "shared SlotPool budget " + std::to_string(rc.budget) +
                    " bytes cannot fit any BankClass with >= top_k slots");
    }
    return plan;
}

std::string slot_pool_plan_json(const SlotPoolPlan & plan) {
    std::ostringstream out;
    out << "{\"policy\":\"" << cs_policy_name(plan.policy) << "\""
        << ",\"total_slots\":" << plan.total_slots
        << ",\"total_bytes\":" << plan.total_bytes
        << ",\"active_classes\":" << plan.active_classes
        << ",\"fallback_classes\":" << plan.fallback_classes
        << ",\"max_active_class_slots\":" << plan.max_active_class_slots
        << ",\"classes\":[";
    for (std::size_t i = 0; i < plan.classes.size(); ++i) {
        const auto & c = plan.classes[i];
        if (i) out << ",";
        out << "{\"class_id\":" << c.class_id
            << ",\"layout\":\"" << expert_layout_name(c.key.layout) << "\""
            << ",\"layers\":" << c.layers.size()
            << ",\"stride\":" << c.stride
            << ",\"slots\":" << c.slots
            << ",\"bytes\":" << c.bytes
            << ",\"fallback_to_bank\":" << (c.fallback_to_bank ? "true" : "false")
            << ",\"role_types\":[\"" << (c.key.role_bytes[0] ? ggml_type_name(c.key.role_types[0]) : "none") << "\",\""
            << (c.key.role_bytes[1] ? ggml_type_name(c.key.role_types[1]) : "none") << "\",\""
            << (c.key.role_bytes[2] ? ggml_type_name(c.key.role_types[2]) : "none") << "\"]"
            << ",\"role_bytes\":[" << c.key.role_bytes[0] << ","
            << c.key.role_bytes[1] << "," << c.key.role_bytes[2] << "]}";
    }
    out << "]}";
    return out.str();
}

SlotPool::DecodeLease::~DecodeLease() noexcept {
    if (active_ && owner_) {
        if (!committed_) {
            owner_->rollback_decode_lease(*this);
        }
        active_ = false;
    }
}

SlotPool::DecodeLease::DecodeLease(DecodeLease && other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      layer_(other.layer_),
      class_id_(other.class_id_),
      class_slots_(other.class_slots_),
      count_(other.count_),
      pool_role_ptrs_(other.pool_role_ptrs_),
      expert_ids_(std::move(other.expert_ids_)),
      phys_slots_(std::move(other.phys_slots_)),
      dest_ptrs_(std::move(other.dest_ptrs_)),
      already_ready_(std::move(other.already_ready_)),
      miss_was_ghost_(std::move(other.miss_was_ghost_)),
      active_(std::exchange(other.active_, false)),
      committed_(std::exchange(other.committed_, false)) {}

void SlotPool::DecodeLease::commit() noexcept {
    if (active_ && !committed_ && owner_) {
        owner_->commit_decode_lease(*this);
        committed_ = true;
        active_ = false;
    }
}

SlotPool::PrefetchLease::~PrefetchLease() noexcept {
    rollback();
}

SlotPool::PrefetchLease::PrefetchLease(PrefetchLease && other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      layer_(other.layer_),
      expert_(other.expert_),
      class_id_(other.class_id_),
      phys_slot_(std::exchange(other.phys_slot_, SIZE_MAX)),
      dest_ptrs_(other.dest_ptrs_),
      active_(std::exchange(other.active_, false)),
      committed_(std::exchange(other.committed_, false)),
      mark_probation_(other.mark_probation_),
      is_demand_retain_(other.is_demand_retain_),
      is_warmer_(other.is_warmer_) {}

SlotPool::PrefetchLease & SlotPool::PrefetchLease::operator=(PrefetchLease && other) noexcept {
    if (this != &other) {
        rollback();
        owner_ = std::exchange(other.owner_, nullptr);
        layer_ = other.layer_;
        expert_ = other.expert_;
        class_id_ = other.class_id_;
        phys_slot_ = std::exchange(other.phys_slot_, SIZE_MAX);
        dest_ptrs_ = other.dest_ptrs_;
        active_ = std::exchange(other.active_, false);
        committed_ = std::exchange(other.committed_, false);
        mark_probation_ = other.mark_probation_;
        is_demand_retain_ = other.is_demand_retain_;
        is_warmer_ = other.is_warmer_;
    }
    return *this;
}

void SlotPool::PrefetchLease::commit(std::uint64_t ready_fence) noexcept {
    if (active_ && !committed_ && owner_) {
        owner_->commit_prefetch_lease(*this, ready_fence);
        committed_ = true;
        active_ = false;
    }
}

void SlotPool::PrefetchLease::rollback() noexcept {
    if (active_ && !committed_ && owner_) {
        owner_->rollback_prefetch_lease(*this);
        active_ = false;
    }
}

SlotPool::ReadPinLease::~ReadPinLease() noexcept {
    release();
}

SlotPool::ReadPinLease::ReadPinLease(ReadPinLease && other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      class_id_(other.class_id_),
      phys_slot_(std::exchange(other.phys_slot_, SIZE_MAX)),
      active_(std::exchange(other.active_, false)) {}

SlotPool::ReadPinLease & SlotPool::ReadPinLease::operator=(ReadPinLease && other) noexcept {
    if (this != &other) {
        release();
        owner_ = std::exchange(other.owner_, nullptr);
        class_id_ = other.class_id_;
        phys_slot_ = std::exchange(other.phys_slot_, SIZE_MAX);
        active_ = std::exchange(other.active_, false);
    }
    return *this;
}

void SlotPool::ReadPinLease::release() noexcept {
    if (active_ && owner_) {
        owner_->release_read_pin(*this);
        active_ = false;
    }
}

SlotPool::SlotPool(SlotPoolPlan plan, const std::shared_ptr<AllocationLedger> & ledger, bool pretouch)
    : plan_(std::move(plan)) {
    classes_.resize(plan_.classes.size());
    for (std::size_t c = 0; c < plan_.classes.size(); ++c) {
        const auto & cp = plan_.classes[c];
        auto & cs = classes_[c];
        cs.stats.class_id = cp.class_id;
        cs.stats.layers = cp.layers.size();
        cs.stats.slots = cp.slots;
        cs.stats.stride = cp.stride;
        cs.stats.bytes = cp.bytes;
        cs.stats.fallback_to_bank = cp.fallback_to_bank;
        if (!cp.fallback_to_bank && cp.bytes > 0) {
            const std::size_t base_align =
                (plan_.domain == SlotMemoryDomain::host_hs) ? runtime_host_page_size() : allocation_alignment;
            const std::size_t align = std::max(base_align, cp.bytes >= (2u << 20) ? (2u << 20) : base_align);
            // AllocationLedger::allocate_aligned applies compaction-safe 2 MiB MADV_HUGEPAGE.
            cs.memory = ledger->allocate_aligned(cp.bytes, align);
            cs.entries.resize(cp.slots);
            if (pretouch && cs.memory.data() && cs.memory.size() > 0) {
                auto * p = static_cast<volatile unsigned char *>(cs.memory.data());
                constexpr std::size_t step = 4096;
                for (std::size_t off = 0; off < cs.memory.size(); off += step) {
                    p[off] = 0;
                }
                p[cs.memory.size() - 1] = 0;
                pretouched_ = true;
            }
            stats_.slots += cp.slots;
            stats_.bytes += cs.memory.size();
        }
    }
    layers_.reserve(plan_.layers.size());
    for (const auto & lp : plan_.layers) {
        layers_.push_back({
            std::vector<std::size_t>(lp.experts, missing),
            std::vector<std::size_t>(lp.experts, missing),
            std::vector<std::size_t>(lp.experts, missing),
            0,
        });
    }
}

void SlotPool::set_fence_wait_callback(SlotFenceWaitFn fn, void * user_data) noexcept {
    std::lock_guard lock(mutex_);
    fence_wait_fn_ = fn;
    fence_wait_data_ = user_data;
}

bool SlotPool::supports_layer(std::size_t layer) const {
    if (layer >= plan_.layers.size()) {
        return false;
    }
    const auto cid = plan_.layers[layer].class_id;
    return cid < plan_.classes.size() && !plan_.classes[cid].fallback_to_bank && plan_.classes[cid].slots > 0;
}

unsigned char * SlotPool::role_ptr(std::size_t class_id, std::size_t slot, Role role) const {
    const auto & cp = plan_.classes[class_id];
    const auto & cs = classes_[class_id];
    const auto r = static_cast<std::size_t>(role);
    if (cp.key.role_bytes[r] == 0) {
        return nullptr;
    }
    return static_cast<unsigned char *>(cs.memory.data()) + cp.role_offsets[r] + slot * cp.key.role_bytes[r];
}

void SlotPool::record_ghost(ClassState & cls, std::size_t layer, std::size_t expert) noexcept {
    cls.ghost[cls.ghost_head] = {layer, expert};
    cls.ghost_head = (cls.ghost_head + 1) % ghost_capacity;
}

bool SlotPool::consume_ghost_hit(ClassState & cls, std::size_t layer, std::size_t expert) noexcept {
    for (auto & g : cls.ghost) {
        if (g.layer == layer && g.expert == expert) {
            g.layer = missing;
            g.expert = 0;
            ++cls.stats.ghost_hits;
            return true;
        }
    }
    return false;
}

bool SlotPool::contains_locked(std::size_t layer, std::size_t expert) const {
    if (layer >= layers_.size() || expert >= layers_[layer].slots.size()) {
        return false;
    }
    const auto slot = layers_[layer].slots[expert];
    if (slot == missing) {
        return false;
    }
    const auto cid = plan_.layers[layer].class_id;
    const auto st = classes_[cid].entries[slot].state;
    return st == SlotState::ready || st == SlotState::pinned;
}

bool SlotPool::contains(std::size_t layer, std::size_t expert) const {
    std::lock_guard lock(mutex_);
    return contains_locked(layer, expert);
}

bool SlotPool::contains_or_inflight(std::size_t layer, std::size_t expert) const {
    if (layer >= layers_.size() || expert >= layers_[layer].slots.size()) {
        return false;
    }
    std::lock_guard lock(mutex_);
    return contains_locked(layer, expert) ||
           layers_[layer].prefetch_reading[expert] != missing ||
           layers_[layer].demand_reading[expert] != missing;
}

std::size_t SlotPool::cold_budget_slots(std::size_t layer) const noexcept {
    if (!supports_layer(layer)) {
        return 0;
    }
    const auto cid = plan_.layers[layer].class_id;
    const auto & cp = plan_.classes[cid];
    const std::size_t class_cap = (plan_.policy == CsPolicy::fixed) ? plan_.layers[layer].target : cp.slots;
    if (class_cap <= cp.max_top_k) {
        return 0;
    }
    if (demand_cold_warm_tiering_) {
        return std::min<std::size_t>(class_cap, std::max<std::size_t>(cp.max_top_k, class_cap / 5));
    }
    return std::min<std::size_t>(32, std::max<std::size_t>(1, (class_cap - cp.max_top_k) / 6));
}

bool SlotPool::copy(std::size_t layer, std::size_t expert, Role role, void * destination,
                    std::size_t bytes) {
    bool is_primary = (role == Role::gate);
    if (layer < plan_.layers.size()) {
        const auto lcid = plan_.layers[layer].class_id;
        if (lcid < plan_.classes.size()) {
            const auto & rb = plan_.classes[lcid].key.role_bytes;
            const Role first_role = rb[0] > 0 ? Role::gate : (rb[1] > 0 ? Role::up : Role::down);
            is_primary = (role == first_role);
        }
    }
    std::size_t cid = 0;
    std::size_t slot = missing;
    const unsigned char * src = nullptr;
    std::uint64_t pending_fence = 0;
    SlotFenceWaitFn wait_fn = nullptr;
    void * wait_data = nullptr;
    {
        std::unique_lock lock(mutex_);
        bool waited_p2 = false;
        if (supports_layer(layer) && layer < layers_.size() && expert < layers_[layer].prefetch_reading.size() &&
            layers_[layer].prefetch_reading[expert] != missing) {
            waited_p2 = true;
            ++prefetch_inflight_waits_;
            ready_cv_.wait(lock, [&] {
                return layers_[layer].prefetch_reading[expert] == missing;
            });
        }
        if (is_primary) {
            ++stats_.requests;
            if (layer < plan_.layers.size() && plan_.layers[layer].class_id < classes_.size()) {
                ++classes_[plan_.layers[layer].class_id].stats.requests;
            }
        }
        if (!supports_layer(layer) || !contains_locked(layer, expert)) {
            if (is_primary && layer < plan_.layers.size() && plan_.layers[layer].class_id < classes_.size()) {
                const auto lcid = plan_.layers[layer].class_id;
                auto & cls = classes_[lcid];
                cls.stats.miss_bytes += plan_.classes[lcid].stride;
                (void) consume_ghost_hit(cls, layer, expert);
            }
            return false;
        }
        cid = plan_.layers[layer].class_id;
        slot = layers_[layer].slots[expert];
        const auto r = static_cast<std::size_t>(role);
        if (r >= 3 || bytes != plan_.classes[cid].key.role_bytes[r]) {
            throw Error(Failure::invalid_group, "SlotPool role size differs from Bank layout");
        }
        auto & entry = classes_[cid].entries[slot];
        entry.warmed_unconsumed = false;
        if (entry.from_prefetch) {
            entry.from_prefetch = false;
            if (waited_p2) {
                ++prefetch_late_adopted_;
            } else {
                ++prefetch_timely_hits_;
            }
        }
        if (entry.probation) {
            entry.probation = false;
            if (classes_[cid].probation_count > 0) {
                --classes_[cid].probation_count;
            }
            ++prefetch_zerocopy_hits_;
            ++classes_[cid].stats.prefetch_hits;
            prefetch_zerocopy_bytes_ += plan_.classes[cid].stride;
        }
        pending_fence = entry.ready_fence;
        wait_fn = fence_wait_fn_;
        wait_data = fence_wait_data_;
        entry.state = SlotState::pinned;
        ++entry.pin_count;
        if (is_primary) {
            ++stats_.hits;
            ++classes_[cid].stats.hits;
            entry.last_use = ++clock_;
        }
        stats_.hit_bytes += bytes;
        src = role_ptr(cid, slot, role);
    }
    auto unpin = [&](bool clear_fence) noexcept {
        std::lock_guard lock(mutex_);
        auto & entry = classes_[cid].entries[slot];
        if (clear_fence && entry.ready_fence == pending_fence) {
            entry.ready_fence = 0;
        }
        if (entry.pin_count > 0) {
            --entry.pin_count;
        }
        if (entry.pin_count == 0 && entry.state == SlotState::pinned) {
            entry.state = SlotState::ready;
        }
    };
    if (pending_fence != 0) {
        if (!wait_fn) {
            unpin(false);
            throw Error(Failure::unsupported,
                        "SlotPool async readiness fence set without a fence wait callback");
        }
        if (!wait_fn(pending_fence, wait_data)) {
            unpin(false);
            throw Error(Failure::compute, "SlotPool async readiness fence wait failed");
        }
    }
    std::memcpy(destination, src, bytes);
    unpin(pending_fence != 0);
    return true;
}

void SlotPool::set_demand_cold_warm_tiering(bool enabled) noexcept {
    std::lock_guard lock(mutex_);
    demand_cold_warm_tiering_ = enabled;
}

bool SlotPool::hint_demote_to_cold(std::size_t layer, std::size_t expert) noexcept {
    if (!supports_layer(layer) || layer >= layers_.size() || expert >= layers_[layer].slots.size()) {
        return false;
    }
    std::lock_guard lock(mutex_);
    if (!contains_locked(layer, expert)) {
        return false;
    }
    const auto cid = plan_.layers[layer].class_id;
    const auto slot = layers_[layer].slots[expert];
    auto & cls = classes_[cid];
    auto & entry = cls.entries[slot];
    if (entry.state != SlotState::ready || entry.pin_count > 0) {
        return false;
    }
    if (!entry.probation) {
        entry.probation = true;
        ++cls.probation_count;
    }
    // probation_epoch = 0 marks this slot as immediately stale Cold (reclaimed before Warm).
    entry.probation_epoch = 0;
    return true;
}

bool SlotPool::hint_promote_to_warm(std::size_t layer, std::size_t expert) noexcept {
    if (!supports_layer(layer) || layer >= layers_.size() || expert >= layers_[layer].slots.size()) {
        return false;
    }
    std::lock_guard lock(mutex_);
    if (!contains_locked(layer, expert)) {
        return false;
    }
    const auto cid = plan_.layers[layer].class_id;
    const auto slot = layers_[layer].slots[expert];
    auto & cls = classes_[cid];
    auto & entry = cls.entries[slot];
    if (entry.state != SlotState::ready) {
        return false;
    }
    if (entry.probation) {
        entry.probation = false;
        if (cls.probation_count > 0) {
            --cls.probation_count;
        }
    }
    entry.last_use = ++clock_;
    return true;
}

std::size_t SlotPool::select_victim_locked(std::size_t class_id, std::size_t layer) const {
    const auto & lp = plan_.layers[layer];
    const auto & cls = classes_[class_id];
    const bool fixed = (plan_.policy == CsPolicy::fixed);
    const std::size_t first = fixed ? lp.first_slot : 0;
    const std::size_t end = fixed ? first + lp.target : cls.entries.size();
    // Protect in-window speculative prefetches (d=1..3 plus margin) from premature
    // cannibalization by P0 at layer l before layers l+1..l+d consume them;
    // stale unconsumed probation slots (age > 4 decode groups) or CS-demoted redundant copies
    // (probation_epoch == 0) are still evicted FIRST.
    constexpr std::uint64_t probation_grace_epochs = 4;

    // Priority 0: free slot;
    // Priority 0.5: unconsumed background-warmed slot (never outlives a genuinely used expert);
    // Priority 1: oldest STALE/demoted Cold (probation) slot;
    // Priority 2 (when demand_cold_warm_tiering_ and Cold exceeds 20% cap): oldest fresh Cold slot
    //             so 1-hit NVMe scans never evict Warm CPU experts;
    // Priority 3: Warm (proven ready) LRU slot;
    // Priority 4 (mandatory fallback): oldest fresh Cold slot (guarantees no deadlock).
    std::size_t warmed_victim = missing;
    std::size_t stale_prob_victim = missing;
    std::size_t fresh_prob_victim = missing;
    int best_fresh_prob_prio = -1;
    std::size_t victim = missing;
    int best_priority = -1;
    const auto & cp = plan_.classes[class_id];
    const std::size_t fair_share = (!fixed && !cp.layers.empty())
        ? std::max<std::size_t>(lp.target, cp.slots / cp.layers.size())
        : lp.target;
    const bool cur_at_or_over_target = (!fixed && fair_share > 0 && layers_[layer].occupied >= fair_share);
    for (std::size_t slot = first; slot < end; ++slot) {
        const auto & entry = cls.entries[slot];
        if (entry.state == SlotState::reading || entry.state == SlotState::pinned || entry.pin_count > 0) {
            continue;
        }
        if (entry.state == SlotState::free || entry.layer == missing) {
            return slot;
        }
        if (entry.warmed_unconsumed) {
            if (warmed_victim == missing) {
                warmed_victim = slot;
            }
            continue;
        }
        if (entry.probation) {
            if (demand_cold_warm_tiering_) {
                // Under demand Cold/Warm 2Q tiering:
                // - probation_epoch == 0 marks an exclusive-demoted VRAM copy -> reclaim FIRST (stale).
                // - probation_epoch > 0 is a normal Cold demand expert -> keep in the 20% Cold LRU
                //   queue (surviving across full multi-layer tokens!) until Cold reaches cold_cap,
                //   preferring over-quota donor layers / self-eviction to prevent cross-layer LRU thrash.
                if (entry.probation_epoch == 0) {
                    if (stale_prob_victim == missing || entry.last_use < cls.entries[stale_prob_victim].last_use) {
                        stale_prob_victim = slot;
                    }
                } else {
                    const bool donor = (!fixed && fair_share > 0 &&
                                        layers_[entry.layer].occupied > fair_share);
                    const bool same_layer_cap = (entry.layer == layer && cur_at_or_over_target);
                    const int p = donor ? 2 : (same_layer_cap ? 1 : 0);
                    if (fresh_prob_victim == missing || p > best_fresh_prob_prio ||
                        (p == best_fresh_prob_prio && entry.last_use < cls.entries[fresh_prob_victim].last_use)) {
                        best_fresh_prob_prio = p;
                        fresh_prob_victim = slot;
                    }
                }
                continue;
            }
            const std::uint64_t age = decode_group_epoch_ >= entry.probation_epoch
                ? (decode_group_epoch_ - entry.probation_epoch) : 0;
            if (entry.probation_epoch == 0 || age > probation_grace_epochs) {
                if (stale_prob_victim == missing || entry.last_use < cls.entries[stale_prob_victim].last_use) {
                    stale_prob_victim = slot;
                }
            } else {
                if (fresh_prob_victim == missing || entry.last_use < cls.entries[fresh_prob_victim].last_use) {
                    fresh_prob_victim = slot;
                }
            }
            continue;
        }
        const bool same_layer = (entry.layer == layer);
        const std::size_t my_share = demand_cold_warm_tiering_ ? fair_share : lp.target;
        const std::size_t ent_share = demand_cold_warm_tiering_ ? fair_share : plan_.layers[entry.layer].target;
        const bool needs_share = (layers_[layer].occupied < my_share);
        const bool donor = (layers_[entry.layer].occupied > ent_share);
        const int priority = donor ? 2 : (same_layer ? 1 : 0);
        if (!fixed && !needs_share && !same_layer && !donor) {
            continue;
        }
        if (priority > best_priority ||
            (priority == best_priority && entry.last_use < cls.entries[victim].last_use)) {
            best_priority = priority;
            victim = slot;
        }
    }
    if (warmed_victim != missing) {
        return warmed_victim;
    }
    if (stale_prob_victim != missing) {
        return stale_prob_victim;
    }
    if (demand_cold_warm_tiering_ && fresh_prob_victim != missing) {
        const std::size_t span = end - first;
        const std::size_t cold_cap = std::min<std::size_t>(
            span, std::max<std::size_t>(plan_.classes[class_id].max_top_k, span / 5));
        const std::size_t warm_cap = span > cold_cap ? (span - cold_cap) : 0;
        std::size_t ready_warm = 0;
        for (std::size_t slot = first; slot < end; ++slot) {
            const auto & e = cls.entries[slot];
            if ((e.state == SlotState::ready || e.state == SlotState::pinned) && !e.probation) {
                ++ready_warm;
            }
        }
        // Pool has no free slots here, so ready_warm + probation + reading == span == warm_cap + cold_cap.
        // Thus ready_warm <= warm_cap iff Cold (including in-flight demand reads) is at/above cold_cap:
        // - ready_warm <= warm_cap: protect Warm (~80%), evict oldest Cold (fresh_prob_victim).
        // - ready_warm > warm_cap (e.g. post-prefill): evict oldest Warm so Cold preserves its ~20% queue.
        if (best_fresh_prob_prio > 0 || ready_warm <= warm_cap) {
            return fresh_prob_victim;
        }
    }
    if (victim == missing && !fixed) {
        for (std::size_t slot = first; slot < end; ++slot) {
            const auto & entry = cls.entries[slot];
            if (entry.state != SlotState::ready || entry.pin_count > 0 || entry.probation) {
                continue;
            }
            if (victim == missing || entry.last_use < cls.entries[victim].last_use) {
                victim = slot;
            }
        }
    }
    return victim != missing ? victim : fresh_prob_victim;
}

std::size_t SlotPool::select_prefetch_victim_locked(std::size_t class_id, std::size_t layer,
                                                    bool probation_only) const {
    const auto & lp = plan_.layers[layer];
    const auto & cp = plan_.classes[class_id];
    const auto & cls = classes_[class_id];
    const bool fixed = (plan_.policy == CsPolicy::fixed);
    const std::size_t first = fixed ? lp.first_slot : 0;
    const std::size_t end = fixed ? first + lp.target : cls.entries.size();
    constexpr std::uint64_t probation_grace_epochs = 4;

    if (demand_cold_warm_tiering_) {
        // Host HS Cold/Warm tiering: NEVER evict Warm slots (probation_only is mandatory).
        // Prefer: free slot -> stale/non-fresh-prefetch Cold (ranked by donor > same_layer > global
        // using per-layer fair-share eviction) -> oldest fresh-prefetch Cold.
        const std::size_t fair_share = (!fixed && !cp.layers.empty())
            ? std::max<std::size_t>(lp.target, cp.slots / cp.layers.size())
            : lp.target;
        std::size_t stale_victim = missing;
        int stale_prio = -1;
        std::size_t fresh_pf_victim = missing;
        int fresh_pf_prio = -1;
        for (std::size_t slot = first; slot < end; ++slot) {
            const auto & entry = cls.entries[slot];
            if (entry.state == SlotState::reading || entry.state == SlotState::pinned || entry.pin_count > 0) {
                continue;
            }
            if (entry.state == SlotState::free || entry.layer == missing) {
                return slot;
            }
            if (!entry.probation) {
                continue; // Strictly protect Warm slots!
            }
            int prio = 0;
            if (!fixed) {
                if (layers_[entry.layer].occupied > fair_share) {
                    prio = 2;
                } else if (entry.layer == layer) {
                    prio = 1;
                }
            }
            const std::uint64_t age = decode_group_epoch_ >= entry.probation_epoch
                ? (decode_group_epoch_ - entry.probation_epoch) : 0;
            const bool is_fresh_pf = entry.from_prefetch && entry.probation_epoch > 0 && age <= probation_grace_epochs;
            if (!is_fresh_pf) {
                // Demoted CS copies (probation_epoch == 0) get top priority boost (+3).
                const int eff_prio = prio + (entry.probation_epoch == 0 ? 3 : 0);
                if (stale_victim == missing || eff_prio > stale_prio ||
                    (eff_prio == stale_prio && entry.last_use < cls.entries[stale_victim].last_use)) {
                    stale_victim = slot;
                    stale_prio = eff_prio;
                }
            } else {
                if (fresh_pf_victim == missing || prio > fresh_pf_prio ||
                    (prio == fresh_pf_prio && entry.last_use < cls.entries[fresh_pf_victim].last_use)) {
                    fresh_pf_victim = slot;
                    fresh_pf_prio = prio;
                }
            }
        }
        return stale_victim != missing ? stale_victim : fresh_pf_victim;
    }

    std::size_t stale_prob_victim = missing;
    std::size_t fresh_prob_victim = missing;
    std::size_t cold_victim = missing;
    for (std::size_t slot = first; slot < end; ++slot) {
        const auto & entry = cls.entries[slot];
        if (entry.state == SlotState::reading || entry.state == SlotState::pinned || entry.pin_count > 0) {
            continue;
        }
        if (entry.state == SlotState::free || entry.layer == missing) {
            return slot;
        }
        if (entry.probation) {
            const std::uint64_t age = decode_group_epoch_ >= entry.probation_epoch
                ? (decode_group_epoch_ - entry.probation_epoch) : 0;
            if (age > probation_grace_epochs) {
                if (stale_prob_victim == missing || entry.last_use < cls.entries[stale_prob_victim].last_use) {
                    stale_prob_victim = slot;
                }
            } else {
                if (fresh_prob_victim == missing || entry.last_use < cls.entries[fresh_prob_victim].last_use) {
                    fresh_prob_victim = slot;
                }
            }
        } else if (!probation_only) {
            if (cold_victim == missing || entry.last_use < cls.entries[cold_victim].last_use) {
                cold_victim = slot;
            }
        }
    }
    if (stale_prob_victim != missing) {
        return stale_prob_victim;
    }
    if (!probation_only && cold_victim != missing) {
        return cold_victim;
    }
    return fresh_prob_victim;
}

void SlotPool::retain(std::size_t layer, std::size_t expert,
                      const std::array<const void *, 3> & blocks) {
    if (!supports_layer(layer)) {
        return;
    }
    if (layer >= layers_.size() || expert >= layers_[layer].slots.size()) {
        throw Error(Failure::out_of_range, "SlotPool layer or expert lies outside the model");
    }
    const auto cid = plan_.layers[layer].class_id;
    std::size_t slot = missing;
    std::array<unsigned char *, 3> dsts{};
    {
        std::lock_guard lock(mutex_);
        if (contains_locked(layer, expert) ||
            layers_[layer].prefetch_reading[expert] != missing ||
            layers_[layer].demand_reading[expert] != missing) {
            return;
        }
        slot = select_victim_locked(cid, layer);
        if (slot == missing) {
            return;
        }
        auto & cls = classes_[cid];
        auto & old = cls.entries[slot];
        if (old.state == SlotState::ready && old.layer != missing) {
            layers_[old.layer].slots[old.expert] = missing;
            --layers_[old.layer].occupied;
            if (old.probation && cls.probation_count > 0) {
                --cls.probation_count;
                ++prefetch_probation_evictions_;
                ++cls.stats.probation_evictions;
            }
            ++stats_.evictions;
            ++cls.stats.evictions;
            record_ghost(cls, old.layer, old.expert);
        }
        old = {layer, expert, 0, SlotState::reading, false, 0, 0, 0, false};
        layers_[layer].demand_reading[expert] = slot;
        for (std::size_t r = 0; r < 3; ++r) {
            dsts[r] = role_ptr(cid, slot, roles[r]);
        }
    }
    const auto & sizes = plan_.classes[cid].key.role_bytes;
    for (std::size_t r = 0; r < 3; ++r) {
        if (sizes[r] > 0) {
            std::memcpy(dsts[r], blocks[r], sizes[r]);
        }
    }
    {
        std::lock_guard lock(mutex_);
        auto & entry = classes_[cid].entries[slot];
        entry = {layer, expert, ++clock_, SlotState::ready, false, 0, 0, 0, false, false};
        layers_[layer].demand_reading[expert] = missing;
        layers_[layer].slots[expert] = slot;
        ++layers_[layer].occupied;
    }
    ready_cv_.notify_all();
}

SlotPool::PrefetchLease SlotPool::acquire_prefetch_slot(std::size_t layer, std::size_t expert) {
    PrefetchLease lease;
    if (!supports_layer(layer)) {
        return lease;
    }
    if (layer >= layers_.size() || expert >= layers_[layer].slots.size()) {
        return lease;
    }
    std::lock_guard lock(mutex_);
    if (contains_locked(layer, expert) ||
        layers_[layer].prefetch_reading[expert] != missing ||
        layers_[layer].demand_reading[expert] != missing) {
        return lease;
    }
    const auto cid = plan_.layers[layer].class_id;
    const auto & cp = plan_.classes[cid];
    auto & cls = classes_[cid];
    const std::size_t class_cap = (plan_.policy == CsPolicy::fixed) ? plan_.layers[layer].target : cp.slots;
    if (class_cap <= cp.max_top_k) {
        // Class barely fits one active decode group; never steal slots for speculative prefetch.
        return lease;
    }
    const bool host_hs_domain = (plan_.domain == SlotMemoryDomain::host_hs);
    const std::size_t max_prob = demand_cold_warm_tiering_
        ? std::min<std::size_t>(class_cap, std::max<std::size_t>(cp.max_top_k, class_cap / 5))
        : std::min<std::size_t>(32, std::max<std::size_t>(1, (class_cap - cp.max_top_k) / 6));
    // In Host HS domain (whether Cold-CPU tiering is ON or OFF), P2 speculative prefetch
    // must NEVER evict non-probation demand slots (only free or existing probation slots).
    const bool probation_only = host_hs_domain || demand_cold_warm_tiering_ || (cls.probation_count >= max_prob);
    const auto slot = select_prefetch_victim_locked(cid, layer, probation_only);
    if (slot == missing) {
        return lease;
    }
    auto & old = cls.entries[slot];
    if (old.state == SlotState::ready && old.layer != missing) {
        layers_[old.layer].slots[old.expert] = missing;
        --layers_[old.layer].occupied;
        if (old.probation && cls.probation_count > 0) {
            --cls.probation_count;
            ++prefetch_probation_evictions_;
            ++cls.stats.probation_evictions;
        }
        ++stats_.evictions;
        ++cls.stats.evictions;
        record_ghost(cls, old.layer, old.expert);
    }
    old = {layer, expert, 0, SlotState::reading, true, 0, 0, 0, true};
    layers_[layer].prefetch_reading[expert] = slot;
    ++prefetch_direct_admitted_;

    lease.owner_ = this;
    lease.layer_ = layer;
    lease.expert_ = expert;
    lease.class_id_ = cid;
    lease.phys_slot_ = slot;
    lease.dest_ptrs_ = {
        role_ptr(cid, slot, Role::gate),
        role_ptr(cid, slot, Role::up),
        role_ptr(cid, slot, Role::down),
    };
    lease.active_ = true;
    lease.committed_ = false;
    lease.mark_probation_ = true;
    return lease;
}

SlotPool::PrefetchLease SlotPool::acquire_retain_slot(std::size_t layer, std::size_t expert,
                                                      bool prefer_warm) {
    PrefetchLease lease;
    if (!supports_layer(layer)) {
        return lease;
    }
    if (layer >= layers_.size() || expert >= layers_[layer].slots.size()) {
        return lease;
    }
    std::lock_guard lock(mutex_);
    if (contains_locked(layer, expert) ||
        layers_[layer].prefetch_reading[expert] != missing ||
        layers_[layer].demand_reading[expert] != missing) {
        return lease;
    }
    const auto cid = plan_.layers[layer].class_id;
    const auto slot = select_victim_locked(cid, layer);
    if (slot == missing) {
        return lease;
    }
    auto & cls = classes_[cid];
    const bool ghost_hit = demand_cold_warm_tiering_ ? consume_ghost_hit(cls, layer, expert) : false;
    auto & old = cls.entries[slot];
    if (old.state == SlotState::ready && old.layer != missing) {
        layers_[old.layer].slots[old.expert] = missing;
        --layers_[old.layer].occupied;
        if (old.probation && cls.probation_count > 0) {
            --cls.probation_count;
            ++prefetch_probation_evictions_;
            ++cls.stats.probation_evictions;
        }
        ++stats_.evictions;
        ++cls.stats.evictions;
        record_ghost(cls, old.layer, old.expert);
    }
    old = {layer, expert, 0, SlotState::reading, false, 0, 0, 0, false};
    layers_[layer].demand_reading[expert] = slot;

    lease.owner_ = this;
    lease.layer_ = layer;
    lease.expert_ = expert;
    lease.class_id_ = cid;
    lease.phys_slot_ = slot;
    lease.dest_ptrs_ = {
        role_ptr(cid, slot, Role::gate),
        role_ptr(cid, slot, Role::up),
        role_ptr(cid, slot, Role::down),
    };
    lease.active_ = true;
    lease.committed_ = false;
    lease.mark_probation_ = demand_cold_warm_tiering_ && !ghost_hit && !prefer_warm;
    lease.is_demand_retain_ = true;
    lease.is_warmer_ = false;
    return lease;
}

SlotPool::PrefetchLease SlotPool::acquire_free_warm_slot(std::size_t layer, std::size_t expert) {
    PrefetchLease lease;
    if (!supports_layer(layer) || layer >= layers_.size() || expert >= layers_[layer].slots.size()) {
        return lease;
    }
    std::lock_guard lock(mutex_);
    if (contains_locked(layer, expert) ||
        layers_[layer].prefetch_reading[expert] != missing ||
        layers_[layer].demand_reading[expert] != missing) {
        return lease;
    }
    const auto cid = plan_.layers[layer].class_id;
    const auto & lp = plan_.layers[layer];
    auto & cls = classes_[cid];
    const bool fixed = (plan_.policy == CsPolicy::fixed);
    const std::size_t first = fixed ? lp.first_slot : 0;
    const std::size_t end = fixed ? (first + lp.target) : cls.entries.size();
    const std::size_t span = end > first ? (end - first) : 0;
    if (span == 0) {
        return lease;
    }
    std::size_t slot = missing;
    const std::size_t start_off = fixed ? 0 : (cls.free_hint % span);
    for (std::size_t i = 0; i < span; ++i) {
        const std::size_t idx = first + ((start_off + i) % span);
        const auto & e = cls.entries[idx];
        if (e.state == SlotState::free && e.pin_count == 0) {
            slot = idx;
            if (!fixed) {
                cls.free_hint = (idx - first + 1) % span;
            }
            break;
        }
    }
    if (slot == missing) {
        return lease; // Strictly 0 evictions!
    }
    cls.entries[slot] = {layer, expert, 0, SlotState::reading, false, 0, 0, 0, false};
    layers_[layer].prefetch_reading[expert] = slot;

    lease.owner_ = this;
    lease.layer_ = layer;
    lease.expert_ = expert;
    lease.class_id_ = cid;
    lease.phys_slot_ = slot;
    lease.dest_ptrs_ = {
        role_ptr(cid, slot, Role::gate),
        role_ptr(cid, slot, Role::up),
        role_ptr(cid, slot, Role::down),
    };
    lease.active_ = true;
    lease.committed_ = false;
    lease.mark_probation_ = false;
    lease.is_demand_retain_ = false;
    lease.is_warmer_ = true;
    return lease;
}

bool SlotPool::has_free_slot_for_layer(std::size_t layer) const noexcept {
    if (!supports_layer(layer) || layer >= layers_.size()) {
        return false;
    }
    std::lock_guard lock(mutex_);
    const auto cid = plan_.layers[layer].class_id;
    const auto & lp = plan_.layers[layer];
    const auto & cls = classes_[cid];
    const bool fixed = (plan_.policy == CsPolicy::fixed);
    const std::size_t first = fixed ? lp.first_slot : 0;
    const std::size_t end = fixed ? (first + lp.target) : cls.entries.size();
    const std::size_t span = end > first ? (end - first) : 0;
    if (span == 0) {
        return false;
    }
    const std::size_t start_off = fixed ? 0 : (cls.free_hint % span);
    for (std::size_t i = 0; i < span; ++i) {
        const std::size_t idx = first + ((start_off + i) % span);
        const auto & e = cls.entries[idx];
        if (e.state == SlotState::free && e.pin_count == 0) {
            return true;
        }
    }
    return false;
}

std::vector<SlotPool::StorageSpan> SlotPool::storage_spans() const {
    std::vector<StorageSpan> out;
    out.reserve(classes_.size());
    for (std::size_t c = 0; c < classes_.size(); ++c) {
        const auto & cs = classes_[c];
        if (cs.memory.data() && cs.memory.size() > 0) {
            out.push_back(StorageSpan{c, cs.memory.data(), cs.memory.size()});
        }
    }
    return out;
}

SlotPool::ReadPinLease SlotPool::try_pin_ready_read(
    std::size_t layer, std::size_t expert,
    std::array<const unsigned char *, 3> & out_ptrs,
    ReadPinFilterFn filter, void * filter_data) {
    ReadPinLease lease;
    out_ptrs = {nullptr, nullptr, nullptr};
    if (!supports_layer(layer) || layer >= layers_.size() || expert >= layers_[layer].slots.size()) {
        return lease;
    }
    std::unique_lock lock(mutex_);
    bool waited_p2 = false;
    if (layers_[layer].prefetch_reading[expert] != missing) {
        waited_p2 = true;
        ++prefetch_inflight_waits_;
        ready_cv_.wait(lock, [&] {
            return layers_[layer].prefetch_reading[expert] == missing;
        });
    }
    if (!contains_locked(layer, expert)) {
        return lease;
    }
    const auto cid = plan_.layers[layer].class_id;
    const auto slot = layers_[layer].slots[expert];
    auto & cls = classes_[cid];
    auto & entry = cls.entries[slot];
    if (entry.ready_fence != 0) {
        return lease; // Let copy() handle async readiness fence wait.
    }
    const std::array<const unsigned char *, 3> ptrs{
        role_ptr(cid, slot, Role::gate),
        role_ptr(cid, slot, Role::up),
        role_ptr(cid, slot, Role::down),
    };
    if (filter && !filter(ptrs, filter_data)) {
        return lease;
    }
    if (entry.from_prefetch) {
        entry.from_prefetch = false;
        if (waited_p2) {
            ++prefetch_late_adopted_;
        } else {
            ++prefetch_timely_hits_;
        }
    }
    if (entry.probation) {
        entry.probation = false;
        if (cls.probation_count > 0) {
            --cls.probation_count;
        }
        ++prefetch_zerocopy_hits_;
        ++cls.stats.prefetch_hits;
        prefetch_zerocopy_bytes_ += plan_.classes[cid].stride;
    }
    entry.warmed_unconsumed = false;
    entry.state = SlotState::pinned;
    ++entry.pin_count;
    entry.last_use = ++clock_;
    ++stats_.requests;
    ++cls.stats.requests;
    ++stats_.hits;
    ++cls.stats.hits;
    stats_.hit_bytes += plan_.classes[cid].stride;

    out_ptrs = ptrs;
    lease.owner_ = this;
    lease.class_id_ = cid;
    lease.phys_slot_ = slot;
    lease.active_ = true;
    return lease;
}

void SlotPool::release_read_pin(ReadPinLease & lease) noexcept {
    bool became_evictable = false;
    {
        std::lock_guard lock(mutex_);
        if (lease.class_id_ >= classes_.size()) {
            return;
        }
        auto & cls = classes_[lease.class_id_];
        if (lease.phys_slot_ >= cls.entries.size()) {
            return;
        }
        auto & entry = cls.entries[lease.phys_slot_];
        if (entry.pin_count > 0) {
            --entry.pin_count;
        }
        if (entry.pin_count == 0 && entry.state == SlotState::pinned) {
            entry.state = SlotState::ready;
            became_evictable = true;
        }
    }
    if (became_evictable) {
        ready_cv_.notify_all();
    }
}

void SlotPool::commit_prefetch_lease(PrefetchLease & lease, std::uint64_t ready_fence) noexcept {
    {
        std::lock_guard lock(mutex_);
        auto & cls = classes_[lease.class_id_];
        auto & entry = cls.entries[lease.phys_slot_];
        if (lease.is_warmer_) {
            if (layers_[lease.layer_].prefetch_reading[lease.expert_] == lease.phys_slot_) {
                layers_[lease.layer_].prefetch_reading[lease.expert_] = missing;
            }
            // Mark warmed_unconsumed=true & last_use=0 so unaccessed warmed slots yield FIRST
            // to real demand across the entire class before evicting any genuinely used expert.
            entry = {lease.layer_, lease.expert_, 0, SlotState::ready, false, 0, ready_fence, 0, false, true};
            layers_[lease.layer_].slots[lease.expert_] = lease.phys_slot_;
            ++layers_[lease.layer_].occupied;
        } else if (!lease.is_demand_retain_ && lease.mark_probation_) {
            if (layers_[lease.layer_].prefetch_reading[lease.expert_] == lease.phys_slot_) {
                layers_[lease.layer_].prefetch_reading[lease.expert_] = missing;
            }
            entry.last_use = ++clock_;
            entry.state = SlotState::ready;
            entry.probation = true;
            entry.pin_count = 0;
            entry.ready_fence = ready_fence;
            entry.probation_epoch = std::max<std::uint64_t>(decode_group_epoch_, 1);
            entry.from_prefetch = true;
            layers_[lease.layer_].slots[lease.expert_] = lease.phys_slot_;
            ++layers_[lease.layer_].occupied;
            ++cls.probation_count;
            ++prefetch_direct_ready_;
        } else {
            if (layers_[lease.layer_].demand_reading[lease.expert_] == lease.phys_slot_) {
                layers_[lease.layer_].demand_reading[lease.expert_] = missing;
            }
            const bool enter_cold = lease.mark_probation_;
            entry = {lease.layer_, lease.expert_, ++clock_, SlotState::ready, enter_cold, 0, ready_fence,
                     enter_cold ? std::max<std::uint64_t>(decode_group_epoch_, 1) : 0, false};
            layers_[lease.layer_].slots[lease.expert_] = lease.phys_slot_;
            ++layers_[lease.layer_].occupied;
            if (enter_cold) {
                ++cls.probation_count;
            }
        }
    }
    ready_cv_.notify_all();
}

void SlotPool::rollback_prefetch_lease(PrefetchLease & lease) noexcept {
    {
        std::lock_guard lock(mutex_);
        auto & cls = classes_[lease.class_id_];
        if (lease.is_warmer_ || (!lease.is_demand_retain_ && lease.mark_probation_)) {
            if (layers_[lease.layer_].prefetch_reading[lease.expert_] == lease.phys_slot_) {
                layers_[lease.layer_].prefetch_reading[lease.expert_] = missing;
            }
        } else {
            if (layers_[lease.layer_].demand_reading[lease.expert_] == lease.phys_slot_) {
                layers_[lease.layer_].demand_reading[lease.expert_] = missing;
            }
        }
        cls.entries[lease.phys_slot_] = {missing, 0, 0, SlotState::free, false, 0, 0, 0, false};
    }
    ready_cv_.notify_all();
}

SlotPool::DecodeLease SlotPool::acquire_decode_group(std::size_t layer,
                                                     const std::int32_t * expert_ids,
                                                     std::size_t count) {
    if (!supports_layer(layer) || !expert_ids || count == 0) {
        throw Error(Failure::invalid_group, "invalid decode group for SlotPool");
    }
    const auto cid = plan_.layers[layer].class_id;
    auto & cp = plan_.classes[cid];
    auto & cls = classes_[cid];
    const std::size_t max_group =
        (plan_.policy == CsPolicy::fixed) ? plan_.layers[layer].target : cp.slots;
    if (count > max_group) {
        throw Error(Failure::insufficient_budget, "decode group exceeds BankClass slot capacity");
    }
    for (std::size_t s = 0; s < count; ++s) {
        if (expert_ids[s] < 0 || static_cast<std::size_t>(expert_ids[s]) >= layers_[layer].slots.size()) {
            throw Error(Failure::out_of_range, "decode expert ID outside model bounds");
        }
        for (std::size_t prev = 0; prev < s; ++prev) {
            if (expert_ids[prev] == expert_ids[s]) {
                throw Error(Failure::invalid_group, "duplicate expert ID in SlotPool decode group");
            }
        }
    }

    DecodeLease lease;
    lease.owner_ = this;
    lease.layer_ = layer;
    lease.class_id_ = cid;
    lease.class_slots_ = cp.slots;
    lease.count_ = count;
    lease.pool_role_ptrs_ = {
        role_ptr(cid, 0, Role::gate),
        role_ptr(cid, 0, Role::up),
        role_ptr(cid, 0, Role::down),
    };
    lease.expert_ids_.assign(expert_ids, expert_ids + count);
    lease.phys_slots_.assign(count, missing);
    lease.dest_ptrs_.resize(count);
    lease.already_ready_.assign(count, 0);
    lease.miss_was_ghost_.assign(count, 0);
    lease.active_ = true;

    std::vector<std::pair<std::size_t, std::uint64_t>> pending_fences;
    SlotFenceWaitFn wait_fn = nullptr;
    void * wait_data = nullptr;

    {
        std::unique_lock lock(mutex_);
        // Wait for any overlapping in-flight P2 prefetch reads for this layer's experts BEFORE Pass 1.
        // Deadlock-free: P2 never waits on P0 while holding a PrefetchLease, and P0 holds no pins yet.
        std::vector<std::uint8_t> waited_p2(count, 0);
        const auto any_p2_inflight = [&] {
            bool any = false;
            for (std::size_t s = 0; s < count; ++s) {
                const auto eid = static_cast<std::size_t>(expert_ids[s]);
                if (layers_[layer].prefetch_reading[eid] != missing) {
                    waited_p2[s] = 1;
                    any = true;
                }
            }
            return any;
        };
        if (any_p2_inflight()) {
            ++prefetch_inflight_waits_;
            ready_cv_.wait(lock, [&] { return !any_p2_inflight(); });
        }
        ++decode_group_epoch_;

        try {
            // Pass 1: Pin all already-resident CS hits (and promote Probation hits) FIRST so Pass 2
            // victim eviction can NEVER evict another expert required by this same decode group.
            for (std::size_t s = 0; s < count; ++s) {
                const auto eid = static_cast<std::size_t>(expert_ids[s]);
                ++stats_.requests;
                ++cls.stats.requests;
                if (contains_locked(layer, eid)) {
                    const auto p = layers_[layer].slots[eid];
                    auto & entry = cls.entries[p];
                    if (entry.from_prefetch) {
                        entry.from_prefetch = false;
                        if (waited_p2[s]) {
                            ++prefetch_late_adopted_;
                        } else {
                            ++prefetch_timely_hits_;
                        }
                    }
                    if (entry.probation) {
                        entry.probation = false;
                        if (cls.probation_count > 0) {
                            --cls.probation_count;
                        }
                        ++prefetch_zerocopy_hits_;
                        ++cls.stats.prefetch_hits;
                        prefetch_zerocopy_bytes_ += cp.stride;
                    }
                    if (entry.ready_fence != 0) {
                        pending_fences.emplace_back(p, entry.ready_fence);
                    }
                    entry.warmed_unconsumed = false;
                    entry.state = SlotState::pinned;
                    ++entry.pin_count;
                    entry.last_use = ++clock_;
                    lease.phys_slots_[s] = p;
                    lease.already_ready_[s] = 1;
                    lease.dest_ptrs_[s] = {
                        role_ptr(cid, p, Role::gate),
                        role_ptr(cid, p, Role::up),
                        role_ptr(cid, p, Role::down),
                    };
                    ++stats_.hits;
                    ++cls.stats.hits;
                    stats_.hit_bytes += cp.stride;
                    ++zerocopy_hits_;
                    zerocopy_bytes_ += cp.stride;
                } else {
                    cls.stats.miss_bytes += cp.stride;
                    lease.miss_was_ghost_[s] = consume_ghost_hit(cls, layer, eid) ? 1 : 0;
                }
            }

            // Pass 2: Allocate or evict cold/probation slots for misses -> SlotState::reading.
            // If all remaining slots are temporarily in-flight reading or pinned by another
            // holder (e.g., background warmer/prefetch or async DMA ReadPinLease), wait for
            // them to finish instead of falsely reporting insufficient_budget.
            const bool fixed_pol = (plan_.policy == CsPolicy::fixed);
            const std::size_t range_first = fixed_pol ? plan_.layers[layer].first_slot : 0;
            const std::size_t range_end = fixed_pol ? (range_first + plan_.layers[layer].target) : cls.entries.size();
            auto has_external_busy = [&]() {
                for (std::size_t sl = range_first; sl < range_end; ++sl) {
                    const auto & e = cls.entries[sl];
                    if (e.state == SlotState::reading || e.state == SlotState::pinned || e.pin_count > 0) {
                        bool ours = false;
                        for (std::size_t prev = 0; prev < count; ++prev) {
                            if (lease.phys_slots_[prev] == sl) {
                                ours = true;
                                break;
                            }
                        }
                        if (!ours) {
                            return true;
                        }
                    }
                }
                return false;
            };
            for (std::size_t s = 0; s < count; ++s) {
                if (lease.already_ready_[s]) {
                    continue;
                }
                const auto eid = static_cast<std::size_t>(expert_ids[s]);
                auto p = select_victim_locked(cid, layer);
                while (p == missing && has_external_busy()) {
                    ready_cv_.wait(lock);
                    p = select_victim_locked(cid, layer);
                }
                if (p == missing) {
                    throw Error(Failure::insufficient_budget,
                                "no evictable slot available in BankClass " + std::to_string(cid));
                }
                auto & entry = cls.entries[p];
                if (entry.state == SlotState::ready && entry.layer != missing) {
                    layers_[entry.layer].slots[entry.expert] = missing;
                    --layers_[entry.layer].occupied;
                    if (entry.probation && cls.probation_count > 0) {
                        --cls.probation_count;
                        ++prefetch_probation_evictions_;
                        ++cls.stats.probation_evictions;
                    }
                    ++stats_.evictions;
                    ++cls.stats.evictions;
                    record_ghost(cls, entry.layer, entry.expert);
                }
                entry = {layer, eid, 0, SlotState::reading, false, 0, 0, 0, false};
                layers_[layer].demand_reading[eid] = p;
                lease.phys_slots_[s] = p;
                lease.dest_ptrs_[s] = {
                    role_ptr(cid, p, Role::gate),
                    role_ptr(cid, p, Role::up),
                    role_ptr(cid, p, Role::down),
                };
            }
            wait_fn = fence_wait_fn_;
            wait_data = fence_wait_data_;
        } catch (...) {
            lock.unlock();
            rollback_decode_lease(lease);
            lease.active_ = false;
            throw;
        }
    }

    // Wait any heterogeneous async readiness fences outside mutex_ (UMA: empty, zero overhead).
    if (!pending_fences.empty()) {
        if (!wait_fn) {
            rollback_decode_lease(lease);
            lease.active_ = false;
            throw Error(Failure::unsupported,
                        "SlotPool async readiness fence set without a fence wait callback");
        }
        for (const auto & [slot_idx, fv] : pending_fences) {
            if (!wait_fn(fv, wait_data)) {
                rollback_decode_lease(lease);
                lease.active_ = false;
                throw Error(Failure::compute, "SlotPool async readiness fence wait failed");
            }
        }
        std::lock_guard lock(mutex_);
        for (const auto & [slot_idx, fv] : pending_fences) {
            if (cls.entries[slot_idx].ready_fence == fv) {
                cls.entries[slot_idx].ready_fence = 0;
            }
        }
    }
    return lease;
}

void SlotPool::commit_decode_lease(DecodeLease & lease) noexcept {
    {
        std::lock_guard lock(mutex_);
        auto & cls = classes_[lease.class_id_];
        for (std::size_t s = 0; s < lease.count_; ++s) {
            const auto p = lease.phys_slots_[s];
            if (p == missing) {
                continue;
            }
            auto & entry = cls.entries[p];
            const auto eid = static_cast<std::size_t>(lease.expert_ids_[s]);
            if (entry.state == SlotState::reading) {
                if (layers_[lease.layer_].demand_reading[eid] == p) {
                    layers_[lease.layer_].demand_reading[eid] = missing;
                }
                const bool enter_cold = demand_cold_warm_tiering_ && !lease.miss_was_ghost_[s];
                entry.last_use = ++clock_;
                entry.state = SlotState::ready;
                entry.probation = enter_cold;
                entry.probation_epoch = enter_cold ? std::max<std::uint64_t>(decode_group_epoch_, 1) : 0;
                entry.pin_count = 0;
                layers_[lease.layer_].slots[eid] = p;
                ++layers_[lease.layer_].occupied;
                if (enter_cold) {
                    ++cls.probation_count;
                }
            } else if (entry.state == SlotState::pinned) {
                if (entry.pin_count > 0) {
                    --entry.pin_count;
                }
                if (entry.pin_count == 0) {
                    entry.state = SlotState::ready;
                }
            }
        }
    }
    ready_cv_.notify_all();
}

void SlotPool::rollback_decode_lease(DecodeLease & lease) noexcept {
    {
        std::lock_guard lock(mutex_);
        auto & cls = classes_[lease.class_id_];
        for (std::size_t s = 0; s < lease.count_; ++s) {
            const auto p = lease.phys_slots_[s];
            if (p == missing) {
                continue;
            }
            auto & entry = cls.entries[p];
            const auto eid = static_cast<std::size_t>(lease.expert_ids_[s]);
            if (entry.state == SlotState::reading) {
                if (layers_[lease.layer_].demand_reading[eid] == p) {
                    layers_[lease.layer_].demand_reading[eid] = missing;
                }
                entry = {missing, 0, 0, SlotState::free, false, 0, 0, 0, false};
            } else if (entry.state == SlotState::pinned) {
                if (entry.pin_count > 0) {
                    --entry.pin_count;
                }
                if (entry.pin_count == 0) {
                    entry.state = SlotState::ready;
                }
            }
        }
    }
    ready_cv_.notify_all();
}

ResidencyStats SlotPool::stats() const {
    std::lock_guard lock(mutex_);
    return stats_;
}

std::uint64_t SlotPool::zerocopy_hits() const {
    std::lock_guard lock(mutex_);
    return zerocopy_hits_;
}

std::uint64_t SlotPool::zerocopy_bytes() const {
    std::lock_guard lock(mutex_);
    return zerocopy_bytes_;
}

std::uint64_t SlotPool::prefetch_direct_admitted() const {
    std::lock_guard lock(mutex_);
    return prefetch_direct_admitted_;
}

std::uint64_t SlotPool::prefetch_direct_ready() const {
    std::lock_guard lock(mutex_);
    return prefetch_direct_ready_;
}

std::uint64_t SlotPool::prefetch_zerocopy_hits() const {
    std::lock_guard lock(mutex_);
    return prefetch_zerocopy_hits_;
}

std::uint64_t SlotPool::prefetch_zerocopy_bytes() const {
    std::lock_guard lock(mutex_);
    return prefetch_zerocopy_bytes_;
}

std::uint64_t SlotPool::prefetch_inflight_waits() const {
    std::lock_guard lock(mutex_);
    return prefetch_inflight_waits_;
}

std::uint64_t SlotPool::prefetch_timely_hits() const {
    std::lock_guard lock(mutex_);
    return prefetch_timely_hits_;
}

std::uint64_t SlotPool::prefetch_late_adopted() const {
    std::lock_guard lock(mutex_);
    return prefetch_late_adopted_;
}

std::vector<BankClassStats> SlotPool::class_stats() const {
    std::lock_guard lock(mutex_);
    std::vector<BankClassStats> out;
    out.reserve(classes_.size());
    for (const auto & cs : classes_) {
        out.push_back(cs.stats);
    }
    return out;
}

std::string SlotPool::stats_json() const {
    std::lock_guard lock(mutex_);
    std::ostringstream out;
    out << "{\"policy\":\"" << cs_policy_name(plan_.policy) << "\""
        << ",\"memory_domain\":\"" << slot_memory_domain_name(plan_.domain) << "\""
        << ",\"total_slots\":" << stats_.slots
        << ",\"total_bytes\":" << stats_.bytes
        << ",\"pretouched\":" << (pretouched_ ? "true" : "false")
        << ",\"requests\":" << stats_.requests
        << ",\"hits\":" << stats_.hits
        << ",\"hit_bytes\":" << stats_.hit_bytes
        << ",\"evictions\":" << stats_.evictions
        << ",\"zerocopy_hits\":" << zerocopy_hits_
        << ",\"zerocopy_bytes\":" << zerocopy_bytes_
        << ",\"prefetch_direct_admitted\":" << prefetch_direct_admitted_
        << ",\"prefetch_direct_ready\":" << prefetch_direct_ready_
        << ",\"prefetch_zerocopy_hits\":" << prefetch_zerocopy_hits_
        << ",\"prefetch_zerocopy_bytes\":" << prefetch_zerocopy_bytes_
        << ",\"prefetch_probation_evictions\":" << prefetch_probation_evictions_
        << ",\"prefetch_inflight_waits\":" << prefetch_inflight_waits_
        << ",\"active_classes\":" << plan_.active_classes
        << ",\"fallback_classes\":" << plan_.fallback_classes
        << ",\"classes\":[";
    for (std::size_t i = 0; i < classes_.size(); ++i) {
        const auto & s = classes_[i].stats;
        if (i) out << ",";
        out << "{\"class_id\":" << s.class_id
            << ",\"layers\":" << s.layers
            << ",\"slots\":" << s.slots
            << ",\"stride\":" << s.stride
            << ",\"bytes\":" << s.bytes
            << ",\"fallback_to_bank\":" << (s.fallback_to_bank ? "true" : "false")
            << ",\"requests\":" << s.requests
            << ",\"hits\":" << s.hits
            << ",\"evictions\":" << s.evictions
            << ",\"miss_bytes\":" << s.miss_bytes
            << ",\"ghost_hits\":" << s.ghost_hits
            << ",\"prefetch_hits\":" << s.prefetch_hits
            << ",\"probation_evictions\":" << s.probation_evictions << "}";
    }
    out << "]}";
    return out.str();
}

} // namespace ppr
