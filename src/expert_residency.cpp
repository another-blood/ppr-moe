#include "ppr/expert_residency.hpp"
#include "ppr/startup_capacity.hpp"

#include <algorithm>
#include <cstring>

namespace ppr {

const char * cs_policy_name(CsPolicy policy) {
    switch (policy) {
        case CsPolicy::single: return "single";
        case CsPolicy::shared: return "shared";
        case CsPolicy::fixed: return "fixed";
    }
    throw Error(Failure::invalid_group, "invalid CS policy");
}

std::vector<ResidencyLayer> residency_layout(const ExpertSource & source) {
    std::vector<ResidencyLayer> result;
    result.reserve(source.layers());
    for (std::size_t layer = 0; layer < source.layers(); ++layer) {
        if (!source.is_moe_layer(layer)) {
            result.push_back(ResidencyLayer{{0, 0, 0}, 0, 0});
            continue;
        }
        ResidencyLayer entry{{0, 0, 0}, source.layer_experts(layer), source.layer_top_k(layer)};
        for (const auto role : roles) {
            if (source.has_role(layer, role)) {
                entry.role_bytes[static_cast<std::size_t>(role)] = source.block(layer, 0, role).bytes;
            }
        }
        result.push_back(entry);
    }
    return result;
}

ResidencyPlan plan_residency(const std::vector<ResidencyLayer> & layers, ResidencyConfig config) {
    ResidencyPlan plan;
    plan.policy = config.policy;
    if (config.policy == CsPolicy::single) {
        if (config.layer_slots || config.budget) {
            throw Error(Failure::invalid_group, "single Bank has no additional CS budget or layer slots");
        }
        return plan;
    }
    if (layers.empty() || (config.policy == CsPolicy::shared && (!config.budget || config.layer_slots))) {
        throw Error(Failure::invalid_group, "shared CS requires a byte budget and model layers");
    }
    std::size_t max_slots = 0;
    for (const auto & layout : layers) {
        if (layout.experts == 0) {
            plan.layers.push_back({layout, 0, 0, plan.slots, plan.bytes});
            continue;
        }
        if (!layout.top_k || layout.top_k > layout.experts ||
            (config.policy == CsPolicy::fixed && config.layer_slots > layout.experts)) {
            throw Error(Failure::invalid_group, "CS quota or Top-K exceeds the model layer's experts");
        }
        std::size_t stride = 0;
        for (const auto bytes : layout.role_bytes) {
            stride = capacity_add(stride, bytes);
        }
        if (!stride) {
            throw Error(Failure::invalid_group, "missing CS role layout");
        }
        const auto scaled = capacity_mul(layout.top_k, config.quota_percent) / 100;
        const auto target = config.layer_slots ? config.layer_slots : std::clamp<std::size_t>(scaled, 1, layout.experts);
        plan.layers.push_back({layout, stride, target, plan.slots, plan.bytes});
        max_slots = capacity_add(max_slots, layout.experts);
        if (config.policy == CsPolicy::fixed) {
            plan.slots = capacity_add(plan.slots, target);
            plan.bytes = capacity_add(plan.bytes, capacity_mul(stride, target));
        } else {
            plan.shared_stride = std::max(plan.shared_stride, stride);
        }
    }
    if (config.policy == CsPolicy::shared) {
        // Slots hold untyped bytes. The native roles and offsets belong to
        // the current layer and are restored by copying into the real Bank.
        plan.slots = budget_slots(config.budget, plan.shared_stride, max_slots);
        plan.bytes = capacity_mul(plan.slots, plan.shared_stride);
        // Distribute scarce slots across layers up to their requested share.
        // Layers may borrow slots unused by other layers or above their share.
        for (auto & layer : plan.layers) {
            layer.target = 0;
        }
        auto remaining = plan.slots;
        while (remaining) {
            const auto before = remaining;
            for (auto & layer : plan.layers) {
                if (layer.target < layer.layout.top_k) {
                    ++layer.target;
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
    plan.bytes = aligned_allocation_size(plan.bytes);
    if (!plan.slots || (config.budget && plan.bytes > config.budget)) {
        const auto required = plan.slots ? plan.bytes : aligned_allocation_size(plan.shared_stride);
        throw Error(Failure::insufficient_budget, std::string(cs_policy_name(config.policy)) +
                    " CS requires " + std::to_string(required) + " bytes, configured " +
                    std::to_string(config.budget) + " bytes, short by " +
                    std::to_string(required - config.budget) + " bytes");
    }
    return plan;
}

ExpertResidency::ExpertResidency(ResidencyPlan plan, const std::shared_ptr<AllocationLedger> & ledger,
                                 bool pretouch)
    : plan_(std::move(plan)),
      memory_(ledger->allocate_aligned(plan_.bytes,
                                       plan_.bytes >= (2u << 20) ? (2u << 20) : allocation_alignment)),
      entries_(plan_.slots) {
    if (pretouch && memory_.data() && memory_.size() > 0) {
        // Touch one byte per 4 KiB page at startup so lazy zero-fill / KVM EPT
        // first-touch faults do not stall early decode steps.
        auto * p = static_cast<volatile unsigned char *>(memory_.data());
        constexpr std::size_t step = 4096;
        for (std::size_t off = 0; off < memory_.size(); off += step) {
            p[off] = 0;
        }
        p[memory_.size() - 1] = 0;
        pretouched_ = true;
    }
    stats_.slots = plan_.slots;
    stats_.bytes = memory_.size();
    layers_.reserve(plan_.layers.size());
    for (const auto & layer : plan_.layers) {
        layers_.push_back({std::vector<std::size_t>(layer.layout.experts, missing), 0});
    }
}

bool ExpertResidency::contains(std::size_t layer, std::size_t expert) const {
    return layer < layers_.size() && expert < layers_[layer].slots.size() &&
           layers_[layer].slots[expert] != missing;
}

unsigned char * ExpertResidency::payload(std::size_t slot, std::size_t layer) const {
    const auto & layout = plan_.layers[layer];
    const auto offset = plan_.policy == CsPolicy::fixed
        ? layout.offset + (slot - layout.first_slot) * layout.stride
        : slot * plan_.shared_stride;
    return static_cast<unsigned char *>(memory_.data()) + offset;
}

bool ExpertResidency::copy(std::size_t layer, std::size_t expert, Role role, void * destination,
                          std::size_t bytes) {
    bool is_primary = (role == Role::gate);
    if (layer < plan_.layers.size()) {
        const auto & rb = plan_.layers[layer].layout.role_bytes;
        const Role first_role = rb[0] > 0 ? Role::gate : (rb[1] > 0 ? Role::up : Role::down);
        is_primary = (role == first_role);
    }
    stats_.requests += is_primary;
    if (!contains(layer, expert)) {
        return false;
    }
    const auto slot = layers_[layer].slots[expert];
    const auto & sizes = plan_.layers[layer].layout.role_bytes;
    const auto index = static_cast<std::size_t>(role);
    if (index >= sizes.size() || bytes != sizes[index]) {
        throw Error(Failure::invalid_group, "CS role size differs from Bank layout");
    }
    std::size_t offset = 0;
    for (std::size_t i = 0; i < index; ++i) {
        offset += sizes[i];
    }
    std::memcpy(destination, payload(slot, layer) + offset, bytes);
    if (is_primary) {
        ++stats_.hits;
        entries_[slot].last_use = ++clock_;
    }
    stats_.hit_bytes += bytes;
    return true;
}

std::size_t ExpertResidency::replacement(std::size_t layer) const {
    const auto & layout = plan_.layers[layer];
    const bool fixed = plan_.policy == CsPolicy::fixed;
    const auto first = fixed ? layout.first_slot : 0;
    const auto end = fixed ? first + layout.target : entries_.size();
    std::size_t victim = missing;
    int best_priority = -1;
    for (std::size_t slot = first; slot < end; ++slot) {
        const auto & entry = entries_[slot];
        if (entry.layer == missing) {
            return slot;
        }
        const bool same_layer = entry.layer == layer;
        const bool needs_share = layers_[layer].occupied < layout.target;
        const bool donor = layers_[entry.layer].occupied > plan_.layers[entry.layer].target;
        const int priority = donor ? 2 : (same_layer ? 1 : 0);
        if (!fixed && !needs_share && !same_layer && !donor) {
            continue;
        }
        if (priority > best_priority ||
            (priority == best_priority && entry.last_use < entries_[victim].last_use)) {
            best_priority = priority;
            victim = slot;
        }
    }
    return victim;
}

void ExpertResidency::retain(std::size_t layer, std::size_t expert,
                              const std::array<const void *, 3> & blocks) {
    if (plan_.policy == CsPolicy::single || contains(layer, expert)) {
        return;
    }
    if (layer >= layers_.size() || expert >= layers_[layer].slots.size()) {
        throw Error(Failure::out_of_range, "CS layer or expert lies outside the model");
    }
    const auto slot = replacement(layer);
    if (slot == missing) {
        return;
    }
    auto & old = entries_[slot];
    if (old.layer != missing) {
        layers_[old.layer].slots[old.expert] = missing;
        --layers_[old.layer].occupied;
        ++stats_.evictions;
    }
    auto * destination = payload(slot, layer);
    const auto & sizes = plan_.layers[layer].layout.role_bytes;
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] > 0) {
            std::memcpy(destination, blocks[i], sizes[i]);
            destination += sizes[i];
        }
    }
    old = {layer, expert, ++clock_};
    layers_[layer].slots[expert] = slot;
    ++layers_[layer].occupied;
}

} // namespace ppr
