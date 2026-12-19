#include "ppr/device_slot_pool.hpp"
#include "ppr/startup_capacity.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <utility>

namespace ppr {
namespace {

std::array<std::size_t, 3> role_chunk_sizes_for(const BankClassKey & key, std::size_t slots,
                                                std::size_t & out_total_bytes) {
    std::array<std::size_t, 3> out{};
    std::size_t total = 0;
    for (std::size_t r = 0; r < 3; ++r) {
        if (key.role_bytes[r] == 0) {
            out[r] = 0;
            continue;
        }
        out[r] = aligned_allocation_size(capacity_mul(slots, key.role_bytes[r]));
        total = capacity_add(total, out[r]);
    }
    out_total_bytes = total;
    return out;
}

std::size_t max_slots_within_chunk(const BankClassKey & key, std::uint64_t max_chunk_bytes,
                                   std::size_t extra_guard_slots = 0) {
    std::size_t max_role = 0;
    for (std::size_t r = 0; r < 3; ++r) {
        max_role = std::max(max_role, key.role_bytes[r]);
    }
    if (max_role == 0 || max_chunk_bytes < max_role) {
        return 0;
    }
    std::size_t total = static_cast<std::size_t>(std::min<std::uint64_t>(
        max_chunk_bytes / max_role, static_cast<std::uint64_t>(SIZE_MAX / 2)));
    while (total > 0 && aligned_allocation_size(capacity_mul(total, max_role)) > max_chunk_bytes) {
        --total;
    }
    return total > extra_guard_slots ? (total - extra_guard_slots) : 0;
}

std::size_t max_slots_within_budget(const BankClassKey & key, std::size_t budget, std::size_t cap,
                                    std::size_t extra_guard_slots = 0) {
    if (budget == 0 || cap == 0) {
        return 0;
    }
    const std::size_t stride = capacity_add(capacity_add(key.role_bytes[0], key.role_bytes[1]),
                                            key.role_bytes[2]);
    if (stride == 0) {
        return 0;
    }
    const std::size_t raw_total = budget / stride;
    if (raw_total <= extra_guard_slots) {
        return 0;
    }
    std::size_t n = std::min(cap, raw_total - extra_guard_slots);
    while (n > 0) {
        std::size_t total = 0;
        (void) role_chunk_sizes_for(key, n + extra_guard_slots, total);
        if (total <= budget) {
            break;
        }
        --n;
    }
    return n;
}

} // namespace

std::string DeviceVramBudgetPlan::json() const {
    std::ostringstream oss;
    oss << "{\"total_vram_bytes\":" << total_vram_bytes
        << ",\"observed_free_vram_bytes\":" << observed_free_vram_bytes
        << ",\"resident_non_expert_bytes\":" << resident_non_expert_bytes
        << ",\"kv_and_ssm_bytes\":" << kv_and_ssm_bytes
        << ",\"compute_workspace_bytes\":" << compute_workspace_bytes
        << ",\"safety_headroom_bytes\":" << safety_headroom_bytes
        << ",\"available_for_cs_bytes\":" << available_for_cs_bytes
        << ",\"max_chunk_bytes\":" << max_chunk_bytes
        << ",\"desktop_guard\":" << desktop_guard.json()
        << ",\"fits\":" << (fits ? "true" : "false");
    if (!error.empty()) {
        oss << ",\"error\":\"" << error << "\"";
    }
    oss << '}';
    return oss.str();
}

DeviceVramBudgetPlan plan_device_vram_budget(const DeviceInfo & device,
                                             const ExpertSource & source,
                                             const DeviceVramBudgetOptions & options) {
    DeviceVramBudgetPlan plan;
    plan.total_vram_bytes = device.total_vram_bytes;
    plan.observed_free_vram_bytes = device.free_vram_bytes;
    plan.resident_non_expert_bytes = options.resident_non_expert_bytes
        ? options.resident_non_expert_bytes
        : source.resident_tensor_bytes();
    plan.kv_and_ssm_bytes = options.kv_and_ssm_bytes;
    plan.compute_workspace_bytes = options.compute_workspace_bytes;
    const DesktopEnvironmentProbe probe = options.desktop_probe_override
        ? *options.desktop_probe_override
        : probe_desktop_environment();
    plan.desktop_guard = resolve_desktop_vram_guard(
        options.desktop_guard, probe, options.safety_headroom_bytes);
    const bool apply_desktop_headroom =
        options.is_primary_display_device &&
        (device.discrete_gpu || device.topology == DeviceTopologyClass::strong_uma_gpu);
    plan.safety_headroom_bytes = apply_desktop_headroom
        ? compute_effective_desktop_headroom(plan.desktop_guard, device.total_vram_bytes, options.desktop_vram_max_pct)
        : (options.safety_headroom_bytes > 0 ? options.safety_headroom_bytes : kHeadlessVramReserveBytes);
    plan.desktop_guard.safety_headroom_bytes = plan.safety_headroom_bytes;
    plan.max_chunk_bytes = device.max_chunk_bytes ? device.max_chunk_bytes : kDefaultMaxDeviceChunkBytes;

    if (!device.discrete_gpu && device.topology != DeviceTopologyClass::strong_uma_gpu) {
        plan.fits = false;
        plan.error = "refusing implicit non-discrete / weak iGPU device for Type C pool";
        return plan;
    }
    if (plan.observed_free_vram_bytes == 0 || plan.total_vram_bytes == 0) {
        plan.fits = false;
        plan.error = "device reports zero VRAM capacity";
        return plan;
    }

    const std::uint64_t fixed_a = capacity_add(plan.resident_non_expert_bytes, plan.kv_and_ssm_bytes);
    const std::uint64_t fixed_b = capacity_add(plan.compute_workspace_bytes, plan.safety_headroom_bytes);
    const std::uint64_t required = capacity_add(fixed_a, fixed_b);
    if (required >= plan.observed_free_vram_bytes) {
        plan.fits = false;
        plan.available_for_cs_bytes = 0;
        plan.error = "insufficient free VRAM after resident/KV/compute/headroom reservation (" +
                     std::to_string(required) + " >= " +
                     std::to_string(plan.observed_free_vram_bytes) + ")";
        return plan;
    }
    std::uint64_t avail = plan.observed_free_vram_bytes - required;
    if (options.cs_budget_cap_bytes > 0) {
        avail = std::min(avail, options.cs_budget_cap_bytes);
    }
    // Cap at full model expert payload (+ small alignment slack) so we never over-reserve VRAM.
    const std::uint64_t max_useful = capacity_add(source.expert_bytes(),
                                                  source.layers() * 3ULL * allocation_alignment);
    plan.available_for_cs_bytes = std::min(avail, max_useful);
    plan.fits = plan.available_for_cs_bytes > 0;
    return plan;
}

std::string DeviceSlotPoolPlan::json() const {
    std::ostringstream oss;
    oss << "{\"max_chunk_bytes\":" << max_chunk_bytes
        << ",\"total_slots\":" << total_slots
        << ",\"total_bytes\":" << total_bytes
        << ",\"total_chunks\":" << total_chunks
        << ",\"active_classes\":" << active_classes
        << ",\"fallback_classes\":" << fallback_classes
        << ",\"max_active_class_slots\":" << max_active_class_slots
        << ",\"classes\":[";
    for (std::size_t i = 0; i < classes.size(); ++i) {
        const auto & c = classes[i];
        if (i) oss << ',';
        oss << "{\"class_id\":" << c.class_id
            << ",\"layers\":" << c.layers.size()
            << ",\"stride\":" << c.stride
            << ",\"slots\":" << c.slots
            << ",\"total_bytes\":" << c.total_bytes
            << ",\"role_chunk_bytes\":[" << c.role_chunk_bytes[0] << ','
            << c.role_chunk_bytes[1] << ',' << c.role_chunk_bytes[2] << ']'
            << ",\"fallback_to_host\":" << (c.fallback_to_host ? "true" : "false") << '}';
    }
    oss << "]}";
    return oss.str();
}

DeviceSlotPoolPlan plan_device_slot_pool(const ExpertSource & source,
                                         const DeviceInfo & device,
                                         const DeviceSlotPoolConfig & config) {
    if (source.layers() == 0 || config.vram_cs_budget_bytes == 0) {
        throw Error(Failure::invalid_group, "DeviceSlotPool requires model layers and non-zero VRAM CS budget");
    }
    const std::uint64_t max_chunk = config.max_chunk_bytes
        ? std::min(config.max_chunk_bytes, device.max_chunk_bytes)
        : device.max_chunk_bytes;
    if (max_chunk == 0) {
        throw Error(Failure::invalid_group, "DeviceSlotPool requires non-zero max_chunk_bytes");
    }

    // 1. Discover raw BankClasses in deterministic layer order.
    std::vector<bool> layer_allowed;
    if (!config.active_layers.empty()) {
        layer_allowed.assign(source.layers(), false);
        for (const std::size_t l : config.active_layers) {
            if (l < source.layers()) {
                layer_allowed[l] = true;
            }
        }
    }
    struct RawClass {
        BankClassKey key;
        std::vector<std::size_t> layers;
        std::size_t stride = 0;
        std::size_t max_top_k = 0;
    };
    std::vector<RawClass> raw_classes;
    for (std::size_t layer = 0; layer < source.layers(); ++layer) {
        if (!source.is_moe_layer(layer)) {
            continue;
        }
        if (!layer_allowed.empty() && !layer_allowed[layer]) {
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
            key.role_types[r] = blk.type;
            key.role_bytes[r] = blk.bytes;
            key.role_shapes[r] = blk.shape;
            key.weight_scale_rows[r] = source.scale_info(layer, role, ScaleKind::weight).rows_per_expert;
            key.input_scale_rows[r] = source.scale_info(layer, role, ScaleKind::input).rows_per_expert;
            stride = capacity_add(stride, blk.bytes);
        }
        const std::size_t l_top_k = source.layer_top_k(layer);
        std::size_t cid = SIZE_MAX;
        for (std::size_t i = 0; i < raw_classes.size(); ++i) {
            if (raw_classes[i].key == key) {
                cid = i;
                break;
            }
        }
        if (cid == SIZE_MAX) {
            cid = raw_classes.size();
            raw_classes.push_back(RawClass{key, {}, stride, l_top_k});
        }
        raw_classes[cid].layers.push_back(layer);
        raw_classes[cid].max_top_k = std::max(raw_classes[cid].max_top_k, l_top_k);
    }

    if (raw_classes.empty()) {
        throw Error(Failure::invalid_group,
                    "DeviceSlotPool active_layers contains no valid MoE layers");
    }

    if (!config.class_weights.empty() && config.class_weights.size() != raw_classes.size()) {
        throw Error(Failure::invalid_group,
                    "DeviceSlotPool class_weights count does not match discovered BankClass count");
    }

    // 2. Estimate proportional slot target per raw class, and split any class whose
    // single-role array would exceed max_chunk_bytes into chunk-safe sub-classes.
    std::vector<double> raw_weights(raw_classes.size(), 0.0);
    for (std::size_t c = 0; c < raw_classes.size(); ++c) {
        if (!config.class_weights.empty()) {
            const double w = config.class_weights[c];
            if (!std::isfinite(w) || w <= 0.0) {
                throw Error(Failure::invalid_group, "DeviceSlotPool class_weights must be finite positive");
            }
            raw_weights[c] = w;
        } else {
            raw_weights[c] = static_cast<double>(raw_classes[c].layers.size()) *
                             static_cast<double>(raw_classes[c].stride);
        }
    }

    DeviceSlotPoolPlan plan;
    plan.max_chunk_bytes = max_chunk;
    plan.layers.resize(source.layers());
    for (std::size_t l = 0; l < source.layers(); ++l) {
        plan.layers[l] = DeviceSlotLayerPlan{l, SIZE_MAX, 0, 0, {0, 0, 0}};
    }

    const std::size_t guard = config.extra_guard_slots;
    auto effective_max_per_chunk = [&](const BankClassKey & key) -> std::size_t {
        std::size_t cap = max_slots_within_chunk(key, max_chunk, guard);
        if (config.max_slots_per_class > 0) {
            cap = std::min(cap, config.max_slots_per_class);
        }
        return cap;
    };

    // Estimate per-raw-class slot share with cap_full surplus redistribution so splitting
    // reflects final post-budget slot counts even on asymmetric mixed-quantization models.
    std::vector<std::size_t> est_slots_vec(raw_classes.size(), 0);
    {
        std::vector<std::size_t> cap_full_vec(raw_classes.size(), 0);
        for (std::size_t c = 0; c < raw_classes.size(); ++c) {
            std::size_t cf = 0;
            for (const std::size_t l : raw_classes[c].layers) {
                cf = capacity_add(cf, source.layer_experts(l));
            }
            cap_full_vec[c] = cf;
        }
        std::uint64_t rem_budget = config.vram_cs_budget_bytes;
        std::vector<bool> capped(raw_classes.size(), false);
        for (std::size_t pass = 0; pass <= raw_classes.size(); ++pass) {
            double rem_w = 0.0;
            for (std::size_t c = 0; c < raw_classes.size(); ++c) {
                if (!capped[c]) rem_w += raw_weights[c];
            }
            if (!(rem_w > 0.0) || rem_budget == 0) {
                if (rem_budget == 0) {
                    for (std::size_t c = 0; c < raw_classes.size(); ++c) {
                        if (!capped[c]) est_slots_vec[c] = 0;
                    }
                }
                break;
            }
            const std::uint64_t pass_budget = rem_budget;
            bool newly_capped = false;
            for (std::size_t c = 0; c < raw_classes.size(); ++c) {
                if (capped[c]) continue;
                const double share = static_cast<double>(pass_budget) * (raw_weights[c] / rem_w);
                const double cap_bytes = static_cast<double>(cap_full_vec[c]) *
                                         static_cast<double>(raw_classes[c].stride);
                if (raw_classes[c].stride == 0 || share >= cap_bytes) {
                    est_slots_vec[c] = cap_full_vec[c];
                    const std::uint64_t used = capacity_mul(cap_full_vec[c], raw_classes[c].stride);
                    rem_budget = rem_budget > used ? (rem_budget - used) : 0ULL;
                    capped[c] = true;
                    newly_capped = true;
                } else {
                    const std::size_t s = static_cast<std::size_t>(
                        share / static_cast<double>(raw_classes[c].stride));
                    est_slots_vec[c] = std::min(s, cap_full_vec[c]);
                }
            }
            if (!newly_capped) break;
        }
    }

    for (std::size_t c = 0; c < raw_classes.size(); ++c) {
        const auto & rc = raw_classes[c];
        const std::size_t max_per_chunk = effective_max_per_chunk(rc.key);
        if (max_per_chunk < rc.max_top_k) {
            throw Error(Failure::insufficient_budget,
                        "device max_chunk_bytes cannot hold even top_k experts for one role");
        }
        const std::size_t est_slots = est_slots_vec[c];
        std::size_t splits = 1;
        if (est_slots > max_per_chunk && rc.layers.size() > 1) {
            splits = std::min(rc.layers.size(), (est_slots + max_per_chunk - 1) / max_per_chunk);
            // Account for uneven sub-class layer counts (ceil(L/splits) layers in the largest
            // sub-class) so the largest sub-class never gets clamped at max_per_chunk when
            // splits + 1 <= L still fits cleanly.
            while (splits < rc.layers.size()) {
                const std::size_t max_sub_layers = (rc.layers.size() + splits - 1) / splits;
                const std::uint64_t max_sub_est =
                    (static_cast<std::uint64_t>(est_slots) * static_cast<std::uint64_t>(max_sub_layers) +
                     static_cast<std::uint64_t>(rc.layers.size()) - 1ULL) /
                    static_cast<std::uint64_t>(rc.layers.size());
                if (max_sub_est <= max_per_chunk) {
                    break;
                }
                ++splits;
            }
        }

        const std::size_t base_layers = rc.layers.size() / splits;
        const std::size_t rem_layers = rc.layers.size() % splits;
        std::size_t offset = 0;
        for (std::size_t s = 0; s < splits; ++s) {
            const std::size_t count = base_layers + (s < rem_layers ? 1 : 0);
            DeviceSlotClassPlan cls;
            cls.class_id = plan.classes.size();
            cls.key = rc.key;
            cls.layers.assign(rc.layers.begin() + static_cast<std::ptrdiff_t>(offset),
                              rc.layers.begin() + static_cast<std::ptrdiff_t>(offset + count));
            offset += count;
            cls.experts_per_layer = 0;
            cls.total_experts = 0;
            cls.max_top_k = 0;
            cls.stride = rc.stride;
            cls.effective_weight = raw_weights[c] * (static_cast<double>(count) /
                                                     static_cast<double>(rc.layers.size()));
            for (const std::size_t l : cls.layers) {
                const std::size_t le = source.layer_experts(l);
                const std::size_t lk = source.layer_top_k(l);
                cls.experts_per_layer = std::max(cls.experts_per_layer, le);
                cls.total_experts = capacity_add(cls.total_experts, le);
                cls.max_top_k = std::max(cls.max_top_k, lk);
                plan.layers[l] = DeviceSlotLayerPlan{
                    l, cls.class_id, le, lk, rc.key.role_bytes
                };
            }
            plan.classes.push_back(std::move(cls));
        }
    }

    // 3. Allocate slots across all (possibly split) classes under budget and max_chunk_bytes.
    //    Step 3a: Admit every class whose minimum (max_top_k + guard) fits; if total minimums
    //             exceed vram_cs_budget_bytes, demote lowest-weight classes until floors fit.
    //    Step 3b: Multi-pass lower+upper-bounded water-filling over active classes using exact
    //             cls.total_experts as model_cap so surplus from capped classes redistributes
    //             cleanly without falsely demoting minority classes.
    //    Step 3c: Greedy 1-slot top-up in descending weight order for leftover alignment slack.
    const std::size_t n_cls = plan.classes.size();
    std::vector<std::size_t> hard_caps(n_cls, 0);
    std::vector<std::size_t> min_bytes(n_cls, 0);
    std::vector<std::size_t> cap_bytes(n_cls, 0);
    std::vector<bool> active(n_cls, false);
    std::vector<std::size_t> slots(n_cls, 0);
    std::size_t total_min_bytes = 0;

    for (std::size_t c = 0; c < n_cls; ++c) {
        const auto & cls = plan.classes[c];
        const std::size_t chunk_cap = effective_max_per_chunk(cls.key);
        const std::size_t model_cap = cls.total_experts;
        hard_caps[c] = std::min(chunk_cap, model_cap);
        if (hard_caps[c] < cls.max_top_k) {
            continue;
        }
        (void) role_chunk_sizes_for(cls.key, cls.max_top_k + guard, min_bytes[c]);
        (void) role_chunk_sizes_for(cls.key, hard_caps[c] + guard, cap_bytes[c]);
        if (min_bytes[c] <= config.vram_cs_budget_bytes) {
            active[c] = true;
            total_min_bytes = capacity_add(total_min_bytes, min_bytes[c]);
        }
    }

    while (total_min_bytes > config.vram_cs_budget_bytes) {
        std::size_t victim = SIZE_MAX;
        for (std::size_t c = 0; c < n_cls; ++c) {
            if (!active[c]) continue;
            if (victim == SIZE_MAX ||
                plan.classes[c].effective_weight < plan.classes[victim].effective_weight ||
                (plan.classes[c].effective_weight == plan.classes[victim].effective_weight &&
                 (min_bytes[c] > min_bytes[victim] ||
                  (min_bytes[c] == min_bytes[victim] && c > victim)))) {
                victim = c;
            }
        }
        if (victim == SIZE_MAX) {
            break;
        }
        active[victim] = false;
        total_min_bytes = total_min_bytes > min_bytes[victim]
            ? (total_min_bytes - min_bytes[victim])
            : 0;
    }

    // Step 3b: Projected water-filling (floor-binding locked before ceiling-binding to preserve
    // invariant: locked_bytes + sum_{unlocked} min_bytes <= vram_cs_budget_bytes).
    std::vector<bool> locked(n_cls, false);
    std::size_t locked_bytes = 0;
    for (std::size_t c = 0; c < n_cls; ++c) {
        if (!active[c]) {
            locked[c] = true;
            slots[c] = 0;
        } else {
            slots[c] = plan.classes[c].max_top_k;
        }
    }

    for (std::size_t pass = 0; pass <= n_cls * 2; ++pass) {
        double w_sum = 0.0;
        for (std::size_t c = 0; c < n_cls; ++c) {
            if (!locked[c]) {
                w_sum += plan.classes[c].effective_weight;
            }
        }
        if (!(w_sum > 0.0)) {
            break;
        }
        const std::size_t avail = config.vram_cs_budget_bytes > locked_bytes
            ? static_cast<std::size_t>(config.vram_cs_budget_bytes - locked_bytes)
            : 0;
        bool locked_floor = false;
        for (std::size_t c = 0; c < n_cls; ++c) {
            if (locked[c]) continue;
            const auto & cls = plan.classes[c];
            const std::size_t share_bytes = static_cast<std::size_t>(
                static_cast<double>(avail) * (cls.effective_weight / w_sum));
            if (share_bytes < min_bytes[c]) {
                slots[c] = cls.max_top_k;
                locked[c] = true;
                locked_bytes = capacity_add(locked_bytes, min_bytes[c]);
                locked_floor = true;
            }
        }
        if (locked_floor) {
            continue;
        }
        bool locked_ceil = false;
        for (std::size_t c = 0; c < n_cls; ++c) {
            if (locked[c]) continue;
            const auto & cls = plan.classes[c];
            const std::size_t share_bytes = static_cast<std::size_t>(
                static_cast<double>(avail) * (cls.effective_weight / w_sum));
            const std::size_t n = max_slots_within_budget(cls.key, share_bytes, hard_caps[c], guard);
            if (n >= hard_caps[c]) {
                slots[c] = hard_caps[c];
                locked[c] = true;
                locked_bytes = capacity_add(locked_bytes, cap_bytes[c]);
                locked_ceil = true;
            } else {
                slots[c] = std::max(cls.max_top_k, n);
            }
        }
        if (!locked_ceil) {
            break;
        }
    }

    std::size_t used_bytes = 0;
    for (std::size_t c = 0; c < n_cls; ++c) {
        if (!active[c]) continue;
        std::size_t b = 0;
        (void) role_chunk_sizes_for(plan.classes[c].key, slots[c] + guard, b);
        used_bytes = capacity_add(used_bytes, b);
    }
    // Guard against IEEE-754 1-ULP sum overshoot on extreme fractional weights.
    while (used_bytes > config.vram_cs_budget_bytes) {
        std::size_t victim = SIZE_MAX;
        for (std::size_t c = 0; c < n_cls; ++c) {
            if (!active[c] || slots[c] <= plan.classes[c].max_top_k) continue;
            if (victim == SIZE_MAX ||
                plan.classes[c].effective_weight < plan.classes[victim].effective_weight) {
                victim = c;
            }
        }
        if (victim == SIZE_MAX) break;
        std::size_t cur_b = 0, prev_b = 0;
        (void) role_chunk_sizes_for(plan.classes[victim].key, slots[victim] + guard, cur_b);
        --slots[victim];
        (void) role_chunk_sizes_for(plan.classes[victim].key, slots[victim] + guard, prev_b);
        used_bytes = used_bytes > (cur_b - prev_b) ? (used_bytes - (cur_b - prev_b)) : 0;
    }

    // Step 3c: Top up remaining budget greedily by 1 slot at a time in descending weight order.
    std::vector<std::size_t> topup_order;
    topup_order.reserve(n_cls);
    for (std::size_t c = 0; c < n_cls; ++c) {
        if (active[c]) topup_order.push_back(c);
    }
    std::stable_sort(topup_order.begin(), topup_order.end(), [&](std::size_t a, std::size_t b) {
        return plan.classes[a].effective_weight > plan.classes[b].effective_weight;
    });
    while (used_bytes < config.vram_cs_budget_bytes) {
        bool added = false;
        for (const std::size_t c : topup_order) {
            if (slots[c] >= hard_caps[c]) continue;
            const auto & cls = plan.classes[c];
            std::size_t cur_b = 0, next_b = 0;
            (void) role_chunk_sizes_for(cls.key, slots[c] + guard, cur_b);
            (void) role_chunk_sizes_for(cls.key, slots[c] + 1 + guard, next_b);
            const std::size_t delta = next_b - cur_b;
            if (used_bytes + delta <= config.vram_cs_budget_bytes) {
                ++slots[c];
                used_bytes += delta;
                added = true;
            }
        }
        if (!added) break;
    }

    for (std::size_t c = 0; c < n_cls; ++c) {
        auto & cls = plan.classes[c];
        if (!active[c] || slots[c] < cls.max_top_k) {
            cls.fallback_to_host = true;
            cls.slots = 0;
            cls.total_bytes = 0;
            cls.role_chunk_bytes = {0, 0, 0};
            ++plan.fallback_classes;
        } else {
            cls.fallback_to_host = false;
            cls.slots = slots[c];
            cls.role_chunk_bytes = role_chunk_sizes_for(cls.key, cls.slots + guard, cls.total_bytes);
            for (std::size_t r = 0; r < 3; ++r) {
                if (cls.role_chunk_bytes[r] > max_chunk) {
                    throw Error(Failure::insufficient_budget,
                                "internal error: planned role chunk exceeds max_chunk_bytes");
                }
            }
            plan.total_slots = capacity_add(plan.total_slots, cls.slots);
            plan.total_bytes = capacity_add(plan.total_bytes, cls.total_bytes);
            for (std::size_t r = 0; r < 3; ++r) {
                if (cls.role_chunk_bytes[r] > 0) {
                    ++plan.total_chunks;
                }
            }
            ++plan.active_classes;
            plan.max_active_class_slots = std::max(plan.max_active_class_slots, cls.slots);
        }
    }

    if (plan.active_classes == 0) {
        throw Error(Failure::insufficient_budget,
                    "VRAM CS budget cannot fund even one active BankClass (>= top_k slots)");
    }
    return plan;
}

HeteroResidentPlanResult select_hetero_resident_layers(const HeteroResidentPlanInput & input) {
    HeteroResidentPlanResult out{};
    std::uint64_t rem_paged_bytes = 0;
    std::uint64_t rem_max_alloc_paged = 0;
    std::size_t rem_paged_count = input.layers.size();

    std::vector<std::size_t> cands;
    cands.reserve(input.layers.size());
    std::vector<std::size_t> class_total(input.num_classes, 0);
    for (std::size_t i = 0; i < input.layers.size(); ++i) {
        const auto & l = input.layers[i];
        rem_paged_bytes = capacity_add(rem_paged_bytes, l.resident_bytes);
        rem_max_alloc_paged = capacity_add(rem_max_alloc_paged, l.max_paged_alloc_bytes);
        if (l.can_be_resident) {
            cands.push_back(i);
            if (l.class_id < input.num_classes) {
                ++class_total[l.class_id];
            }
        }
    }

    const bool is_discrete = (input.topology == DeviceTopologyClass::discrete_gpu);
    const bool is_strong_uma = (input.topology == DeviceTopologyClass::strong_uma_gpu);

    std::vector<std::size_t> class_picked(input.num_classes, 0);
    std::vector<bool> tried(cands.size(), false);
    std::uint64_t res_used = 0;

    for (std::size_t step = 0; step < cands.size(); ++step) {
        std::size_t best_ci = SIZE_MAX;
        for (std::size_t ci = 0; ci < cands.size(); ++ci) {
            if (tried[ci]) continue;
            if (best_ci == SIZE_MAX) {
                best_ci = ci;
                continue;
            }
            const auto & a = input.layers[cands[ci]];
            const auto & b = input.layers[cands[best_ci]];
            if (a.virt_ref_count != b.virt_ref_count) {
                if (a.virt_ref_count > b.virt_ref_count) {
                    best_ci = ci;
                }
                continue;
            }
            if (input.num_classes > 1 &&
                a.class_id < input.num_classes &&
                b.class_id < input.num_classes &&
                a.class_id != b.class_id) {
                const std::uint64_t lhs =
                    static_cast<std::uint64_t>(class_picked[a.class_id]) *
                    static_cast<std::uint64_t>(class_total[b.class_id]);
                const std::uint64_t rhs =
                    static_cast<std::uint64_t>(class_picked[b.class_id]) *
                    static_cast<std::uint64_t>(class_total[a.class_id]);
                if (lhs != rhs) {
                    if (lhs < rhs) {
                        best_ci = ci;
                    }
                    continue;
                }
            }
            if (a.layer_id < b.layer_id) {
                best_ci = ci;
            }
        }
        if (best_ci == SIZE_MAX) {
            break;
        }
        tried[best_ci] = true;

        const auto & cand = input.layers[cands[best_ci]];
        const std::uint64_t lb = cand.resident_bytes;
        if (res_used + lb > input.dev_hard_budget) {
            continue;
        }
        const std::uint64_t after_res = res_used + lb;
        const std::uint64_t after_rem_budget = input.dev_hard_budget - after_res;
        const std::uint64_t after_paged_bytes =
            rem_paged_bytes > lb ? (rem_paged_bytes - lb) : 0ULL;
        const std::size_t after_paged_cnt = rem_paged_count > 0 ? (rem_paged_count - 1) : 0;
        const std::uint64_t after_max_alloc_paged =
            rem_max_alloc_paged > cand.max_paged_alloc_bytes
                ? (rem_max_alloc_paged - cand.max_paged_alloc_bytes)
                : 0ULL;

        if (after_paged_cnt == 0) {
            out.resident_layers.push_back(cand.layer_id);
            res_used = after_res;
            rem_paged_bytes = 0;
            rem_paged_count = 0;
            rem_max_alloc_paged = 0;
            if (cand.class_id < input.num_classes) {
                ++class_picked[cand.class_id];
            }
            break;
        }

        // Use 60% paged floor on:
        //   1) non-Adreno discrete GPUs with sufficient Host HS RAM, and
        //   2) non-Adreno strong UMA GPUs (e.g. Apple Silicon Metal / Strix Halo).
        const bool use_high_paged_floor =
            !input.is_adreno_vulkan &&
            ((is_discrete &&
              input.host_usable_for_hs > 0ULL &&
              rem_paged_bytes <= input.host_usable_for_hs) ||
             is_strong_uma);
        const std::uint64_t raw_floor = use_high_paged_floor
            ? ((after_paged_bytes * 3ULL + 4ULL) / 5ULL)
            : ((after_paged_bytes + 3ULL) / 4ULL);
        std::uint64_t required_paged_budget = std::max(input.min_paged_floor, raw_floor);
        if (after_max_alloc_paged > 0ULL && required_paged_budget > after_max_alloc_paged) {
            required_paged_budget = after_max_alloc_paged;
        }
        if (after_rem_budget >= required_paged_budget) {
            out.resident_layers.push_back(cand.layer_id);
            res_used = after_res;
            rem_paged_bytes = after_paged_bytes;
            rem_paged_count = after_paged_cnt;
            rem_max_alloc_paged = after_max_alloc_paged;
            if (cand.class_id < input.num_classes) {
                ++class_picked[cand.class_id];
            }
        }
    }

    std::sort(out.resident_layers.begin(), out.resident_layers.end());
    out.resident_bytes = res_used;
    out.rem_paged_bytes = rem_paged_bytes;
    out.rem_paged_count = rem_paged_count;
    return out;
}

// --- DecodeLease ---

DeviceSlotPool::DecodeLease::~DecodeLease() noexcept {
    if (active_ && !committed_ && owner_) {
        owner_->rollback_decode_lease(*this);
    }
}

DeviceSlotPool::DecodeLease::DecodeLease(DecodeLease && other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      layer_(other.layer_),
      class_id_(other.class_id_),
      class_slots_(other.class_slots_),
      count_(other.count_),
      role_chunks_(other.role_chunks_),
      expert_ids_(std::move(other.expert_ids_)),
      phys_slots_(std::move(other.phys_slots_)),
      slot_offsets_(std::move(other.slot_offsets_)),
      already_ready_(std::move(other.already_ready_)),
      active_(std::exchange(other.active_, false)),
      committed_(std::exchange(other.committed_, false)) {}

void DeviceSlotPool::DecodeLease::commit(std::uint64_t ready_fence) noexcept {
    if (active_ && !committed_ && owner_) {
        owner_->commit_decode_lease(*this, ready_fence);
    }
}

// --- PrefetchLease ---

DeviceSlotPool::PrefetchLease::~PrefetchLease() noexcept {
    rollback();
}

DeviceSlotPool::PrefetchLease::PrefetchLease(PrefetchLease && other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      layer_(other.layer_),
      expert_(other.expert_),
      class_id_(other.class_id_),
      phys_slot_(std::exchange(other.phys_slot_, SIZE_MAX)),
      role_chunks_(other.role_chunks_),
      slot_offsets_(other.slot_offsets_),
      active_(std::exchange(other.active_, false)),
      committed_(std::exchange(other.committed_, false)) {}

DeviceSlotPool::PrefetchLease & DeviceSlotPool::PrefetchLease::operator=(PrefetchLease && other) noexcept {
    if (this != &other) {
        rollback();
        owner_ = std::exchange(other.owner_, nullptr);
        layer_ = other.layer_;
        expert_ = other.expert_;
        class_id_ = other.class_id_;
        phys_slot_ = std::exchange(other.phys_slot_, SIZE_MAX);
        role_chunks_ = other.role_chunks_;
        slot_offsets_ = other.slot_offsets_;
        active_ = std::exchange(other.active_, false);
        committed_ = std::exchange(other.committed_, false);
    }
    return *this;
}

void DeviceSlotPool::PrefetchLease::commit(std::uint64_t ready_fence) noexcept {
    if (active_ && !committed_ && owner_) {
        owner_->commit_prefetch_lease(*this, ready_fence);
    }
}

void DeviceSlotPool::PrefetchLease::rollback() noexcept {
    if (active_ && !committed_ && owner_) {
        owner_->rollback_prefetch_lease(*this);
    }
}

// --- DeviceSlotPool ---

DeviceSlotPool::DeviceSlotPool(DeviceSlotPoolPlan plan, std::shared_ptr<DeviceSlotBackend> backend)
    : plan_(std::move(plan)), backend_(std::move(backend)) {
    if (!backend_) {
        throw Error(Failure::invalid_group, "DeviceSlotPool requires a valid DeviceSlotBackend");
    }
    classes_.resize(plan_.classes.size());
    layers_.resize(plan_.layers.size());
    for (std::size_t l = 0; l < plan_.layers.size(); ++l) {
        const auto & lp = plan_.layers[l];
        if (lp.class_id < plan_.classes.size() && !plan_.classes[lp.class_id].fallback_to_host) {
            layers_[l].slots.assign(lp.experts, missing);
            layers_[l].prefetch_reading.assign(lp.experts, missing);
            layers_[l].demand_reading.assign(lp.experts, missing);
        }
    }

    try {
        for (std::size_t c = 0; c < plan_.classes.size(); ++c) {
            const auto & cp = plan_.classes[c];
            if (cp.fallback_to_host || cp.slots == 0) {
                continue;
            }
            auto & st = classes_[c];
            st.entries.resize(cp.slots);
            for (std::size_t r = 0; r < 3; ++r) {
                if (cp.role_chunk_bytes[r] > 0) {
                    st.chunks[r] = backend_->alloc_device_chunk(cp.role_chunk_bytes[r]);
                }
            }
        }
    } catch (...) {
        for (auto & st : classes_) {
            for (auto & ch : st.chunks) {
                if (ch.valid()) {
                    backend_->free_device_chunk(ch);
                }
            }
        }
        throw;
    }

    stats_.total_slots = plan_.total_slots;
    stats_.total_bytes = plan_.total_bytes;
    stats_.total_chunks = plan_.total_chunks;
}

DeviceSlotPool::~DeviceSlotPool() {
    if (backend_) {
        for (auto & st : classes_) {
            for (auto & ch : st.chunks) {
                if (ch.valid()) {
                    backend_->free_device_chunk(ch);
                }
            }
        }
    }
}

bool DeviceSlotPool::supports_layer(std::size_t layer) const {
    if (layer >= plan_.layers.size()) {
        return false;
    }
    const auto cid = plan_.layers[layer].class_id;
    return cid < plan_.classes.size() && !plan_.classes[cid].fallback_to_host &&
           plan_.classes[cid].slots > 0;
}

bool DeviceSlotPool::contains(std::size_t layer, std::size_t expert) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!supports_layer(layer) || expert >= layers_[layer].slots.size()) {
        return false;
    }
    return layers_[layer].slots[expert] != missing;
}

std::array<std::size_t, 3> DeviceSlotPool::slot_offsets_for(std::size_t class_id,
                                                            std::size_t slot) const noexcept {
    const auto & rb = plan_.classes[class_id].key.role_bytes;
    return {slot * rb[0], slot * rb[1], slot * rb[2]};
}

void DeviceSlotPool::record_ghost(ClassState & cls, std::size_t layer, std::size_t expert) noexcept {
    cls.ghost[cls.ghost_head] = GhostEntry{layer, expert};
    cls.ghost_head = (cls.ghost_head + 1) % ghost_capacity;
}

std::size_t DeviceSlotPool::select_victim_locked(std::size_t class_id) const {
    const auto & cls = classes_[class_id];
    std::size_t free_slot = missing;
    std::size_t stale_prob = missing;
    std::uint64_t stale_prob_lu = UINT64_MAX;
    std::size_t hot_victim = missing;
    std::uint64_t hot_lu = UINT64_MAX;
    std::size_t fresh_prob = missing;
    std::uint64_t fresh_prob_lu = UINT64_MAX;

    for (std::size_t s = 0; s < cls.entries.size(); ++s) {
        const auto & e = cls.entries[s];
        if (e.state == SlotState::free) {
            free_slot = s;
            break;
        }
        if (e.state != SlotState::ready || e.pin_count > 0) {
            continue;
        }
        if (e.probation) {
            const bool fresh = (decode_group_epoch_ >= e.probation_epoch) &&
                               ((decode_group_epoch_ - e.probation_epoch) <= kProbationGraceEpochs);
            if (!fresh) {
                if (e.last_use < stale_prob_lu) {
                    stale_prob_lu = e.last_use;
                    stale_prob = s;
                }
            } else {
                if (e.last_use < fresh_prob_lu) {
                    fresh_prob_lu = e.last_use;
                    fresh_prob = s;
                }
            }
        } else {
            if (e.last_use < hot_lu) {
                hot_lu = e.last_use;
                hot_victim = s;
            }
        }
    }
    if (free_slot != missing) return free_slot;
    if (stale_prob != missing) return stale_prob;
    if (hot_victim != missing) return hot_victim;
    return fresh_prob;
}

std::size_t DeviceSlotPool::select_prefetch_victim_locked(std::size_t class_id,
                                                          bool probation_only) const {
    const auto & cls = classes_[class_id];
    std::size_t best_prob = missing;
    std::uint64_t best_prob_lu = UINT64_MAX;
    std::size_t best_hot = missing;
    std::uint64_t best_hot_lu = UINT64_MAX;

    for (std::size_t s = 0; s < cls.entries.size(); ++s) {
        const auto & e = cls.entries[s];
        if (e.state == SlotState::free) {
            return s;
        }
        if (e.state != SlotState::ready || e.pin_count > 0) {
            continue;
        }
        if (e.probation) {
            if (e.last_use < best_prob_lu) {
                best_prob_lu = e.last_use;
                best_prob = s;
            }
        } else if (!probation_only) {
            if (e.last_use < best_hot_lu) {
                best_hot_lu = e.last_use;
                best_hot = s;
            }
        }
    }
    if (best_prob != missing) return best_prob;
    return probation_only ? missing : best_hot;
}

DeviceSlotPool::PrefetchLease DeviceSlotPool::acquire_prefetch_slot(std::size_t layer,
                                                                    std::size_t expert) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!supports_layer(layer) || expert >= layers_[layer].slots.size()) {
        return PrefetchLease{};
    }
    auto & ls = layers_[layer];
    if (ls.slots[expert] != missing || ls.prefetch_reading[expert] != missing ||
        ls.demand_reading[expert] != missing) {
        return PrefetchLease{};
    }
    const std::size_t cid = plan_.layers[layer].class_id;
    auto & cls = classes_[cid];
    const auto & cp = plan_.classes[cid];

    const std::size_t max_prob = std::max<std::size_t>(1, cp.slots / 4);
    const bool probation_only = (cls.probation_count >= max_prob);
    const std::size_t slot = select_prefetch_victim_locked(cid, probation_only);
    if (slot == missing) {
        return PrefetchLease{};
    }

    auto & entry = cls.entries[slot];
    if (entry.state == SlotState::ready && entry.layer != missing) {
        layers_[entry.layer].slots[entry.expert] = missing;
        if (entry.probation) {
            if (cls.probation_count > 0) --cls.probation_count;
            ++stats_.probation_evictions;
        } else {
            record_ghost(cls, entry.layer, entry.expert);
            ++stats_.evictions;
        }
    }
    entry.layer = layer;
    entry.expert = expert;
    entry.state = SlotState::reading;
    entry.probation = true;
    entry.pin_count = 0;
    entry.ready_fence = 0;
    entry.last_use = ++clock_;
    entry.probation_epoch = decode_group_epoch_;
    ++cls.probation_count;
    ls.prefetch_reading[expert] = slot;
    ++stats_.prefetch_admitted;

    PrefetchLease lease;
    lease.owner_ = this;
    lease.layer_ = layer;
    lease.expert_ = expert;
    lease.class_id_ = cid;
    lease.phys_slot_ = slot;
    lease.role_chunks_ = cls.chunks;
    lease.slot_offsets_ = slot_offsets_for(cid, slot);
    lease.active_ = true;
    return lease;
}

DeviceSlotPool::DecodeLease DeviceSlotPool::acquire_decode_group(std::size_t layer,
                                                                 const std::int32_t * expert_ids,
                                                                 std::size_t count) {
    if (!supports_layer(layer)) {
        throw Error(Failure::invalid_group, "layer is not backed by DeviceSlotPool");
    }
    if (!expert_ids || count == 0) {
        throw Error(Failure::invalid_group, "empty expert group for DeviceSlotPool");
    }
    const std::size_t cid = plan_.layers[layer].class_id;
    const auto & cp = plan_.classes[cid];
    if (count > cp.slots) {
        throw Error(Failure::insufficient_budget, "decode group exceeds DeviceSlotPool class slots");
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (expert_ids[i] < 0 || static_cast<std::size_t>(expert_ids[i]) >= plan_.layers[layer].experts) {
            throw Error(Failure::out_of_range, "expert id out of range in DeviceSlotPool");
        }
        for (std::size_t j = i + 1; j < count; ++j) {
            if (expert_ids[i] == expert_ids[j]) {
                throw Error(Failure::invalid_group, "duplicate expert id in DeviceSlotPool decode group");
            }
        }
    }

    DecodeLease lease;
    std::vector<std::uint64_t> fences_to_wait;
    std::vector<std::size_t> fenced_slots;

    {
        std::unique_lock<std::mutex> lock(mutex_);
        auto & ls = layers_[layer];
        auto & cls = classes_[cid];

        // Wait BEFORE Pass 1 on any overlapping in-flight prefetch/demand read (deadlock-free).
        auto has_inflight = [&]() {
            for (std::size_t i = 0; i < count; ++i) {
                const auto e = static_cast<std::size_t>(expert_ids[i]);
                if (ls.prefetch_reading[e] != missing || ls.demand_reading[e] != missing) {
                    return true;
                }
            }
            return false;
        };
        if (has_inflight()) {
            ++stats_.inflight_waits;
            ready_cv_.wait(lock, [&]() { return !has_inflight(); });
        }

        ++decode_group_epoch_;
        lease.owner_ = this;
        lease.layer_ = layer;
        lease.class_id_ = cid;
        lease.class_slots_ = cp.slots;
        lease.count_ = count;
        lease.role_chunks_ = cls.chunks;
        lease.expert_ids_.assign(expert_ids, expert_ids + count);
        lease.phys_slots_.assign(count, missing);
        lease.slot_offsets_.resize(count);
        lease.already_ready_.assign(count, 0);
        lease.active_ = true;

        // Pass 1: Pin all existing hits (promoting probation -> proven hot).
        for (std::size_t i = 0; i < count; ++i) {
            const auto e = static_cast<std::size_t>(expert_ids[i]);
            ++stats_.requests;
            const std::size_t s = ls.slots[e];
            if (s != missing) {
                auto & entry = cls.entries[s];
                entry.state = SlotState::pinned;
                ++entry.pin_count;
                entry.last_use = ++clock_;
                if (entry.probation) {
                    entry.probation = false;
                    if (cls.probation_count > 0) --cls.probation_count;
                    ++stats_.prefetch_hits;
                }
                ++stats_.hits;
                if (entry.ready_fence != 0) {
                    fences_to_wait.push_back(entry.ready_fence);
                    fenced_slots.push_back(s);
                }
                lease.phys_slots_[i] = s;
                lease.slot_offsets_[i] = slot_offsets_for(cid, s);
                lease.already_ready_[i] = 1;
            }
        }

        // Pass 2: Allocate/evict cold slots for remaining misses.
        for (std::size_t i = 0; i < count; ++i) {
            if (lease.already_ready_[i]) {
                continue;
            }
            const auto e = static_cast<std::size_t>(expert_ids[i]);
            const std::size_t victim = select_victim_locked(cid);
            if (victim == missing) {
                lock.unlock();
                rollback_decode_lease(lease);
                throw Error(Failure::busy, "no evictable slot available in DeviceSlotPool");
            }
            auto & entry = cls.entries[victim];
            if (entry.state == SlotState::ready && entry.layer != missing) {
                layers_[entry.layer].slots[entry.expert] = missing;
                if (entry.probation) {
                    if (cls.probation_count > 0) --cls.probation_count;
                    ++stats_.probation_evictions;
                } else {
                    record_ghost(cls, entry.layer, entry.expert);
                    ++stats_.evictions;
                }
            }
            entry.layer = layer;
            entry.expert = e;
            entry.state = SlotState::reading;
            entry.probation = false;
            entry.pin_count = 1;
            entry.ready_fence = 0;
            entry.last_use = ++clock_;
            ls.demand_reading[e] = victim;
            stats_.miss_bytes += cp.stride;

            lease.phys_slots_[i] = victim;
            lease.slot_offsets_[i] = slot_offsets_for(cid, victim);
            lease.already_ready_[i] = 0;
        }
    }

    // Outside lock: enqueue GPU-side stream waits for any prefetched/async hit fences.
    for (std::size_t k = 0; k < fences_to_wait.size(); ++k) {
        const std::uint64_t f = fences_to_wait[k];
        if (!backend_->wait_fence_stream(DeviceStreamKind::compute, f)) {
            rollback_decode_lease(lease);
            throw Error(Failure::compute,
                        "DeviceSlotPool wait_fence_stream failed for fence " + std::to_string(f));
        }
        std::lock_guard<std::mutex> lock(mutex_);
        ++stats_.fence_stream_waits;
        if (backend_->query_fence(f)) {
            auto & entry = classes_[cid].entries[fenced_slots[k]];
            if (entry.ready_fence == f) {
                entry.ready_fence = 0;
            }
        }
    }

    return lease;
}

void DeviceSlotPool::commit_decode_lease(DecodeLease & lease, std::uint64_t ready_fence) noexcept {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!lease.active_ || lease.committed_) {
            return;
        }
        auto & ls = layers_[lease.layer_];
        auto & cls = classes_[lease.class_id_];
        for (std::size_t i = 0; i < lease.count_; ++i) {
            const std::size_t s = lease.phys_slots_[i];
            if (s == missing) continue;
            const auto e = static_cast<std::size_t>(lease.expert_ids_[i]);
            auto & entry = cls.entries[s];
            if (!lease.already_ready_[i]) {
                if (ls.demand_reading[e] == s) {
                    ls.demand_reading[e] = missing;
                }
                ls.slots[e] = s;
                entry.ready_fence = ready_fence;
            }
            if (entry.pin_count > 0) {
                --entry.pin_count;
            }
            entry.state = entry.pin_count > 0 ? SlotState::pinned : SlotState::ready;
        }
        lease.committed_ = true;
        lease.active_ = false;
    }
    ready_cv_.notify_all();
}

void DeviceSlotPool::rollback_decode_lease(DecodeLease & lease) noexcept {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!lease.active_ || lease.committed_) {
            return;
        }
        auto & ls = layers_[lease.layer_];
        auto & cls = classes_[lease.class_id_];
        for (std::size_t i = 0; i < lease.count_; ++i) {
            const std::size_t s = lease.phys_slots_[i];
            if (s == missing) continue;
            const auto e = static_cast<std::size_t>(lease.expert_ids_[i]);
            auto & entry = cls.entries[s];
            if (!lease.already_ready_[i]) {
                if (ls.demand_reading[e] == s) {
                    ls.demand_reading[e] = missing;
                }
                entry = SlotEntry{};
            } else {
                if (entry.pin_count > 0) {
                    --entry.pin_count;
                }
                entry.state = entry.pin_count > 0 ? SlotState::pinned : SlotState::ready;
            }
        }
        lease.active_ = false;
    }
    ready_cv_.notify_all();
}

void DeviceSlotPool::commit_prefetch_lease(PrefetchLease & lease, std::uint64_t ready_fence) noexcept {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!lease.active_ || lease.committed_) {
            return;
        }
        auto & ls = layers_[lease.layer_];
        auto & cls = classes_[lease.class_id_];
        const std::size_t s = lease.phys_slot_;
        if (ls.prefetch_reading[lease.expert_] == s) {
            ls.prefetch_reading[lease.expert_] = missing;
        }
        auto & entry = cls.entries[s];
        entry.state = SlotState::ready;
        entry.ready_fence = ready_fence;
        entry.probation_epoch = decode_group_epoch_;
        ls.slots[lease.expert_] = s;
        ++stats_.prefetch_ready;
        lease.committed_ = true;
        lease.active_ = false;
    }
    ready_cv_.notify_all();
}

void DeviceSlotPool::rollback_prefetch_lease(PrefetchLease & lease) noexcept {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!lease.active_ || lease.committed_) {
            return;
        }
        auto & ls = layers_[lease.layer_];
        auto & cls = classes_[lease.class_id_];
        const std::size_t s = lease.phys_slot_;
        if (ls.prefetch_reading[lease.expert_] == s) {
            ls.prefetch_reading[lease.expert_] = missing;
        }
        if (cls.entries[s].probation && cls.probation_count > 0) {
            --cls.probation_count;
        }
        cls.entries[s] = SlotEntry{};
        lease.active_ = false;
    }
    ready_cv_.notify_all();
}

std::uint64_t DeviceSlotPool::stage_expert_async(const ExpertSource & source,
                                                 PinnedRing & ring,
                                                 SlotPool * host_hs_pool,
                                                 std::size_t layer,
                                                 std::size_t expert,
                                                 const std::array<DeviceChunk, 3> & dst_chunks,
                                                 const std::array<std::size_t, 3> & dst_offsets,
                                                 bool * out_host_hs_hit) {
    std::array<std::size_t, 3> role_bytes{};
    std::size_t total_bytes = 0;
    for (std::size_t r = 0; r < 3; ++r) {
        if (!source.has_role(layer, roles[r])) {
            role_bytes[r] = 0;
            continue;
        }
        role_bytes[r] = source.block(layer, expert, roles[r]).bytes;
        total_bytes = capacity_add(total_bytes, role_bytes[r]);
    }

    auto staging = ring.acquire(0);
    if (!staging.valid() || staging.capacity() < total_bytes) {
        throw Error(Failure::insufficient_budget,
                    "PinnedRing slot too small for expert payload (" + std::to_string(total_bytes) +
                    " > " + std::to_string(staging.capacity()) + ")");
    }

    std::array<unsigned char *, 3> role_ptrs{};
    role_ptrs[0] = role_bytes[0] > 0 ? staging.data() : nullptr;
    role_ptrs[1] = role_bytes[1] > 0 ? (staging.data() + role_bytes[0]) : nullptr;
    role_ptrs[2] = role_bytes[2] > 0 ? (staging.data() + role_bytes[0] + role_bytes[1]) : nullptr;

    bool hs_hit = false;
    if (host_hs_pool && host_hs_pool->supports_layer(layer)) {
        bool all_copied = true;
        for (std::size_t r = 0; r < 3; ++r) {
            if (role_bytes[r] == 0) continue;
            if (!host_hs_pool->copy(layer, expert, roles[r], role_ptrs[r], role_bytes[r])) {
                all_copied = false;
                break;
            }
        }
        hs_hit = all_copied;
    }

    if (!hs_hit) {
        for (std::size_t r = 0; r < 3; ++r) {
            if (role_bytes[r] == 0) continue;
            const std::size_t got = source.read(layer, expert, roles[r], role_ptrs[r], role_bytes[r]);
            if (got != role_bytes[r]) {
                throw Error(Failure::short_read, "short read staging expert to PinnedRing");
            }
        }
        if (host_hs_pool && host_hs_pool->supports_layer(layer)) {
            host_hs_pool->retain(layer, expert, {role_ptrs[0], role_ptrs[1], role_ptrs[2]});
        }
    }

    for (std::size_t r = 0; r < 3; ++r) {
        if (role_bytes[r] == 0) continue;
        backend_->copy_h2d_async(dst_chunks[r], dst_offsets[r], role_ptrs[r], role_bytes[r],
                                 DeviceStreamKind::transfer_h2d);
    }
    const std::uint64_t fence = backend_->record_fence(DeviceStreamKind::transfer_h2d);
    staging.release(fence, total_bytes);

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (hs_hit) {
            ++stats_.host_hs_hits;
        } else {
            ++stats_.nvme_reads;
        }
        stats_.h2d_bytes += total_bytes;
    }
    if (out_host_hs_hit) {
        *out_host_hs_hit = hs_hit;
    }
    return fence;
}

DeviceSlotPoolStats DeviceSlotPool::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

} // namespace ppr
