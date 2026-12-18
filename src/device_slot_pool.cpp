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
    plan.safety_headroom_bytes = device.discrete_gpu
        ? compute_effective_desktop_headroom(plan.desktop_guard, device.total_vram_bytes)
        : plan.desktop_guard.safety_headroom_bytes;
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

    if (!config.class_weights.empty() && config.class_weights.size() != raw_classes.size()) {
        throw Error(Failure::invalid_group,
                    "DeviceSlotPool class_weights count does not match discovered BankClass count");
    }

    // 2. Estimate proportional slot target per raw class, and split any class whose
    // single-role array would exceed max_chunk_bytes into chunk-safe sub-classes.
    std::vector<double> raw_weights(raw_classes.size(), 0.0);
    double w_total = 0.0;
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
        w_total += raw_weights[c];
    }

    DeviceSlotPoolPlan plan;
    plan.max_chunk_bytes = max_chunk;
    plan.layers.resize(source.layers());
    for (std::size_t l = 0; l < source.layers(); ++l) {
        plan.layers[l] = DeviceSlotLayerPlan{l, SIZE_MAX, 0, 0, {0, 0, 0}};
    }

    const std::size_t guard = config.extra_guard_slots;
    for (std::size_t c = 0; c < raw_classes.size(); ++c) {
        const auto & rc = raw_classes[c];
        const std::size_t max_per_chunk = max_slots_within_chunk(rc.key, max_chunk, guard);
        if (max_per_chunk < rc.max_top_k) {
            throw Error(Failure::insufficient_budget,
                        "device max_chunk_bytes cannot hold even top_k experts for one role");
        }
        const std::size_t cap_full = capacity_mul(rc.layers.size(), source.experts());
        const double share = static_cast<double>(config.vram_cs_budget_bytes) * (raw_weights[c] / w_total);
        const std::size_t est_slots = std::min(cap_full, static_cast<std::size_t>(share / static_cast<double>(rc.stride)));
        std::size_t splits = 1;
        if (est_slots > max_per_chunk && rc.layers.size() > 1) {
            splits = std::min(rc.layers.size(), (est_slots + max_per_chunk - 1) / max_per_chunk);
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
            cls.max_top_k = 0;
            cls.stride = rc.stride;
            cls.effective_weight = raw_weights[c] * (static_cast<double>(count) /
                                                     static_cast<double>(rc.layers.size()));
            for (const std::size_t l : cls.layers) {
                const std::size_t le = source.layer_experts(l);
                const std::size_t lk = source.layer_top_k(l);
                cls.experts_per_layer = std::max(cls.experts_per_layer, le);
                cls.max_top_k = std::max(cls.max_top_k, lk);
                plan.layers[l] = DeviceSlotLayerPlan{
                    l, cls.class_id, le, lk, rc.key.role_bytes
                };
            }
            plan.classes.push_back(std::move(cls));
        }
    }

    // 3. Allocate slots across all (possibly split) classes under budget and max_chunk_bytes.
    const std::size_t n_cls = plan.classes.size();
    std::vector<bool> active(n_cls, true);
    std::vector<std::size_t> slots(n_cls, 0);

    for (std::size_t iter = 0; iter <= n_cls; ++iter) {
        double w_sum = 0.0;
        for (std::size_t c = 0; c < n_cls; ++c) {
            if (active[c]) {
                w_sum += plan.classes[c].effective_weight;
            }
        }
        if (!(w_sum > 0.0)) {
            break;
        }
        std::size_t used_bytes = 0;
        bool demoted = false;
        for (std::size_t c = 0; c < n_cls; ++c) {
            slots[c] = 0;
            if (!active[c]) {
                continue;
            }
            const auto & cls = plan.classes[c];
            const std::size_t chunk_cap = max_slots_within_chunk(cls.key, max_chunk, guard);
            const std::size_t model_cap = capacity_mul(cls.layers.size(), cls.experts_per_layer);
            const std::size_t hard_cap = std::min(chunk_cap, model_cap);
            const std::size_t share_bytes = static_cast<std::size_t>(
                static_cast<double>(config.vram_cs_budget_bytes) * (cls.effective_weight / w_sum));
            const std::size_t n = max_slots_within_budget(cls.key, share_bytes, hard_cap, guard);
            if (n < cls.max_top_k) {
                active[c] = false;
                demoted = true;
                break;
            }
            slots[c] = n;
            std::size_t bytes = 0;
            (void) role_chunk_sizes_for(cls.key, n + guard, bytes);
            used_bytes = capacity_add(used_bytes, bytes);
        }
        if (demoted) {
            continue;
        }
        // Top up remaining budget greedily by 1 slot at a time in weight order without exceeding chunk_cap.
        while (used_bytes < config.vram_cs_budget_bytes) {
            bool added = false;
            for (std::size_t c = 0; c < n_cls; ++c) {
                if (!active[c]) continue;
                const auto & cls = plan.classes[c];
                const std::size_t hard_cap = std::min(
                    max_slots_within_chunk(cls.key, max_chunk, guard),
                    capacity_mul(cls.layers.size(), cls.experts_per_layer));
                if (slots[c] >= hard_cap) continue;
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
        break;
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
