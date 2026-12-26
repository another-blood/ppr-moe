// HeteroExperts core lifecycle, allocation, turn-boundary controls and accessors.
#include "llama_hetero_internal.hpp"
#include "ppr/desktop_budget.hpp"
#include "ppr/pass_joint_solver.hpp"
#include "ppr/pass_planner.hpp"
#include "ppr/runtime_coordinator.hpp"
#include "ppr/startup_capacity.hpp"
#include "ppr/toml_config.hpp"

namespace ppr {
using namespace hetero_detail;

LiveDeviceVramReading query_effective_device_vram(
    ggml_backend_dev_t dev,
    bool allow_approx_sysfs_fallback) noexcept {
    LiveDeviceVramReading r;
    if (!dev) {
        return r;
    }
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(dev, &props);
    std::size_t free_b = props.memory_free;
    std::size_t total_b = props.memory_total;
    if (total_b == 0) {
        ggml_backend_dev_memory(dev, &free_b, &total_b);
    }
    r.total_bytes = static_cast<std::uint64_t>(total_b);
    r.api_free_bytes = static_cast<std::uint64_t>(free_b);
    r.effective_free_bytes = r.api_free_bytes;
    if (props.device_id != nullptr && props.device_id[0] != '\0') {
        r.pci_bus_id = props.device_id;
    }
    const bool is_uma_dev = (props.type == GGML_BACKEND_DEVICE_TYPE_IGPU) ||
                            is_metal_uma_device(dev);
    r.is_uma = is_uma_dev;
    const bool is_discrete = !is_uma_dev && (props.type == GGML_BACKEND_DEVICE_TYPE_GPU);
    if (is_discrete && r.total_bytes > 0) {
        SysfsVramInfo sysfs{};
        if (!r.pci_bus_id.empty()) {
            sysfs = query_linux_drm_vram_info(r.pci_bus_id, r.total_bytes);
        }
        if (!sysfs.available && allow_approx_sysfs_fallback) {
            sysfs = query_linux_drm_vram_info("", r.total_bytes);
        }
        if (sysfs.available) {
            r.sysfs_available = true;
            r.sysfs_free_bytes = sysfs.free_vram_bytes;
            r.sysfs_card = sysfs.card_name;
            r.sysfs_matched_by_pci = sysfs.matched_by_pci;
            r.sysfs_identity_ambiguous = sysfs.identity_ambiguous;
            if (r.pci_bus_id.empty() && !sysfs.pci_bus_id.empty()) {
                r.pci_bus_id = sysfs.pci_bus_id;
            }
            // P0-5: Never apply an ambiguous sysfs reading across identical-capacity multi-GPU cards,
            // as doing so attributes GPU 0's post-allocation free VRAM to an empty secondary GPU.
            if (!sysfs.identity_ambiguous) {
                r.effective_free_bytes = std::min(r.api_free_bytes, r.sysfs_free_bytes);
            }
        }
    } else if (is_uma_dev && r.total_bytes > 0) {
        // On UMA GPUs (AMD/Intel iGPU, Adreno, Apple Silicon Metal), clamp free pool by live OS
        // available RAM (including an explicit 0-byte cgroup ceiling) so unified allocations never
        // starve the OS or compositor. For ROCm/HIP integrated GPUs, use exact PCI-matched DRM GTT
        // and KFD CU count (>= 8 CUs) via resolve_rocm_uma_vram() so we never inflate total/free
        // above the kernel GTT pool or promote weak (< 8 CU) desktop iGPUs.
        const auto mem_avail_opt = query_host_mem_available_opt();
        const char * dname = ggml_backend_dev_name(dev);
        const bool is_rocm_hip_uma = (dname != nullptr) &&
            (std::strncmp(dname, "ROCm", 4) == 0 || std::strncmp(dname, "HIP", 3) == 0);
        if (is_rocm_hip_uma) {
            SysfsVramInfo sysfs{};
            std::uint32_t cu_count = 0u;
            if (!r.pci_bus_id.empty()) {
                sysfs = query_linux_drm_vram_info(r.pci_bus_id, 0);
                cu_count = query_linux_kfd_cu_count(r.pci_bus_id);
            }
            const EffectiveUmaVram uma = resolve_rocm_uma_vram(
                r.total_bytes, r.api_free_bytes, cu_count, sysfs, mem_avail_opt);
            r.total_bytes = uma.total_bytes;
            r.effective_free_bytes = uma.free_bytes;
        } else if (mem_avail_opt.has_value()) {
            r.effective_free_bytes = std::min(r.api_free_bytes, *mem_avail_opt);
        }
    }
    return r;
}

std::uint64_t HeteroExperts::device_vram_free_margin_bytes(std::size_t dev_idx) const noexcept {
    if (dev_idx >= devices_.size()) {
        return 0;
    }
    const auto & ds = devices_[dev_idx];
    const std::uint64_t reserves = capacity_add(
        capacity_add(ds.dev_stats.compute_workspace_bytes, ds.dev_stats.driver_misc_reserve_bytes),
        ds.vram_budget.safety_headroom_bytes);
    if (ds.gpu_backend == nullptr) {
        return 0ULL;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(ds.gpu_backend);
    if (!dev) {
        return 0ULL;
    }
    // A-P0-3: Use the exact same effective live VRAM reading (HIP/DRM min on discrete GPUs,
    // OS available RAM clamp on UMA) as planning and allocation.
    const LiveDeviceVramReading live = query_effective_device_vram(
        dev, /*allow_approx_sysfs_fallback=*/(dev_idx == 0 && devices_.size() == 1));
    return live.effective_free_bytes > reserves
        ? (live.effective_free_bytes - reserves)
        : 0ULL;
}

BankClassRebalanceResult rebalance_bank_class_slots_for_ubatch(
    const std::vector<BankClassSlotConstraint> & classes,
    std::uint64_t fixed_bytes,
    std::uint64_t budget_bytes,
    std::size_t external_ubatch_cap,
    const std::function<std::uint64_t(std::size_t, std::size_t, bool &)> & measure_class) {
    constexpr std::size_t kUnrestricted = std::numeric_limits<std::size_t>::max();
    constexpr std::size_t kNoIdx = std::numeric_limits<std::size_t>::max();
    const std::size_t n = classes.size();
    BankClassRebalanceResult res;
    res.slots.resize(n, 0);
    res.class_bytes.resize(n, 0);

    std::size_t active_count = 0;
    std::size_t orig_total_slots = 0;
    std::uint64_t orig_total_bytes = fixed_bytes;
    for (std::size_t c = 0; c < n; ++c) {
        res.slots[c] = classes[c].current_slots;
        if (!classes[c].active) {
            continue;
        }
        ++active_count;
        orig_total_slots += classes[c].current_slots;
        bool fits = true;
        res.class_bytes[c] = measure_class(c, classes[c].current_slots, fits);
        orig_total_bytes = capacity_add(orig_total_bytes, res.class_bytes[c]);
    }

    auto class_ub = [&](std::size_t c, std::size_t s) noexcept -> std::size_t {
        if (!classes[c].active) {
            return kUnrestricted;
        }
        if (classes[c].layer_experts > 0 && s >= classes[c].layer_experts) {
            return kUnrestricted;
        }
        const std::size_t tk = std::max<std::size_t>(1, classes[c].top_k);
        return std::max<std::size_t>(1, s / tk);
    };

    auto compute_min_ub = [&](const std::vector<std::size_t> & sl) noexcept -> std::size_t {
        std::size_t ub = kUnrestricted;
        for (std::size_t c = 0; c < n; ++c) {
            if (!classes[c].active) continue;
            ub = std::min(ub, class_ub(c, sl[c]));
        }
        return ub;
    };

    const std::size_t orig_min_ub = compute_min_ub(res.slots);
    res.old_min_ubatch = orig_min_ub;
    res.new_min_ubatch = orig_min_ub;
    res.old_total_bytes = orig_total_bytes;
    res.new_total_bytes = orig_total_bytes;

    const std::size_t eff_ext_cap = (external_ubatch_cap == 0) ? kUnrestricted : external_ubatch_cap;
    if (active_count < 2 || orig_min_ub == kUnrestricted || orig_min_ub >= eff_ext_cap) {
        return res;
    }

    const std::size_t max_slot_loss = std::max<std::size_t>(4, orig_total_slots / 10);
    auto top_up_headroom = [&](std::vector<std::size_t> & sl,
                               std::vector<std::uint64_t> & cb,
                               std::uint64_t & total_b) {
        for (;;) {
            std::size_t best_c = kNoIdx;
            double best_score = -1.0;
            std::uint64_t best_new_b = 0;
            for (std::size_t c = 0; c < n; ++c) {
                if (!classes[c].active || sl[c] >= classes[c].max_slots) continue;
                bool fits = true;
                const std::uint64_t next_b = measure_class(c, sl[c] + 1, fits);
                if (!fits) continue;
                const std::uint64_t cand_total = (total_b - cb[c]) + next_b;
                if (cand_total > budget_bytes) continue;
                // Prefer classes furthest below their proportional weight (or smallest slot count).
                const double score = static_cast<double>(classes[c].weight) /
                                     static_cast<double>(sl[c] + 1);
                if (score > best_score) {
                    best_score = score;
                    best_c = c;
                    best_new_b = next_b;
                }
            }
            if (best_c == kNoIdx) {
                break;
            }
            total_b = (total_b - cb[best_c]) + best_new_b;
            cb[best_c] = best_new_b;
            ++sl[best_c];
        }
    };

    // Phase A: Try lifting ALL active classes across their whole-layer expert threshold
    // (e.g., GLM-4.5-Air 125/144 -> 128/141) without dropping any donor below its own whole-layer threshold.
    bool can_all_whole_layer = true;
    bool has_donor_above_layer = false;
    for (std::size_t c = 0; c < n; ++c) {
        if (!classes[c].active) continue;
        if (classes[c].layer_experts == 0 || classes[c].layer_experts > classes[c].max_slots) {
            can_all_whole_layer = false;
            break;
        }
        if (res.slots[c] > classes[c].layer_experts) {
            has_donor_above_layer = true;
        }
    }
    if (can_all_whole_layer && has_donor_above_layer) {
        std::vector<std::size_t> cand = res.slots;
        std::vector<std::uint64_t> cand_b(n, 0);
        std::uint64_t cand_total = fixed_bytes;
        bool all_fit = true;
        for (std::size_t c = 0; c < n; ++c) {
            if (!classes[c].active) continue;
            cand[c] = std::max(cand[c], classes[c].layer_experts);
            bool fits = true;
            cand_b[c] = measure_class(c, cand[c], fits);
            if (!fits) {
                all_fit = false;
                break;
            }
            cand_total = capacity_add(cand_total, cand_b[c]);
        }
        if (all_fit) {
            while (cand_total > budget_bytes) {
                std::size_t best_d = kNoIdx;
                std::size_t best_excess = 0;
                for (std::size_t d = 0; d < n; ++d) {
                    if (!classes[d].active) continue;
                    if (cand[d] > classes[d].layer_experts) {
                        const std::size_t ex = cand[d] - classes[d].layer_experts;
                        if (ex > best_excess) {
                            best_excess = ex;
                            best_d = d;
                        }
                    }
                }
                if (best_d == kNoIdx) {
                    break;
                }
                --cand[best_d];
                bool fits = true;
                const std::uint64_t next_b = measure_class(best_d, cand[best_d], fits);
                cand_total = (cand_total - cand_b[best_d]) + next_b;
                cand_b[best_d] = next_b;
            }
            if (cand_total <= budget_bytes) {
                top_up_headroom(cand, cand_b, cand_total);
                std::size_t new_total_slots = 0;
                for (std::size_t c = 0; c < n; ++c) {
                    if (classes[c].active) new_total_slots += cand[c];
                }
                const std::size_t lost_slots = (orig_total_slots > new_total_slots)
                    ? (orig_total_slots - new_total_slots) : 0;
                if (lost_slots <= max_slot_loss && compute_min_ub(cand) == kUnrestricted) {
                    res.rebalanced = true;
                    res.new_min_ubatch = kUnrestricted;
                    res.new_total_bytes = cand_total;
                    res.slots = std::move(cand);
                    res.class_bytes = std::move(cand_b);
                    return res;
                }
            }
        }
    }

    // Phase B: Sub-layer bottleneck lift — when whole-layer for all classes cannot fit, greedily
    // raise the minimum class_ub across classes by borrowing slack from classes with strictly higher ub.
    std::vector<std::size_t> cur = res.slots;
    std::vector<std::uint64_t> cur_b = res.class_bytes;
    std::uint64_t cur_total = orig_total_bytes;
    std::size_t cur_min_ub = orig_min_ub;

    for (int iter = 0; iter < 64 && cur_min_ub < eff_ext_cap && cur_min_ub != kUnrestricted; ++iter) {
        const std::size_t target_ub = cur_min_ub + 1;
        std::vector<std::size_t> cand = cur;
        std::vector<std::uint64_t> cand_b = cur_b;
        std::uint64_t cand_total = cur_total;
        bool step_possible = true;

        for (std::size_t c = 0; c < n; ++c) {
            if (!classes[c].active) continue;
            if (class_ub(c, cand[c]) >= target_ub) continue;
            const std::size_t tk = std::max<std::size_t>(1, classes[c].top_k);
            std::size_t need_s = target_ub * tk;
            if (classes[c].layer_experts > 0) {
                need_s = std::min(need_s, classes[c].layer_experts);
            }
            if (need_s > classes[c].max_slots) {
                step_possible = false;
                break;
            }
            bool fits = true;
            const std::uint64_t next_b = measure_class(c, need_s, fits);
            if (!fits) {
                step_possible = false;
                break;
            }
            cand_total = (cand_total - cand_b[c]) + next_b;
            cand_b[c] = next_b;
            cand[c] = need_s;
        }
        if (!step_possible) {
            break;
        }
        while (cand_total > budget_bytes) {
            std::size_t best_d = kNoIdx;
            std::size_t best_ub_d = 0;
            std::size_t best_slack = 0;
            for (std::size_t d = 0; d < n; ++d) {
                if (!classes[d].active) continue;
                const std::size_t min_keep = std::max(classes[d].min_slots, std::size_t{1});
                if (cand[d] <= min_keep) continue;
                const std::size_t ub_after = class_ub(d, cand[d] - 1);
                if (ub_after < target_ub) continue;
                const std::size_t ub_now = class_ub(d, cand[d]);
                const std::size_t slack = cand[d] - min_keep;
                if (ub_now > best_ub_d || (ub_now == best_ub_d && slack > best_slack)) {
                    best_ub_d = ub_now;
                    best_slack = slack;
                    best_d = d;
                }
            }
            if (best_d == kNoIdx) {
                break;
            }
            --cand[best_d];
            bool fits = true;
            const std::uint64_t next_b = measure_class(best_d, cand[best_d], fits);
            cand_total = (cand_total - cand_b[best_d]) + next_b;
            cand_b[best_d] = next_b;
        }
        if (cand_total > budget_bytes) {
            break;
        }
        top_up_headroom(cand, cand_b, cand_total);
        std::size_t new_total_slots = 0;
        for (std::size_t c = 0; c < n; ++c) {
            if (classes[c].active) new_total_slots += cand[c];
        }
        const std::size_t lost_slots = (orig_total_slots > new_total_slots)
            ? (orig_total_slots - new_total_slots) : 0;
        const std::size_t cand_min_ub = compute_min_ub(cand);
        if (lost_slots > max_slot_loss || cand_min_ub <= cur_min_ub) {
            break;
        }
        cur = std::move(cand);
        cur_b = std::move(cand_b);
        cur_total = cand_total;
        cur_min_ub = cand_min_ub;
    }

    if (cur_min_ub > orig_min_ub) {
        res.rebalanced = true;
        res.new_min_ubatch = cur_min_ub;
        res.new_total_bytes = cur_total;
        res.slots = std::move(cur);
        res.class_bytes = std::move(cur_b);
    }
    return res;
}

std::uint64_t compute_auto_host_hs_budget_bytes(std::uint64_t mem_avail_bytes,
                                                std::uint64_t paged_expert_bytes,
                                                std::uint64_t staging_bytes,
                                                bool desktop_active) noexcept {
    if (mem_avail_bytes == 0 || paged_expert_bytes == 0) {
        return 0;
    }
    const std::uint64_t min_reserve = std::min<std::uint64_t>(
        desktop_active ? (4ULL << 30) : (2ULL << 30), mem_avail_bytes / 4ULL);
    const std::uint64_t frac_reserve = mem_avail_bytes / 7ULL; // ~14.3% safety margin (~11.7 GiB at 82 GiB avail)
    const std::uint64_t fixed_overhead = staging_bytes + (512ULL << 20);
    const std::uint64_t total_reserve = std::max(min_reserve, frac_reserve) + fixed_overhead;
    if (mem_avail_bytes <= total_reserve) {
        return 0;
    }
    const std::uint64_t usable = mem_avail_bytes - total_reserve;
    // Never over-allocate beyond paged expert payload (+2% + 64 MiB alignment slack).
    const std::uint64_t max_needed =
        paged_expert_bytes + (paged_expert_bytes / 50ULL) + (64ULL << 20);
    const std::uint64_t raw = std::min(usable, max_needed);
    constexpr std::uint64_t kGranularity = 16ULL << 20;
    return (raw / kGranularity) * kGranularity;
}

HeteroExperts::HeteroExperts(std::shared_ptr<const ExpertSource> source,
                             ggml_backend_t gpu_backend,
                             ggml_backend_buffer_type_t gpu_buft,
                             const HeteroExpertConfig & config)
    : HeteroExperts(
          source,
          std::vector<HeteroDeviceSpec>{HeteroDeviceSpec{gpu_backend, gpu_buft, 0}},
          std::vector<std::size_t>(source ? source->layers() : 0, 0),
          config) {}

HeteroExperts::HeteroExperts(std::shared_ptr<const ExpertSource> source,
                             std::vector<HeteroDeviceSpec> device_specs,
                             std::vector<std::size_t> layer_owner,
                             const HeteroExpertConfig & config)
    : source_(std::move(source)),
      config_(config),
      layer_owner_(std::move(layer_owner)) {
    try {
        if (!source_ || device_specs.empty()) {
            throw Error(Failure::invalid_group,
                        "HeteroExperts requires a valid ExpertSource and at least 1 GPU backend");
        }
        const std::size_t n_layers = source_->layers();
        const std::size_t n_devices = device_specs.size();
        if (layer_owner_.size() != n_layers) {
            throw Error(Failure::invalid_group,
                        "HeteroExperts layer_owner size (" + std::to_string(layer_owner_.size()) +
                        ") does not match model layers (" + std::to_string(n_layers) + ")");
        }
        for (std::size_t il = 0; il < n_layers; ++il) {
            if (!source_->is_moe_layer(il)) {
                layer_owner_[il] = kMissing;
                continue;
            }
            if (layer_owner_[il] >= n_devices) {
                throw Error(Failure::invalid_group,
                            "HeteroExperts MoE layer " + std::to_string(il) +
                            " has invalid owner GPU index " + std::to_string(layer_owner_[il]) +
                            " (expected 0.." + std::to_string(n_devices - 1) +
                            "; all MoE layers must reside on GPU backends in multi-GPU layer-split mode)");
            }
        }

        // Resolve virtual_to_phys mapping (identity when omitted; validated for looped architectures).
        if (config_.virtual_to_phys.empty()) {
            virtual_to_phys_.resize(n_layers);
            for (std::size_t il = 0; il < n_layers; ++il) {
                virtual_to_phys_[il] = il;
            }
        } else {
            virtual_to_phys_ = config_.virtual_to_phys;
            for (std::size_t v = 0; v < virtual_to_phys_.size(); ++v) {
                if (virtual_to_phys_[v] >= n_layers) {
                    throw Error(Failure::invalid_group,
                                "HeteroExperts virtual_to_phys[" + std::to_string(v) +
                                "] = " + std::to_string(virtual_to_phys_[v]) +
                                " out of physical layer range (" + std::to_string(n_layers) + ")");
                }
            }
        }
        const std::size_t n_virt_layers = virtual_to_phys_.size();
        first_moe_virt_layer_ = kMissing;
        for (std::size_t v = 0; v < n_virt_layers; ++v) {
            if (source_->is_moe_layer(virtual_to_phys_[v])) {
                first_moe_virt_layer_ = v;
                break;
            }
        }

        // Probe every participating GPU backend and classify topology fail-closed.
        max_cold_batch_tokens_ = std::clamp<std::size_t>(
            max_decode_batch_tokens(), 1, kMaxColdCpuBatchTokens);
        devices_.resize(n_devices);
        effective_max_chunks_.assign(n_devices, kDefaultMaxDeviceChunkBytes);
        total_owned_expert_bytes_ = 0;
        all_strong_uma_ = true;
        phys_is_resident_.assign(n_layers, false);

        for (std::size_t d = 0; d < n_devices; ++d) {
            const auto & spec = device_specs[d];
            if (!spec.backend || !spec.buft) {
                throw Error(Failure::invalid_group,
                            "HeteroExperts GPU backend/buft is null for device slot " + std::to_string(d));
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(spec.backend);
            if (!dev) {
                throw Error(Failure::unsupported,
                            "HeteroExperts GPU backend " + std::to_string(d) + " has no associated ggml device");
            }
            const enum ggml_backend_dev_type dev_type = ggml_backend_dev_type(dev);
            const bool is_metal_uma = is_metal_uma_device(dev);
            const bool is_discrete = !is_metal_uma && (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU);
            const bool is_igpu = is_metal_uma || (dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU);
            const LiveVramReading init_vram = query_effective_live_vram(
                dev, /*allow_approx_sysfs_fallback=*/(d == 0 && n_devices == 1));

            const std::string dev_desc = ggml_backend_dev_description(dev)
                ? ggml_backend_dev_description(dev)
                : (ggml_backend_dev_name(dev) ? ggml_backend_dev_name(dev) : "gpu");
            const std::string be_name = ggml_backend_name(spec.backend) ? ggml_backend_name(spec.backend) : "gpu";

            const std::uint32_t kfd_cus = (!init_vram.pci_bus_id.empty())
                ? query_linux_kfd_cu_count(init_vram.pci_bus_id)
                : 0u;
            const bool kfd_cu_too_weak = (kfd_cus > 0u && kfd_cus < 8u);
            const bool is_strong_uma =
                is_igpu && init_vram.total_bytes >= (4ULL << 30) && !kfd_cu_too_weak && !is_weak_igpu_description(dev_desc);

            if (!is_discrete && !is_strong_uma && !config_.allow_integrated_gpu) {
                throw Error(Failure::unsupported,
                            std::string("HeteroExperts refuses weak/non-GPU device '") +
                            dev_desc +
                            "'; select discrete GPU(s) or strong UMA GPU explicitly");
            }

            const bool is_vulkan = (be_name.rfind("Vulkan", 0) == 0 || be_name.rfind("vulkan", 0) == 0);
            constexpr std::uint64_t kVulkanMaxChunkBytes = 0xfffffffcULL; // 4 GiB - 4
            const std::size_t buft_max = ggml_backend_buft_get_max_size(spec.buft);
            std::uint64_t effective_max_chunk = kDefaultMaxDeviceChunkBytes;
            if (buft_max > 0) {
                effective_max_chunk = std::min<std::uint64_t>(effective_max_chunk, buft_max);
            }
            if (is_vulkan) {
                effective_max_chunk = std::min<std::uint64_t>(effective_max_chunk, kVulkanMaxChunkBytes);
                ggml_backend_dev_props dev_props{};
                ggml_backend_dev_get_props(dev, &dev_props);
                const std::string pci_id = dev_props.device_id ? dev_props.device_id : "";
                const std::uint64_t vk_sbr = vulkan_device_max_storage_buffer_range(
                    spec.device_index, dev_desc, pci_id);
                if (vk_sbr > 0) {
                    effective_max_chunk = std::min<std::uint64_t>(effective_max_chunk, vk_sbr);
                }
            }
            effective_max_chunks_[d] = effective_max_chunk;

            auto & ds = devices_[d];
            ds.gpu_backend = spec.backend;
            ds.gpu_buft = spec.buft;
            ds.device_index = spec.device_index;
            ds.is_metal_uma = is_metal_uma_device(dev);
            ds.device_info.backend_name = be_name;
            ds.device_info.device_name = dev_desc;
            ds.device_info.arch_name = ggml_backend_dev_name(dev) ? ggml_backend_dev_name(dev) : "";
            ds.device_info.pci_bus_id = init_vram.pci_bus_id;
            ds.device_info.device_index = spec.device_index;
            ds.device_info.total_vram_bytes = init_vram.total_bytes;
            ds.device_info.free_vram_bytes = init_vram.effective_free_bytes;
            ds.device_info.max_chunk_bytes = effective_max_chunk;
            ds.device_info.discrete_gpu = is_discrete;
            ds.device_info.topology = is_discrete
                ? DeviceTopologyClass::discrete_gpu
                : (is_strong_uma
                       ? DeviceTopologyClass::strong_uma_gpu
                       : (config_.allow_integrated_gpu ? DeviceTopologyClass::discrete_gpu
                                                       : DeviceTopologyClass::weak_igpu));
            if (ds.device_info.topology != DeviceTopologyClass::strong_uma_gpu) {
                all_strong_uma_ = false;
            }
            ds.display_probe = probe_device_display_for_device_info(ds.device_info, spec.device_index);
            ds.resolved_device_guard = resolve_device_desktop_vram_guard(
                config_.desktop_guard, ds.display_probe, config_.safety_headroom_bytes);
            ds.dev_stats.device_index = spec.device_index;
            ds.dev_stats.backend_name = be_name;
            ds.dev_stats.device_name = dev_desc;
            ds.dev_stats.topology = ds.device_info.topology;
        }

        // Partition owned layers and expert byte weights per GPU.
        for (std::size_t il = 0; il < n_layers; ++il) {
            if (!source_->is_moe_layer(il)) {
                continue;
            }
            const std::size_t d = layer_owner_[il];
            devices_[d].owned_layers.push_back(il);
            std::uint64_t layer_stride = 0;
            for (const auto role : roles) {
                if (source_->has_role(il, role)) {
                    layer_stride = capacity_add(layer_stride, source_->block(il, 0, role).bytes);
                }
            }
            const std::uint64_t layer_total = capacity_mul(layer_stride, source_->layer_experts(il));
            devices_[d].owned_expert_bytes = capacity_add(devices_[d].owned_expert_bytes, layer_total);
            total_owned_expert_bytes_ = capacity_add(total_owned_expert_bytes_, layer_total);
        }
        for (auto & ds : devices_) {
            ds.dev_stats.owned_layers = ds.owned_layers.size();
        }

        // Resolve all Type C runtime knobs uniformly through per-instance ResolvedRuntimeConfig
        // (preferred for instance isolation) or RuntimeOptions / server layers.
        const RuntimeOptions * scoped_rt = active_local_runtime_options();
        const bool has_frozen_rt = config_.resolved_runtime_config.has_value();
        ResolvedRuntimeConfig rt;
        if (has_frozen_rt) {
            rt = *config_.resolved_runtime_config;
        } else if (scoped_rt) {
            rt = resolve_runtime_config(*scoped_rt, /*resolve_io_backend=*/true);
        } else {
            AutoPresetContext auto_ctx;
            auto_ctx.enabled = true;
            auto_ctx.topology = devices_[0].device_info.topology;
            auto_ctx.env_class = (auto_ctx.topology == DeviceTopologyClass::strong_uma_gpu)
                ? EnvClass::type_b
                : (auto_ctx.topology == DeviceTopologyClass::discrete_gpu
                    ? EnvClass::type_c
                    : EnvClass::cpu_fallback);
            auto_ctx.backend = BackendPreference::auto_select;
            auto_ctx.model_expert_bytes = total_owned_expert_bytes_;
            {
                const auto broker = active_host_budget_broker();
                const auto mem_opt = broker
                    ? broker->initial_avail_host_bytes()
                    : query_host_mem_available_opt();
                auto_ctx.host_mem_available_bytes = mem_opt.value_or(0);
            }
            rt = resolve_server_runtime_config(auto_ctx, /*resolve_io_backend=*/true);
        }
        scattered_overrides_ = rt.scattered;
        const bool has_explicit_rt = has_frozen_rt || (scoped_rt != nullptr);
        normalize_pinned_sync_env(rt);

        // Enforce explicit GPU backend preference (e.g. PPR_BACKEND=metal / cuda / hip / vulkan)
        // consistently across llama-server and llama-cli before allocating any resources.
        if (rt.backend != BackendPreference::auto_select && rt.backend != BackendPreference::cpu) {
            auto backend_matches = [](BackendPreference want, const std::string & bname) -> bool {
                switch (want) {
                    case BackendPreference::vulkan:
                        return ascii_contains_icase(bname, "vulkan");
                    case BackendPreference::hip:
                        return ascii_contains_icase(bname, "rocm") || ascii_contains_icase(bname, "hip");
                    case BackendPreference::cuda:
                        return ascii_contains_icase(bname, "cuda") &&
                               !ascii_contains_icase(bname, "rocm") &&
                               !ascii_contains_icase(bname, "hip");
                    case BackendPreference::metal:
                        return ascii_contains_icase(bname, "mtl") || ascii_contains_icase(bname, "metal");
                    default:
                        return true;
                }
            };
            for (const auto & ds : devices_) {
                if (!backend_matches(rt.backend, ds.device_info.backend_name)) {
                    throw Error(Failure::unsupported,
                                std::string("requested backend '") + backend_preference_name(rt.backend) +
                                "' does not match active GPU backend '" + ds.device_info.backend_name + "'");
                }
            }
        }
        auto_opt_enabled_ = (rt.auto_opt == AutoOptMode::on);
        host_budget_broker_ = active_host_budget_broker();

        desktop_policy_rt_ = rt;
        aos_cache_setting_ = rt.aos_cache;
        aos_cache_dir_ = rt.aos_cache_dir;
        aos_pack_scope_ = rt.aos_pack_scope;
        aos_pack_min_free_bytes_ = rt.aos_pack_min_free_bytes;
        if (rt.has_authorized_desktop_policy) {
            config_.desktop_guard = rt.desktop_vram_guard;
        } else if (config_.desktop_guard == DesktopVramGuardMode::auto_detect) {
            config_.desktop_guard = rt.desktop_vram_guard;
        }
        // Single-source budget contract: honor per-instance TOML/CLI overrides first,
        // falling back to environment variables only when unset and not scoped.
        if (!config_.vram_cs_budget_explicit && config_.vram_cs_budget_bytes == 0) {
            if (rt.scattered.cs_budget.is_explicit_value()) {
                config_.vram_cs_budget_bytes = rt.scattered.cs_budget.value;
                config_.vram_cs_budget_explicit = true;
            } else if (!rt.scattered.cs_budget.is_explicit_auto() && !scoped_rt) {
                if (const auto env_cs = parse_optional_u64_env_with_alias(
                        "PPR_CS_BUDGET", "PPR_VRAM_CS_BUDGET", 0, std::numeric_limits<std::uint64_t>::max())) {
                    config_.vram_cs_budget_bytes = *env_cs;
                    config_.vram_cs_budget_explicit = true;
                }
            }
        }
        if (!config_.host_hs_budget_explicit && config_.host_hs_budget_bytes == 0) {
            if (rt.scattered.hs_budget.is_explicit_value()) {
                config_.host_hs_budget_bytes = rt.scattered.hs_budget.value;
                config_.host_hs_budget_explicit = true;
            } else if (!rt.scattered.hs_budget.is_explicit_auto() && !scoped_rt) {
                if (const auto env_hs = parse_optional_u64_env_with_alias(
                        "PPR_HS_BUDGET", "PPR_HOST_HS_BUDGET", 0, std::numeric_limits<std::uint64_t>::max())) {
                    config_.host_hs_budget_bytes = *env_hs;
                    config_.host_hs_budget_explicit = true;
                }
            }
        }
        if (has_explicit_rt || rt.sources.hetero_vram_policy != ConfigSource::default_value) {
            config_.vram_policy = rt.hetero_vram_policy;
        }
        if (has_explicit_rt || rt.sources.hetero_cold_cpu != ConfigSource::default_value) {
            config_.cold_cpu_mode = rt.hetero_cold_cpu;
        }
        // Runtime strict_exact safety net: forbid active Cold-CPU and elastic KV under strict_exact.
        if (rt.strict_exact) {
            if (config_.cold_cpu_mode == HeteroColdCpuMode::always_on) {
                throw Error(Failure::invalid_group,
                            "strict_exact forbids Cold-CPU cooperative decode");
            }
            config_.cold_cpu_mode = HeteroColdCpuMode::off;
            config_.elastic_kv.mode = ElasticKvBorrowMode::off;
        }
        resolved_ppr_preset_ = rt.ppr_preset;
        resolved_cold_cpu_source_ = rt.sources.hetero_cold_cpu;
        resolved_async_h2d_source_ = rt.sources.async_h2d;
        // When Cold-CPU is active (auto/on, i.e., non-exact mode), allow Cold-CPU inside
        // speculative verify batches by default; explicit config/env overrides take priority.
        if (rt.strict_exact) {
            config_.spec_cold_cpu = false;
        } else if (rt.scattered.spec_cold_cpu.is_explicit_value()) {
            config_.spec_cold_cpu = rt.scattered.spec_cold_cpu.value;
        } else if (rt.scattered.spec_cold_cpu.is_explicit_auto()) {
            config_.spec_cold_cpu = (config_.cold_cpu_mode != HeteroColdCpuMode::off);
        } else if (const char * sc_env = std::getenv("PPR_SPEC_COLD_CPU"); sc_env && *sc_env) {
            config_.spec_cold_cpu = env_flag_enabled("PPR_SPEC_COLD_CPU");
        } else if (!config_.spec_cold_cpu) {
            config_.spec_cold_cpu = (config_.cold_cpu_mode != HeteroColdCpuMode::off);
        }
        auto parse_cold_nvme_str = [&](const char * ap) {
            if (std::strcmp(ap, "workers") == 0) {
                cold_nvme_async_path_ = ColdNvmeAsyncPath::workers;
            } else if (std::strcmp(ap, "uring_async") == 0) {
                cold_nvme_async_path_ = ColdNvmeAsyncPath::uring_async;
            } else if (std::strcmp(ap, "uring_legacy") == 0) {
                cold_nvme_async_path_ = ColdNvmeAsyncPath::uring_legacy;
            } else {
                cold_nvme_async_path_ = ColdNvmeAsyncPath::auto_select;
            }
        };
        if (rt.scattered.cold_nvme_async_path.is_explicit_value()) {
            parse_cold_nvme_str(rt.scattered.cold_nvme_async_path.value.c_str());
        } else if (rt.scattered.cold_nvme_async_path.is_explicit_auto()) {
            cold_nvme_async_path_ = ColdNvmeAsyncPath::auto_select;
        } else if (const char * ap = std::getenv("PPR_COLD_NVME_ASYNC_PATH"); ap && *ap) {
            parse_cold_nvme_str(ap);
        }
        auto parse_cost_route_str = [&](const char * cr) {
            if (std::strcmp(cr, "off") == 0 || std::strcmp(cr, "0") == 0 || std::strcmp(cr, "false") == 0) {
                cold_hs_cost_route_mode_ = ColdHsCostRouteMode::off;
            } else if (std::strcmp(cr, "on") == 0 || std::strcmp(cr, "1") == 0 || std::strcmp(cr, "true") == 0) {
                cold_hs_cost_route_mode_ = ColdHsCostRouteMode::always_on;
            } else {
                cold_hs_cost_route_mode_ = ColdHsCostRouteMode::auto_select;
            }
        };
        if (rt.scattered.cold_hs_cost_route.is_explicit_value()) {
            parse_cost_route_str(rt.scattered.cold_hs_cost_route.value.c_str());
        } else if (rt.scattered.cold_hs_cost_route.is_explicit_auto()) {
            cold_hs_cost_route_mode_ = ColdHsCostRouteMode::auto_select;
        } else if (const char * cr = std::getenv("PPR_COLD_HS_COST_ROUTE"); cr && *cr) {
            parse_cost_route_str(cr);
        }
        if (rt.scattered.multi_seq_place.is_explicit_value()) {
            multi_seq_place_enabled_ = rt.scattered.multi_seq_place.value;
        } else if (rt.scattered.multi_seq_place.is_unset()) {
            if (const char * ms_env = std::getenv("PPR_HETERO_MULTI_SEQ_PLACE"); ms_env && *ms_env) {
                multi_seq_place_enabled_ = env_flag_enabled("PPR_HETERO_MULTI_SEQ_PLACE");
            }
        }
        if (rt.scattered.slot_rebalance.is_explicit_value()) {
            slot_rebalance_enabled_ = rt.scattered.slot_rebalance.value;
        } else if (rt.scattered.slot_rebalance.is_explicit_auto()) {
            slot_rebalance_enabled_ = true;
        } else {
            slot_rebalance_enabled_ = !env_flag_disabled("PPR_HETERO_SLOT_REBALANCE");
        }
        if (rt.scattered.metal_direct_shared.is_explicit_value()) {
            metal_direct_shared_enabled_ = rt.scattered.metal_direct_shared.value;
        } else if (rt.scattered.metal_direct_shared.is_explicit_auto()) {
            metal_direct_shared_enabled_ = true;
        } else {
            metal_direct_shared_enabled_ = !env_flag_disabled("PPR_METAL_DIRECT_SHARED");
        }
        desktop_vram_max_pct_ = rt.desktop_vram_max_pct;
        if (desktop_policy_rt_.has_authorized_desktop_policy &&
            desktop_vram_max_pct_ > kHardPoolPctCeiling) {
            desktop_vram_max_pct_ = kHardPoolPctCeiling;
        }
        // Refresh per-device resolved guards using the policy-authorized runtime config.
        for (auto & ds : devices_) {
            if (desktop_policy_rt_.has_authorized_desktop_policy) {
                ds.resolved_device_guard = resolve_authorized_device_desktop_guard(
                    desktop_policy_rt_, ds.device_info, ds.display_probe,
                    ds.device_index, config_.safety_headroom_bytes,
                    nullptr, nullptr, &ds.authorized_budget);
                if (ds.authorized_budget.matched) {
                    ds.mem_pool_id = ds.authorized_budget.mem_pool_id;
                }
            } else {
                ds.authorized_budget = AuthorizedDeviceBudgetSnapshot{};
                ds.resolved_device_guard = resolve_device_desktop_vram_guard(
                    config_.desktop_guard, ds.display_probe, config_.safety_headroom_bytes);
            }
        }
        // Detect Adreno Vulkan devices and enforce default safe ubatch ceiling of 8.
        // Override with adreno_max_ubatch=0 (disable) or 1..512.
        for (auto & ds : devices_) {
            if (ascii_contains_icase(ds.device_info.backend_name, "vulkan") &&
                ascii_contains_icase(ds.device_info.device_name, "adreno")) {
                ds.is_adreno_vulkan = true;
                has_adreno_vulkan_ = true;
            }
        }
        if (has_adreno_vulkan_) {
            adreno_max_ubatch_limit_ = 8U;
            if (rt.scattered.adreno_max_ubatch.is_explicit_value()) {
                const std::uint32_t v = rt.scattered.adreno_max_ubatch.value;
                adreno_max_ubatch_limit_ = (v == 0U)
                    ? 0U
                    : static_cast<std::size_t>(std::min<std::uint32_t>(v, 512U));
            } else if (rt.scattered.adreno_max_ubatch.is_unset()) {
                if (const char * aub = std::getenv("PPR_ADRENO_MAX_UBATCH"); aub && *aub) {
                    char * end = nullptr;
                    const unsigned long long parsed = std::strtoull(aub, &end, 10);
                    if (end != aub) {
                        adreno_max_ubatch_limit_ = (parsed == 0ULL)
                            ? 0U
                            : static_cast<std::size_t>(std::min<unsigned long long>(parsed, 512ULL));
                    }
                }
            }
            if (adreno_max_ubatch_limit_ > 0U) {
                safe_ubatch_limit_ = (safe_ubatch_limit_ == kMissing)
                    ? adreno_max_ubatch_limit_
                    : std::min(safe_ubatch_limit_, adreno_max_ubatch_limit_);
            }
        }
        if (config_.lookahead_prefetch) {
            std::fprintf(stderr,
                         "[ppr-hetero] WARNING: lookahead_prefetch (legacy L+1 heuristic prefetch) was "
                         "removed in v0.6.1; ignoring. Use PPRHOT01, PPR_HS_WARMER, and PPR_COLD_NVME_ASYNC_PATH=auto.\n");
            config_.lookahead_prefetch = false;
        }
        if (has_explicit_rt || rt.sources.hetero_max_promo_per_layer != ConfigSource::default_value) {
            config_.max_promotions_per_layer = rt.hetero_max_promo_per_layer;
        }
        if (rt.sources.hetero_max_promo_per_layer != ConfigSource::default_value) {
            config_.freq2q_max_promo_per_layer_explicit = true;
        }
        if (has_explicit_rt || rt.sources.hetero_promo_hysteresis != ConfigSource::default_value) {
            config_.vram_promo_hysteresis = rt.hetero_promo_hysteresis;
        }
        if (rt.sources.hetero_promo_hysteresis != ConfigSource::default_value) {
            config_.freq2q_promo_hysteresis_explicit = true;
        }
        if (has_explicit_rt || rt.sources.hetero_promo_grace != ConfigSource::default_value) {
            config_.vram_promo_grace_steps = rt.hetero_promo_grace;
        }
        if (rt.sources.hetero_promo_grace != ConfigSource::default_value) {
            config_.freq2q_promo_grace_explicit = true;
        }
        if (has_explicit_rt || rt.sources.hetero_evict_cooldown != ConfigSource::default_value) {
            config_.vram_evict_cooldown_steps = rt.hetero_evict_cooldown;
        }
        if (rt.sources.hetero_evict_cooldown != ConfigSource::default_value) {
            config_.freq2q_evict_cooldown_explicit = true;
        }
        if (has_explicit_rt || rt.sources.hetero_prefill_protect_decode_hot != ConfigSource::default_value) {
            config_.prefill_protect_decode_hot = rt.hetero_prefill_protect_decode_hot;
        }
        if (rt.sources.hetero_prefill_protect_decode_hot != ConfigSource::default_value) {
            config_.prefill_protect_decode_hot_explicit = true;
        }
        freq2q_promo_hysteresis_explicit_ = config_.freq2q_promo_hysteresis_explicit;
        freq2q_evict_cooldown_explicit_ = config_.freq2q_evict_cooldown_explicit;
        freq2q_promo_grace_explicit_ = config_.freq2q_promo_grace_explicit;
        freq2q_max_promo_per_layer_explicit_ = config_.freq2q_max_promo_per_layer_explicit;
        prefill_protect_decode_hot_explicit_ =
            config_.prefill_protect_decode_hot_explicit || config_.prefill_protect_decode_hot;
        prefill_protect_decode_hot_enabled_ = config_.prefill_protect_decode_hot;
        if (has_explicit_rt || rt.sources.hetero_hs_tiering != ConfigSource::default_value) {
            config_.hs_cold_warm_tiering = (rt.hetero_hs_tiering != HeteroHsTieringMode::off);
        }
        if (has_explicit_rt || rt.sources.hetero_resident_mode != ConfigSource::default_value) {
            config_.enable_resident_layers = rt.hetero_resident_mode;
        }
        if (has_explicit_rt || rt.sources.hetero_paged_floor_pct != ConfigSource::default_value) {
            config_.explicit_paged_floor_pct = rt.hetero_paged_floor_pct;
        }
        if (has_explicit_rt || rt.sources.hetero_resident_routes != ConfigSource::default_value) {
            config_.resident_route_observation = rt.hetero_resident_routes;
        }
        if (has_explicit_rt || rt.sources.hetero_adaptive_ubatch != ConfigSource::default_value) {
            config_.adaptive_ubatch = rt.hetero_adaptive_ubatch;
        }
        if (has_explicit_rt || rt.sources.hetero_driver_reserve != ConfigSource::default_value) {
            config_.driver_misc_reserve_bytes = rt.hetero_driver_reserve;
        }
        if (rt.hetero_io_threads > 0) {
            config_.io_threads = rt.hetero_io_threads;
        } else if (config_.io_threads == 0) {
            const unsigned hc = std::thread::hardware_concurrency();
            const std::size_t max_auto_io = (!devices_.empty() && devices_[0].is_metal_uma) ? 4u : 8u;
            config_.io_threads = std::clamp<std::size_t>(hc > 0 ? (hc / 2) : 4, 1, max_auto_io);
        }
        if (rt.hetero_cold_threads > 0) {
            config_.cold_cpu_threads = std::clamp(rt.hetero_cold_threads, 1, 64);
        } else if (config_.cold_cpu_threads > 0) {
            // Respect explicit C++ caller value identically to env/CLI explicit value.
            config_.cold_cpu_threads = std::clamp(config_.cold_cpu_threads, 1, 64);
        } else {
            // Empirical sweet spot for DRAM-bound small-batch Cold-CPU GEMV (auto only):
            // <= 6 threads for single-stream (-np 1), <= 8 threads for multi-concurrency (-np >= 2).
            const int thread_cap = (config_.n_seq_max > 1) ? 8 : 6;
            const unsigned hc = std::thread::hardware_concurrency();
            const int default_n = hc > 0 ? static_cast<int>(hc / 2) : 4;
            config_.cold_cpu_threads = std::clamp(default_n > 2 ? (default_n - 2) : default_n, 1, thread_cap);
        }
        uma_host_hs_override_ = rt.hetero_uma_host_hs;
        use_io_uring_ = (rt.io_engine_effective == IoEngine::io_uring);
        uring_qd_ = std::clamp<std::size_t>(rt.io_uring_qd > 0 ? rt.io_uring_qd : 32, 4, 128);
        if (config_.direct_io_mode.has_value()) {
            direct_io_mode_ = *config_.direct_io_mode;
        } else if (has_explicit_rt || rt.sources.io_uring_direct != ConfigSource::default_value) {
            direct_io_mode_ = rt.io_uring_direct;
        } else {
            direct_io_mode_ = source_->direct_io_mode();
        }
        if (!source_->has_direct_io()) {
            direct_io_mode_ = IoDirectMode::off;
        }
        async_overlap_mode_ = rt.async_overlap;
        async_h2d_mode_ = (rt.async_overlap == AsyncOverlapMode::off) ? AsyncOverlapMode::off : rt.async_h2d;
        std::optional<AsyncOverlapMode> dual_branch_override = config_.async_dual_branch;
        if (!dual_branch_override.has_value()) {
            if (rt.scattered.async_dual_branch.is_explicit_value()) {
                dual_branch_override = rt.scattered.async_dual_branch.value;
            } else if (rt.scattered.async_dual_branch.is_explicit_auto()) {
                dual_branch_override = AsyncOverlapMode::auto_select;
            }
        }
        async_dual_branch_mode_ = resolve_async_dual_branch_mode(dual_branch_override);
        vk_async_h2d_min_bytes_ = config_.vk_async_h2d_min_bytes;
        if (rt.scattered.vk_async_h2d_min_bytes.is_explicit_value()) {
            vk_async_h2d_min_bytes_ = rt.scattered.vk_async_h2d_min_bytes.value;
        } else if (rt.scattered.vk_async_h2d_min_bytes.is_unset()) {
            if (const char * v = std::getenv("PPR_VK_ASYNC_H2D_MIN_BYTES"); v && v[0] != '\0') {
                char * end = nullptr;
                const unsigned long long parsed = std::strtoull(v, &end, 10);
                if (end != v) {
                    std::uint64_t scale = 1ULL;
                    if (*end == 'k' || *end == 'K') {
                        scale = 1024ULL;
                    } else if (*end == 'm' || *end == 'M') {
                        scale = 1024ULL * 1024ULL;
                    } else if (*end == 'g' || *end == 'G') {
                        scale = 1024ULL * 1024ULL * 1024ULL;
                    }
                    vk_async_h2d_min_bytes_ = static_cast<std::uint64_t>(parsed) * scale;
                }
            }
        }
        stats_.async_overlap_mode = async_overlap_mode_;
        stats_.async_h2d_mode = async_h2d_mode_;
        stats_.vk_async_h2d_min_bytes = vk_async_h2d_min_bytes_;
        l1l2_antipingpong_enabled_ = (rt.sources.l1l2_antipingpong != ConfigSource::default_value)
            ? rt.l1l2_antipingpong
            : config_.l1l2_antipingpong;
        spec_adaptive_d_mode_str_ = rt.spec_adaptive_d;
        hotspot_profile_path_ = config_.hotspot_profile_path;
        if (hotspot_profile_path_.empty()) {
            if (rt.scattered.hotspot_profile.is_explicit_value()) {
                hotspot_profile_path_ = rt.scattered.hotspot_profile.value;
            } else if (rt.scattered.hotspot_profile.is_unset()) {
                if (const char * v = std::getenv("PPR_HOTSPOT_PROFILE"); v && v[0] != '\0') {
                    hotspot_profile_path_ = v;
                }
            }
        }
        hotspot_prefill_vram_enabled_ = config_.hotspot_prefill_vram;
        if (rt.scattered.hotspot_prefill_vram.is_explicit_value()) {
            hotspot_prefill_vram_enabled_ = rt.scattered.hotspot_prefill_vram.value;
        } else if (rt.scattered.hotspot_prefill_vram.is_unset()) {
            if (const char * v = std::getenv("PPR_HOTSPOT_PREFILL_VRAM"); v && v[0] != '\0') {
                hotspot_prefill_vram_enabled_ =
                    !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 ||
                      std::strcmp(v, "OFF") == 0 || std::strcmp(v, "false") == 0 ||
                      std::strcmp(v, "no") == 0);
            }
        }
        {
            std::size_t max_exp = 0;
            for (std::size_t pl = 0; pl < source_->layers(); ++pl) {
                if (source_->is_moe_layer(pl)) {
                    max_exp = std::max(max_exp, source_->layer_experts(pl));
                }
            }
            max_moe_experts_ = static_cast<std::uint32_t>(max_exp);
            if (!source_->model_path().empty()) {
                try {
                    const auto fp = compute_model_fingerprint_from_gguf(source_->model_path());
                    model_fingerprint_ = fp.sha256;
                    model_n_embd_ = fp.n_embd;
                } catch (...) {
                    // Synthetic/in-memory unit-test ExpertSource without a GGUF file on disk.
                    model_fingerprint_.fill(0);
                    model_n_embd_ = 0;
                }
            }
        }

        layer_decode_stats_.assign(source_->layers(), {});
        if (config_.hs_warmer_mode.has_value()) {
            hs_warmer_mode_ = *config_.hs_warmer_mode;
            hs_warmer_explicit_ = true;
        } else if (rt.scattered.hs_warmer.is_explicit_value()) {
            const std::string & v = rt.scattered.hs_warmer.value;
            if (v == "off" || v == "0" || v == "false") hs_warmer_mode_ = HeteroHsWarmerMode::off;
            else if (v == "sync") hs_warmer_mode_ = HeteroHsWarmerMode::sync;
            else if (v == "on" || v == "1" || v == "true") hs_warmer_mode_ = HeteroHsWarmerMode::on;
            else hs_warmer_mode_ = HeteroHsWarmerMode::auto_select;
            hs_warmer_explicit_ = true;
        } else if (rt.scattered.hs_warmer.is_explicit_auto()) {
            hs_warmer_mode_ = HeteroHsWarmerMode::auto_select;
            hs_warmer_explicit_ = true;
        } else {
            hs_warmer_mode_ = parse_hs_warmer_env(hs_warmer_explicit_);
            if (!hs_warmer_explicit_ && !auto_opt_enabled_) {
                hs_warmer_mode_ = HeteroHsWarmerMode::off;
            }
        }
        if (config_.pinned_hs_cap_bytes.has_value()) {
            pinned_hs_cap_bytes_ = config_.pinned_hs_cap_bytes;
            pinned_hs_explicit_ = true;
        } else if (rt.scattered.pinned_hs_cap_mib.is_explicit_value()) {
            const std::uint64_t mib = rt.scattered.pinned_hs_cap_mib.value;
            pinned_hs_cap_bytes_ = (mib > (std::numeric_limits<std::uint64_t>::max() >> 20))
                ? std::numeric_limits<std::uint64_t>::max()
                : (mib << 20);
            pinned_hs_explicit_ = true;
        } else if (rt.scattered.pinned_hs_cap_mib.is_explicit_auto()) {
            pinned_hs_cap_bytes_ = std::nullopt;
            pinned_hs_explicit_ = true;
        } else {
            pinned_hs_cap_bytes_ = parse_pinned_hs_cap_env(pinned_hs_explicit_);
            if (!pinned_hs_explicit_ && !auto_opt_enabled_) {
                pinned_hs_cap_bytes_ = 0ULL;
            }
        }
        if (rt.scattered.hetero_trace_out.is_explicit_value()) {
            trace_out_path_ = rt.scattered.hetero_trace_out.value;
        } else if (rt.scattered.hetero_trace_out.is_unset()) {
            if (const char * trace_out = std::getenv("PPR_HETERO_TRACE_OUT"); trace_out && *trace_out) {
                trace_out_path_ = trace_out;
            }
        }
        if (rt.scattered.hetero_stage_trace.is_explicit_value()) {
            stage_trace_enabled_ = rt.scattered.hetero_stage_trace.value || !trace_out_path_.empty();
        } else if (rt.scattered.hetero_stage_trace.is_unset()) {
            stage_trace_enabled_ = env_flag_enabled("PPR_HETERO_STAGE_TRACE") || !trace_out_path_.empty();
        } else {
            stage_trace_enabled_ = !trace_out_path_.empty();
        }
        if (rt.scattered.l2_device_timing.is_explicit_value()) {
            l2_device_timing_enabled_ = rt.scattered.l2_device_timing.value;
        } else if (rt.scattered.l2_device_timing.is_unset()) {
            l2_device_timing_enabled_ = env_flag_enabled("PPR_L2_DEVICE_TIMING");
        }
        if (rt.scattered.route_block_trace.is_explicit_value()) {
            route_block_trace_enabled_ = rt.scattered.route_block_trace.value;
        } else if (rt.scattered.route_block_trace.is_unset()) {
            route_block_trace_enabled_ = env_flag_enabled("PPR_ROUTE_BLOCK_TRACE");
        }
        stats_.stage_trace_enabled = stage_trace_enabled_;
        if (stage_trace_enabled_) {
            trace_origin_ns_ = steady_now_ns();
            if (!trace_out_path_.empty()) {
                trace_events_.reserve(4096);
            }
        }
        if (rt.scattered.hetero_trace_roctx.is_explicit_value()) {
            roctx_enabled_ = rt.scattered.hetero_trace_roctx.value;
        } else if (rt.scattered.hetero_trace_roctx.is_unset()) {
            roctx_enabled_ = env_flag_enabled("PPR_HETERO_TRACE_ROCTX");
        }
        if (roctx_enabled_) {
            auto load_sym = [](void * h, const char * sym) -> void * {
                return dlsym(h, sym);
            };
            void * p_push = load_sym(RTLD_DEFAULT, "roctxRangePushA");
            void * p_pop = load_sym(RTLD_DEFAULT, "roctxRangePop");
            void * p_mark = load_sym(RTLD_DEFAULT, "roctxMarkA");
            if (!p_push || !p_pop) {
                const char * candidates[] = { "libroctx64.so.4", "libroctx64.so", "librocprofiler-sdk-roctx.so.1", "librocprofiler-sdk-roctx.so" };
                for (const char * lib : candidates) {
                    roctx_dl_handle_ = dlopen(lib, RTLD_LAZY | RTLD_LOCAL);
                    if (roctx_dl_handle_) {
                        p_push = load_sym(roctx_dl_handle_, "roctxRangePushA");
                        p_pop = load_sym(roctx_dl_handle_, "roctxRangePop");
                        p_mark = load_sym(roctx_dl_handle_, "roctxMarkA");
                        if (p_push && p_pop) {
                            break;
                        }
                        dlclose(roctx_dl_handle_);
                        roctx_dl_handle_ = nullptr;
                    }
                }
            }
            if (p_push && p_pop) {
                roctx_range_push_fn_ = reinterpret_cast<int (*)(const char *)>(p_push);
                roctx_range_pop_fn_ = reinterpret_cast<int (*)()>(p_pop);
                roctx_mark_fn_ = reinterpret_cast<void (*)(const char *)>(p_mark);
            } else {
                roctx_enabled_ = false;
            }
        }

        resolved_probe_ = config_.desktop_probe_override
            ? *config_.desktop_probe_override
            : probe_desktop_environment();
        if (desktop_policy_rt_.has_authorized_desktop_policy && !devices_.empty()) {
            resolved_guard_ = devices_[0].resolved_device_guard;
            for (std::size_t di = 1u; di < devices_.size(); ++di) {
                const auto & dg = devices_[di].resolved_device_guard;
                if (dg.guard_active) {
                    resolved_guard_.guard_active = true;
                }
                if (dg.unsafe_override_warning) {
                    resolved_guard_.unsafe_override_warning = true;
                }
                resolved_guard_.safety_headroom_bytes =
                    std::max(resolved_guard_.safety_headroom_bytes, dg.safety_headroom_bytes);
                resolved_guard_.min_free_vram_guard_bytes =
                    std::max(resolved_guard_.min_free_vram_guard_bytes, dg.min_free_vram_guard_bytes);
            }
        } else {
            resolved_guard_ = resolve_desktop_vram_guard(
                config_.desktop_guard, resolved_probe_, config_.safety_headroom_bytes);
        }

        if (resolved_guard_.unsafe_override_warning) {
            std::fprintf(stderr,
                         "[ppr-hetero] WARNING: desktop-vram-guard=off while desktop session is active (%s); "
                         "VRAM exhaustion may crash Wayland/X11 compositor\n",
                         resolved_probe_.reason.c_str());
            for (const auto & ds : devices_) {
                if (ds.resolved_device_guard.unsafe_override_warning) {
                    const std::string & sid = !ds.display_probe.stable_device_id.empty()
                        ? ds.display_probe.stable_device_id
                        : ds.device_info.pci_bus_id;
                    std::fprintf(stderr,
                                 "[ppr-hetero] WARNING: high-risk guard override on gpu[%d] stable_device_id=%s "
                                 "pool=%u reason=%s\n",
                                 ds.device_index,
                                 sid.empty() ? "<unknown>" : sid.c_str(),
                                 ds.mem_pool_id,
                                 ds.display_probe.probe_reason.empty() ? "override" : ds.display_probe.probe_reason.c_str());
                }
            }
        }

        // Create tiny host slot_map tensors upfront (~24 KiB for 48L) so probe dry-runs and
        // finalized paged graphs share identical slot_map addresses.
        const bool alloc_miss_slot_maps = ggml_ext::TransferBridge::has_dual_stream_async_h2d();
        const std::size_t host_ctx_tensors = (alloc_miss_slot_maps ? 2U : 1U) * n_virt_layers + 8U;
        host_ctx_ = ggml_init({ggml_tensor_overhead() * host_ctx_tensors, nullptr, true});
        if (!host_ctx_) {
            throw Error(Failure::allocation, "failed to create HeteroExperts host ggml_context");
        }
        slot_maps_.assign(n_virt_layers, nullptr);
        host_slot_map_ptrs_.assign(n_virt_layers, nullptr);
        if (alloc_miss_slot_maps) {
            miss_slot_maps_.assign(n_virt_layers, nullptr);
            host_miss_slot_map_ptrs_.assign(n_virt_layers, nullptr);
        }
        for (std::size_t v = 0; v < n_virt_layers; ++v) {
            const std::size_t phys_il = virtual_to_phys_[v];
            if (!source_->is_moe_layer(phys_il)) {
                continue;
            }
            ggml_tensor * sm = ggml_new_tensor_2d(
                host_ctx_, GGML_TYPE_I32, 1, static_cast<std::int64_t>(source_->layer_experts(phys_il)));
            ggml_format_name(sm, "ppr.hetero.slot_map.%zu", v);
            slot_maps_[v] = sm;
            slot_map_to_layer_[sm] = v;
            if (alloc_miss_slot_maps) {
                ggml_tensor * msm = ggml_new_tensor_2d(
                    host_ctx_, GGML_TYPE_I32, 1, static_cast<std::int64_t>(source_->layer_experts(phys_il)));
                ggml_format_name(msm, "ppr.hetero.miss_slot_map.%zu", v);
                miss_slot_maps_[v] = msm;
                miss_slot_map_to_layer_[msm] = v;
            }
        }
        slot_map_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(host_ctx_, ggml_backend_cpu_buffer_type());
        if (!slot_map_buf_) {
            throw Error(Failure::allocation, "failed to allocate host slot_map tensors");
        }
        ggml_backend_buffer_set_usage(slot_map_buf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (std::size_t v = 0; v < n_virt_layers; ++v) {
            if (slot_maps_[v]) {
                host_slot_map_ptrs_[v] = static_cast<std::int32_t *>(slot_maps_[v]->data);
                std::memset(host_slot_map_ptrs_[v], 0, ggml_nbytes(slot_maps_[v]));
            }
            if (alloc_miss_slot_maps && miss_slot_maps_[v]) {
                host_miss_slot_map_ptrs_[v] = static_cast<std::int32_t *>(miss_slot_maps_[v]->data);
                std::memset(host_miss_slot_map_ptrs_[v], 0, ggml_nbytes(miss_slot_maps_[v]));
            }
        }

        if (config_.defer_allocation) {
            init_probe_tensors();
        } else {
            std::vector<HeteroDeviceLedgerInput> default_ledgers(n_devices);
            for (std::size_t d = 0; d < n_devices; ++d) {
                default_ledgers[d].model_resident_non_expert_bytes = source_->resident_tensor_bytes();
                default_ledgers[d].kv_and_ssm_bytes = 0;
                default_ledgers[d].compute_workspace_bytes = config_.compute_workspace_reserve_bytes;
                default_ledgers[d].driver_misc_reserve_bytes = config_.driver_misc_reserve_bytes;
            }
            finalize_allocation(default_ledgers);
        }
    } catch (...) {
        cleanup();
        throw;
    }
}

void HeteroExperts::init_probe_tensors() {
    const std::size_t n_layers = source_->layers();
    for (std::size_t d = 0; d < devices_.size(); ++d) {
        auto & ds = devices_[d];
        ds.probe_tensors.assign(n_layers, {nullptr, nullptr, nullptr});
        ds.probe_scales.assign(n_layers, {});
        if (ds.owned_layers.empty()) {
            continue;
        }
        ds.probe_ctx = ggml_init({ggml_tensor_overhead() * (ds.owned_layers.size() * 9 + 8), nullptr, true});
        if (!ds.probe_ctx) {
            throw Error(Failure::allocation, "failed to create HeteroExperts probe ggml_context");
        }
        ds.probe_buf = ggml_backend_buft_alloc_buffer(ds.gpu_buft, 0);
        if (!ds.probe_buf) {
            throw Error(Failure::allocation, "failed to create zero-byte probe buffer on GPU");
        }
        ggml_backend_buffer_set_usage(ds.probe_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (const std::size_t il : ds.owned_layers) {
            const std::size_t n_exp = source_->layer_experts(il);
            for (std::size_t r = 0; r < 3; ++r) {
                if (!source_->has_role(il, roles[r])) {
                    continue;
                }
                const auto blk = source_->block(il, 0, roles[r]);
                ggml_tensor * t = ggml_new_tensor_3d(
                    ds.probe_ctx, blk.type, blk.shape[0], blk.shape[1],
                    static_cast<std::int64_t>(n_exp));
                ggml_format_name(t, "ppr.hetero.probe.l%zu.%s", il, role_name(roles[r]));
                t->buffer = ds.probe_buf;
                ds.probe_tensors[il][r] = t;
                for (std::size_t k = 0; k < 2; ++k) {
                    const auto sinfo = source_->scale_info(il, roles[r], static_cast<ScaleKind>(k));
                    if (!sinfo.present) {
                        continue;
                    }
                    ggml_tensor * st = sinfo.is_scalar()
                        ? ggml_new_tensor_1d(ds.probe_ctx, GGML_TYPE_F32, 1)
                        : (sinfo.rows_per_expert == 1
                            ? ggml_new_tensor_1d(ds.probe_ctx, GGML_TYPE_F32, static_cast<std::int64_t>(n_exp))
                            : ggml_new_tensor_2d(ds.probe_ctx, GGML_TYPE_F32,
                                                 static_cast<std::int64_t>(sinfo.rows_per_expert),
                                                 static_cast<std::int64_t>(n_exp)));
                    ggml_format_name(st, "ppr.hetero.probe.l%zu.%s.%s", il, role_name(roles[r]),
                                     k == 0 ? "scale" : "input_scale");
                    st->buffer = ds.probe_buf;
                    ds.probe_scales[il][r][k] = st;
                }
            }
        }
    }
}

void HeteroExperts::free_probe_tensors() noexcept {
    for (auto & ds : devices_) {
        ds.probe_tensors.clear();
        ds.probe_scales.clear();
        if (ds.probe_buf) {
            ggml_backend_buffer_free(ds.probe_buf);
            ds.probe_buf = nullptr;
        }
        if (ds.probe_ctx) {
            ggml_free(ds.probe_ctx);
            ds.probe_ctx = nullptr;
        }
    }
}

void AdrenoQuantRiskSummary::record_tensor(int ggml_type_id, bool is_expert) noexcept {
    switch (ggml_type_id) {
        case GGML_TYPE_Q4_K:
            if (is_expert) ++q4_k_expert; else ++q4_k_non_expert;
            break;
        case GGML_TYPE_Q6_K:
            if (is_expert) ++q6_k_expert; else ++q6_k_non_expert;
            break;
        case GGML_TYPE_Q8_0:
            if (is_expert) ++q8_0_expert; else ++q8_0_non_expert;
            break;
        case GGML_TYPE_Q2_K:
            if (is_expert) ++q2_k_expert; else ++q2_k_non_expert;
            break;
        case GGML_TYPE_Q3_K:
            if (is_expert) ++q3_k_expert; else ++q3_k_non_expert;
            break;
        case GGML_TYPE_Q5_K:
            if (is_expert) ++q5_k_expert; else ++q5_k_non_expert;
            break;
        case GGML_TYPE_IQ4_XS:
            if (is_expert) ++iq4_xs_expert; else ++iq4_xs_non_expert;
            break;
        case GGML_TYPE_IQ2_XXS:
            if (is_expert) ++iq2_xxs_expert; else ++iq2_xxs_non_expert;
            break;
        case GGML_TYPE_IQ2_XS:
            if (is_expert) ++iq2_xs_expert; else ++iq2_xs_non_expert;
            break;
        case GGML_TYPE_IQ2_S:
            if (is_expert) ++iq2_s_expert; else ++iq2_s_non_expert;
            break;
        case GGML_TYPE_IQ3_XXS:
            if (is_expert) ++iq3_xxs_expert; else ++iq3_xxs_non_expert;
            break;
        case GGML_TYPE_IQ3_S:
            if (is_expert) ++iq3_s_expert; else ++iq3_s_non_expert;
            break;
        case GGML_TYPE_TQ2_0:
            if (is_expert) ++tq2_0_expert; else ++tq2_0_non_expert;
            break;
        case GGML_TYPE_MXFP4:
            if (is_expert) ++mxfp4_expert; else ++mxfp4_non_expert;
            break;
        default:
            break;
    }
}

std::vector<std::string> format_adreno_quant_risk_warnings(const AdrenoQuantRiskSummary & summary,
                                                           bool has_adreno_q4k_ext,
                                                           bool has_full_unpack8_ext) {
    std::vector<std::string> warnings;
    auto append_part = [](std::string & dst, const char * name, std::size_t non_exp, std::size_t exp) {
        const std::size_t tot = non_exp + exp;
        if (tot == 0) {
            return;
        }
        if (!dst.empty()) {
            dst += ", ";
        }
        dst += name;
        dst += "=" + std::to_string(tot);
        if (non_exp > 0 && exp > 0) {
            dst += "(non_expert=" + std::to_string(non_exp) + ",expert=" + std::to_string(exp) + ")";
        } else if (non_exp > 0) {
            dst += "(non_expert)";
        } else {
            dst += "(expert)";
        }
    };

    if (!has_adreno_q4k_ext && summary.total_q4k_q6k() > 0) {
        std::string detail;
        append_part(detail, "Q4_K", summary.q4_k_non_expert, summary.q4_k_expert);
        append_part(detail, "Q6_K", summary.q6_k_non_expert, summary.q6_k_expert);
        warnings.push_back(
            "[ppr-adreno] WARNING: " + std::to_string(summary.total_q4k_q6k()) +
            " tensor(s) placed on Adreno Vulkan use Q4_K/Q6_K [" + detail +
            "] without PPR_GGML_EXT=vulkan:adreno_q4k; Q4_K may fail pipeline creation (ErrorUnknown) and "
            "Q6_K may exhibit silent unpack8 numerical drift. Rebuild with PPR_GGML_EXT=vulkan:adreno_q4k "
            "or run with -ngl 0 (ARM64 CPU).");
    }

    if (!has_full_unpack8_ext && summary.total_unpatched_unpack8() > 0) {
        std::string detail;
        append_part(detail, "Q8_0", summary.q8_0_non_expert, summary.q8_0_expert);
        append_part(detail, "Q2_K", summary.q2_k_non_expert, summary.q2_k_expert);
        append_part(detail, "Q3_K", summary.q3_k_non_expert, summary.q3_k_expert);
        append_part(detail, "Q5_K", summary.q5_k_non_expert, summary.q5_k_expert);
        append_part(detail, "IQ4_XS", summary.iq4_xs_non_expert, summary.iq4_xs_expert);
        append_part(detail, "IQ2_XXS", summary.iq2_xxs_non_expert, summary.iq2_xxs_expert);
        append_part(detail, "IQ2_XS", summary.iq2_xs_non_expert, summary.iq2_xs_expert);
        append_part(detail, "IQ2_S", summary.iq2_s_non_expert, summary.iq2_s_expert);
        append_part(detail, "IQ3_XXS", summary.iq3_xxs_non_expert, summary.iq3_xxs_expert);
        append_part(detail, "IQ3_S", summary.iq3_s_non_expert, summary.iq3_s_expert);
        append_part(detail, "TQ2_0", summary.tq2_0_non_expert, summary.tq2_0_expert);
        append_part(detail, "MXFP4", summary.mxfp4_non_expert, summary.mxfp4_expert);
        warnings.push_back(
            "[ppr-adreno] WARNING: " + std::to_string(summary.total_unpatched_unpack8()) +
            " tensor(s) placed on Adreno Vulkan use unpatched GLSL unpack8 quant types [" + detail +
            "] and exhibit silent numerical corruption on Adreno. Rebuild with PPR_GGML_EXT=vulkan:adreno_q4k "
            "(ABI >= 2) or run with -ngl 0 (ARM64 CPU).");
    }
    return warnings;
}

std::optional<std::string> format_adreno_integer_dot_hint(const AdrenoQuantRiskSummary & summary,
                                                          bool integer_dot_disabled) {
    const std::size_t q4k_total = summary.q4_k_non_expert + summary.q4_k_expert;
    if (integer_dot_disabled || q4k_total == 0) {
        return std::nullopt;
    }
    return "[ppr-adreno] HINT: " + std::to_string(q4k_total) +
           " Q4_K tensor(s) placed on Adreno Vulkan with integer dot product enabled; "
           "if you hit pipeline creation or shader errors on Android 15/16 Adreno drivers, "
           "set GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1.";
}

bool has_vulkan_adreno_q4k_ext() noexcept {
    return ggml_ext::kCaps.vulkan_adreno_q4k;
}

bool has_vulkan_adreno_full_unpack8_ext() noexcept {
    // Compile-time check in ggml_ext_bridge.cpp enforces GGML_PPR_EXT_VULKAN_ADRENO_Q4K_ABI >= 2
    // (unified types.glsl unpack8 workaround covering all quant types and Q8_0 FlashAttention).
    return ggml_ext::kCaps.vulkan_adreno_q4k;
}

void HeteroExperts::collect_adreno_expert_quant_risks(AdrenoQuantRiskSummary & out) const noexcept {
    if (!has_adreno_vulkan_ || !source_) {
        return;
    }
    const std::size_t n_layers = source_->layers();
    const std::array<Role, 3> check_roles = {Role::gate, Role::up, Role::down};
    for (std::size_t il = 0; il < n_layers; ++il) {
        if (!source_->is_moe_layer(il) || il >= layer_owner_.size()) {
            continue;
        }
        const std::size_t dev_idx = layer_owner_[il];
        if (dev_idx >= devices_.size()) {
            continue;
        }
        const auto & di = devices_[dev_idx].device_info;
        if (!ascii_contains_icase(di.backend_name, "vulkan") ||
            !ascii_contains_icase(di.device_name, "adreno")) {
            continue;
        }
        for (const auto r : check_roles) {
            if (!source_->has_role(il, r)) {
                continue;
            }
            out.record_tensor(source_->block(il, 0, r).type, /*is_expert=*/true);
        }
    }
}

void HeteroExperts::finalize_allocation(const std::vector<HeteroDeviceLedgerInput> & ledger_inputs) {
    if (finalized_) {
        return;
    }
    try {
        free_probe_tensors();
        const std::size_t n_devices = devices_.size();
        const std::size_t n_layers = source_->layers();
        const std::size_t n_virt_layers = virtual_to_phys_.size();
        const auto & guard = resolved_guard_;
        const auto & probe = resolved_probe_;

        std::vector<std::size_t> virt_ref_count(n_layers, 0);
        for (const std::size_t phys : virtual_to_phys_) {
            if (phys < n_layers) {
                ++virt_ref_count[phys];
            }
        }

        auto resolve_driver_reserve = [&](const DeviceState & ds, std::uint64_t ledger_override) -> std::uint64_t {
            if (ledger_override > 0) {
                return ledger_override;
            }
            if (config_.driver_misc_reserve_bytes > 0) {
                return config_.driver_misc_reserve_bytes;
            }
            if (ds.device_info.total_vram_bytes == 0) {
                return 0;
            }
            if (ds.device_info.topology == DeviceTopologyClass::strong_uma_gpu) {
                return 64ULL << 20;
            }
            const std::string & be = ds.device_info.backend_name;
            if (be.rfind("Vulkan", 0) == 0 || be.rfind("vulkan", 0) == 0) {
                return 192ULL << 20;
            }
            return 256ULL << 20;
        };

        std::vector<unsigned char> zero_guard(max_role_bytes_in(*source_), 0);
        std::vector<LiveVramReading> init_vrams(n_devices);
        std::uint64_t agg_vram_budget = 0;
        std::uint64_t agg_vram_alloc = 0;
        std::uint64_t agg_resident_vram = 0;
        std::uint64_t agg_paged_vram = 0;
        std::size_t agg_resident_layers = 0;
        std::size_t agg_paged_layers = 0;
        std::size_t agg_vram_chunks = 0;
        std::size_t agg_vram_slots = 0;
        std::size_t agg_paged_vram_slots = 0;
        std::size_t computed_safe_ubatch = kMissing;

        const auto t_res_load_start = Clock::now();
        std::vector<unsigned char> res_load_buf;
        bool verified_res_load = false;

        // P2-3 + P2-09: Account for shared Host HS RAM across ALL non-Adreno discrete GPUs once so
        // multi-GPU setups never double-count Host RAM or let an Adreno device suppress other GPUs.
        std::uint64_t total_discrete_owned_bytes = 0;
        for (std::size_t i = 0; i < n_devices; ++i) {
            if (devices_[i].device_info.topology == DeviceTopologyClass::discrete_gpu &&
                !devices_[i].is_adreno_vulkan) {
                total_discrete_owned_bytes = capacity_add(total_discrete_owned_bytes, devices_[i].owned_expert_bytes);
            }
        }
        std::uint64_t total_host_usable_for_hs = 0;
        if (total_discrete_owned_bytes > 0) {
            if (config_.host_hs_budget_explicit) {
                total_host_usable_for_hs = config_.host_hs_budget_bytes;
            } else if (config_.host_hs_budget_bytes > 0) {
                total_host_usable_for_hs = config_.host_hs_budget_bytes;
            } else {
                const auto ma_opt = query_host_mem_available_opt();
                if (ma_opt.has_value() && *ma_opt > 0ULL) {
                    total_host_usable_for_hs = compute_auto_host_hs_budget_bytes(
                        *ma_opt, total_discrete_owned_bytes, 128ULL << 20, guard.guard_active);
                }
            }
        }
        std::uint64_t cumulative_paged_expert_bytes = 0;
        std::uint64_t remaining_discrete_owned_bytes = total_discrete_owned_bytes;
        std::map<std::uint32_t, std::uint64_t> shared_pool_rem_by_id;
        std::map<std::uint32_t, bool> shared_pool_seeded;

        for (std::size_t d = 0; d < n_devices; ++d) {
            auto & ds = devices_[d];
            ggml_backend_dev_t dev = ggml_backend_get_device(ds.gpu_backend);
            const std::uint64_t effective_max_chunk = effective_max_chunks_[d];
            const LiveVramReading live_now = query_effective_live_vram(
                dev, /*allow_approx_sysfs_fallback=*/(d == 0 && n_devices == 1));
            init_vrams[d] = live_now;
            ds.device_info.free_vram_bytes = live_now.effective_free_bytes;

            const HeteroDeviceLedgerInput lin = d < ledger_inputs.size()
                ? ledger_inputs[d]
                : HeteroDeviceLedgerInput{source_->resident_tensor_bytes(), 0, config_.compute_workspace_reserve_bytes, 0};
            const std::uint64_t compute_res = lin.compute_workspace_bytes > 0
                ? lin.compute_workspace_bytes
                : config_.compute_workspace_reserve_bytes;
            const std::uint64_t cfg_extra_res =
                (config_.extra_vram_reserve_device >= 0 &&
                 static_cast<std::size_t>(config_.extra_vram_reserve_device) == d)
                    ? config_.extra_vram_reserve_bytes
                    : 0ULL;
            const std::uint64_t extra_res = capacity_add(cfg_extra_res, lin.extra_vram_reserve_bytes);
            const std::uint64_t pure_driver_res = resolve_driver_reserve(ds, lin.driver_misc_reserve_bytes);
            const std::uint64_t driver_res = capacity_add(pure_driver_res, extra_res);

            ds.vram_budget.total_vram_bytes = ds.device_info.total_vram_bytes;
            ds.vram_budget.observed_free_vram_bytes = live_now.effective_free_bytes;
            ds.vram_budget.resident_non_expert_bytes = lin.model_resident_non_expert_bytes;
            ds.vram_budget.kv_and_ssm_bytes = lin.kv_and_ssm_bytes;
            ds.vram_budget.compute_workspace_bytes = compute_res;
            // Per-device 3-state display guard resolution (policy-authorized when planner ran;
            // eliminates device_index == 0 assumption and honors dual-permission locks & unified pool balance).
            std::optional<std::uint64_t> dev_uma_reserved_floor;
            AuthorizedDeviceBudgetSnapshot dev_budget_snap{};
            const ResolvedDesktopVramGuard dev_guard = desktop_policy_rt_.has_authorized_desktop_policy
                ? resolve_authorized_device_desktop_guard(
                      desktop_policy_rt_, ds.device_info, ds.display_probe,
                      ds.device_index, config_.safety_headroom_bytes,
                      nullptr, &dev_uma_reserved_floor, &dev_budget_snap)
                : resolve_device_desktop_vram_guard(
                      config_.desktop_guard, ds.display_probe, config_.safety_headroom_bytes);
            ds.resolved_device_guard = dev_guard;
            ds.authorized_budget = dev_budget_snap;
            if (dev_budget_snap.matched) {
                ds.mem_pool_id = dev_budget_snap.mem_pool_id;
            }
            const double dev_eff_max_pct = dev_budget_snap.explicit_max_pct.has_value()
                ? *dev_budget_snap.explicit_max_pct
                : desktop_vram_max_pct_;
            std::uint64_t eff_headroom = dev_guard.guard_active
                ? compute_effective_desktop_headroom(dev_guard, ds.device_info.total_vram_bytes, dev_eff_max_pct)
                : dev_guard.safety_headroom_bytes;
            if (!dev_guard.guard_active &&
                dev_budget_snap.explicit_max_pct.has_value() &&
                *dev_budget_snap.explicit_max_pct >= 50.0 &&
                *dev_budget_snap.explicit_max_pct <= 99.5 &&
                ds.device_info.total_vram_bytes > 0ULL) {
                const double reserve_frac = (100.0 - *dev_budget_snap.explicit_max_pct) / 100.0;
                const auto pct_headroom = static_cast<std::uint64_t>(
                    static_cast<double>(ds.device_info.total_vram_bytes) * reserve_frac);
                if (pct_headroom > eff_headroom) {
                    eff_headroom = pct_headroom;
                }
            }
            const std::uint64_t dev_min_free_guard = dev_guard.min_free_vram_guard_bytes;
            const bool is_uma_dev =
                !ds.device_info.discrete_gpu ||
                ds.device_info.topology == DeviceTopologyClass::strong_uma_gpu ||
                ds.device_info.topology == DeviceTopologyClass::weak_igpu;
            std::uint64_t uma_staging_reserve = 0ULL;
            if (is_uma_dev && d == 0 && source_ && source_->layers() > 0) {
                const std::size_t st_page = static_cast<std::size_t>(source_->page_size());
                const std::size_t st_stride = align_up_sz(max_expert_stride_in(*source_), st_page);
                if (st_stride > 0) {
                    const std::size_t st_slots = (config_.staging_slots > 0)
                        ? config_.staging_slots
                        : ((ds.is_metal_uma && metal_direct_shared_enabled_)
                               ? std::size_t(1)
                               : std::min<std::size_t>(
                                     std::max<std::size_t>(1, (256ULL * 1024 * 1024) / st_stride),
                                     std::max<std::size_t>(source_->top_k() * 4, 64)));
                    uma_staging_reserve = capacity_mul(st_slots, st_stride);
                }
            }
            // Reserve pure driver/allocator metadata overhead plus UMA staging (which lives in
            // the same physical pool on UMA) and a modest backend chunk-allocator cushion so
            // multi-chunk GPU allocations, worker I/O bounces, and UMA staging never push
            // pre-commit watermarks below D.
            const std::uint64_t alloc_overhead_cushion =
                dev_budget_snap.has_authorized_pool_cap_d ? (256ULL << 20) : 0ULL;
            const std::uint64_t dev_pool_overhead = capacity_add(
                capacity_add(pure_driver_res, uma_staging_reserve), alloc_overhead_cushion);
            // When the authorized baseline snapshot was sampled after llama_model_load (Direct C API),
            // non-expert model weights are already deducted from pool_remaining_bytes & device cap D.
            const std::uint64_t non_exp_deduct =
                (dev_budget_snap.matched && dev_budget_snap.model_weights_already_in_baseline)
                    ? 0ULL
                    : lin.model_resident_non_expert_bytes;
            const std::uint64_t dev_non_expert_committed = capacity_add(
                capacity_add(non_exp_deduct, lin.kv_and_ssm_bytes),
                capacity_add(capacity_add(compute_res, extra_res), dev_pool_overhead));
            std::uint64_t pool_rem_after_non_expert = 0ULL;
            if (dev_budget_snap.matched && dev_budget_snap.has_authorized_pool_cap_d) {
                const std::uint32_t pid = dev_budget_snap.mem_pool_id;
                if (!shared_pool_seeded[pid]) {
                    shared_pool_rem_by_id[pid] = dev_budget_snap.pool_remaining_bytes;
                    shared_pool_seeded[pid] = true;
                }
                auto & rem_ref = shared_pool_rem_by_id[pid];
                rem_ref = (rem_ref > dev_non_expert_committed) ? (rem_ref - dev_non_expert_committed) : 0ULL;
                pool_rem_after_non_expert = rem_ref;
            }
            ds.vram_budget.safety_headroom_bytes = eff_headroom;
            ds.vram_budget.max_chunk_bytes = effective_max_chunk;
            ds.vram_budget.desktop_guard = dev_guard;
            ds.vram_budget.desktop_guard.safety_headroom_bytes = eff_headroom;

            ds.dev_stats.model_non_expert_bytes = lin.model_resident_non_expert_bytes;
            ds.dev_stats.kv_and_ssm_bytes = lin.kv_and_ssm_bytes;
            ds.dev_stats.compute_workspace_bytes = compute_res;
            ds.dev_stats.driver_misc_reserve_bytes = pure_driver_res;
            ds.dev_stats.extra_vram_reserve_bytes = extra_res;

            std::uint64_t dev_cap_budget = 0;
            if (config_.vram_cs_budget_bytes > 0) {
                if (n_devices == 1) {
                    dev_cap_budget = config_.vram_cs_budget_bytes;
                } else if (total_owned_expert_bytes_ > 0) {
                    const double share = static_cast<double>(ds.owned_expert_bytes) /
                                         static_cast<double>(total_owned_expert_bytes_);
                    dev_cap_budget = static_cast<std::uint64_t>(
                        static_cast<double>(config_.vram_cs_budget_bytes) * share);
                }
            }

            ds.resident_layers.clear();
            ds.paged_layers.clear();
            ds.resident_storage.assign(n_layers, ResidentLayerStorage{});

            if (ds.owned_layers.empty()) {
                ds.vram_budget.available_for_cs_bytes = 0;
                ds.vram_budget.fits = true;
                ds.pool_plan.max_chunk_bytes = effective_max_chunk;
                ds.pool_plan.layers.assign(n_layers, DeviceSlotLayerPlan{0, SIZE_MAX, 0, 0, {0, 0, 0}});
                for (std::size_t l = 0; l < n_layers; ++l) {
                    ds.pool_plan.layers[l].layer = l;
                }
                ds.vram_residency_ratio = 1.0;
                ds.effective_vram_residency_ratio = 1.0;
                ds.base_vram_slots = 0;
                ds.owned_expert_count = 0;
                ds.cold_cpu_capable = false;
                ds.effective_vram_policy = HeteroVramPolicy::lru;
                ds.effective_prefill_protect_decode_hot =
                    prefill_protect_decode_hot_explicit_ ? config_.prefill_protect_decode_hot : false;
                ds.dev_stats.resident_layers = 0;
                ds.dev_stats.paged_layers = 0;
                ds.dev_stats.owned_experts = 0;
                ds.dev_stats.resident_slots = 0;
                ds.dev_stats.paged_slots = 0;
                ds.dev_stats.resident_layer_ids.clear();
                ds.dev_stats.paged_layer_ids.clear();
                ds.dev_stats.vram_budget_bytes = 0;
                ds.dev_stats.vram_allocated_bytes = 0;
                ds.dev_stats.resident_vram_bytes = 0;
                ds.dev_stats.paged_vram_bytes = 0;
                ds.dev_stats.vram_chunks = 0;
                ds.dev_stats.vram_slots = 0;
                ds.dev_stats.vram_residency_ratio = 1.0;
                ds.dev_stats.effective_vram_residency_ratio = 1.0;
                ds.dev_stats.vram_policy = ds.effective_vram_policy;
                continue;
            }

            std::uint64_t avail_cs = 0;
            if (ds.device_info.total_vram_bytes == 0 && config_.allow_integrated_gpu && dev_cap_budget > 0) {
                avail_cs = dev_cap_budget;
            } else {
                VramDeviceSamplePoint2 sp2;
                sp2.device_index = ds.device_index;
                sp2.live_free_post_kv_bytes = live_now.effective_free_bytes;
                sp2.model_non_expert_bytes = lin.model_resident_non_expert_bytes;
                sp2.actual_kv_and_ssm_bytes = lin.kv_and_ssm_bytes;
                sp2.measured_compute_workspace_bytes = compute_res;
                sp2.driver_misc_reserve_bytes = driver_res;
                sp2.safety_headroom_bytes = eff_headroom;
                sp2.kv_already_allocated_in_live_free = true;
                sp2.model_already_allocated_in_live_free = true;
                const VramSettledBudget settled = VramPlacementPlanner::settle_post_kv(sp2);
                if (settled.net_expert_vram_bytes == 0) {
                    ds.vram_budget.fits = false;
                    ds.vram_budget.error =
                        "GPU " + std::to_string(ds.device_index) +
                        " insufficient free VRAM after ledger reserves (free_after_kv=" +
                        std::to_string(live_now.effective_free_bytes) +
                        " B <= compute=" + std::to_string(compute_res) +
                        " + driver_misc=" + std::to_string(driver_res) +
                        " + safety_headroom=" + std::to_string(eff_headroom) +
                        " B; model_non_expert=" + std::to_string(lin.model_resident_non_expert_bytes) +
                        " B, kv_ssm=" + std::to_string(lin.kv_and_ssm_bytes) + " B)";
                    throw Error(Failure::insufficient_budget, ds.vram_budget.error);
                }
                avail_cs = settled.net_expert_vram_bytes;
                if (dev_budget_snap.matched && dev_budget_snap.has_authorized_pool_cap_d) {
                    std::uint64_t auth_rem = pool_rem_after_non_expert;
                    const std::uint64_t dev_cap_rem =
                        (dev_budget_snap.authorized_device_cap_d_bytes > dev_non_expert_committed)
                            ? (dev_budget_snap.authorized_device_cap_d_bytes - dev_non_expert_committed)
                            : 0ULL;
                    auth_rem = std::min(auth_rem, dev_cap_rem);
                    if (is_uma_dev && dev_uma_reserved_floor.has_value()) {
                        const HostMemory live_host = inspect_host_memory();
                        const std::uint64_t live_rem_after_floor = compute_uma_post_model_remaining_bytes(
                            live_now.effective_free_bytes,
                            live_host.available,
                            live_host.cgroup_available,
                            dev_budget_snap.uma_reserved_floor_bytes,
                            dev_budget_snap.cgroup_reserved_floor_bytes);
                        const std::uint64_t uma_live_deduct =
                            capacity_add(capacity_add(compute_res, extra_res), dev_pool_overhead);
                        const std::uint64_t live_rem_net =
                            (live_rem_after_floor > uma_live_deduct)
                                ? (live_rem_after_floor - uma_live_deduct)
                                : 0ULL;
                        auth_rem = std::min(auth_rem, live_rem_net);
                    }
                    avail_cs = std::min(avail_cs, auth_rem);
                    if (avail_cs == 0) {
                        ds.vram_budget.fits = false;
                        ds.vram_budget.error =
                            "GPU " + std::to_string(ds.device_index) +
                            " insufficient budget within authorized pool=" +
                            std::to_string(dev_budget_snap.mem_pool_id) +
                            " cap D=" + std::to_string(dev_budget_snap.authorized_pool_cap_d_bytes) +
                            " B (device_cap=" + std::to_string(dev_budget_snap.authorized_device_cap_d_bytes) +
                            " B, non_expert_committed=" + std::to_string(dev_non_expert_committed) + " B)";
                        throw Error(Failure::insufficient_budget, ds.vram_budget.error);
                    }
                }
                if (dev_cap_budget > 0) {
                    avail_cs = std::min(avail_cs, dev_cap_budget);
                }
            }

            const std::size_t buft_align = std::max<std::size_t>(
                allocation_alignment, ggml_backend_buft_get_alignment(ds.gpu_buft));

            // Pre-measure exact backend-padded GPU allocation size for each owned layer if resident.
            std::vector<std::array<std::size_t, 3>> res_role_bytes(n_layers, {0, 0, 0});
            std::vector<std::array<std::array<std::size_t, 2>, 3>> res_scale_bytes(n_layers);
            std::vector<std::uint64_t> res_layer_bytes(n_layers, 0);
            std::vector<bool> layer_can_be_resident(n_layers, false);
            std::uint64_t all_owned_res_bytes = 0;
            bool all_can_be_resident = true;
            {
                ggml_context * meas_ctx = ggml_init({ggml_tensor_overhead() * (ds.owned_layers.size() * 9 + 8), nullptr, true});
                if (!meas_ctx) {
                    throw Error(Failure::allocation, "failed to create resident measurement ggml_context");
                }
                for (const std::size_t il : ds.owned_layers) {
                    const std::size_t n_exp = source_->layer_experts(il);
                    bool ok = true;
                    std::uint64_t lbytes = 0;
                    for (std::size_t r = 0; r < 3; ++r) {
                        if (!source_->has_role(il, roles[r])) {
                            continue;
                        }
                        const auto blk = source_->block(il, 0, roles[r]);
                        ggml_tensor * t = ggml_new_tensor_3d(
                            meas_ctx, blk.type, blk.shape[0], blk.shape[1],
                            static_cast<std::int64_t>(n_exp));
                        const std::size_t raw = ggml_backend_buft_get_alloc_size(ds.gpu_buft, t);
                        const std::size_t buf_b = align_up_sz(
                            std::max<std::size_t>(raw, ggml_nbytes(t)), buft_align);
                        res_role_bytes[il][r] = buf_b;
                        if (buf_b > effective_max_chunk) {
                            ok = false;
                        }
                        lbytes = capacity_add(lbytes, buf_b);
                        for (std::size_t k = 0; k < 2; ++k) {
                            const auto sinfo = source_->scale_info(il, roles[r], static_cast<ScaleKind>(k));
                            if (!sinfo.present) {
                                continue;
                            }
                            ggml_tensor * st = sinfo.is_scalar()
                                ? ggml_new_tensor_1d(meas_ctx, GGML_TYPE_F32, 1)
                                : (sinfo.rows_per_expert == 1
                                    ? ggml_new_tensor_1d(meas_ctx, GGML_TYPE_F32, static_cast<std::int64_t>(n_exp))
                                    : ggml_new_tensor_2d(meas_ctx, GGML_TYPE_F32,
                                                         static_cast<std::int64_t>(sinfo.rows_per_expert),
                                                         static_cast<std::int64_t>(n_exp)));
                            const std::size_t sraw = ggml_backend_buft_get_alloc_size(ds.gpu_buft, st);
                            const std::size_t sbuf_b = align_up_sz(
                                std::max<std::size_t>(sraw, ggml_nbytes(st)), buft_align);
                            res_scale_bytes[il][r][k] = sbuf_b;
                            lbytes = capacity_add(lbytes, sbuf_b);
                        }
                    }
                    res_layer_bytes[il] = lbytes;
                    layer_can_be_resident[il] = ok;
                    if (!ok) {
                        all_can_be_resident = false;
                    }
                    all_owned_res_bytes = capacity_add(all_owned_res_bytes, lbytes);
                }
                ggml_free(meas_ctx);
            }

            const std::uint64_t guard_slack = capacity_add(
                capacity_mul(ds.owned_layers.size(), max_expert_stride_in(*source_)),
                ds.owned_layers.size() * 3ULL * buft_align);
            const std::uint64_t max_useful_for_dev = std::max<std::uint64_t>(
                all_owned_res_bytes, capacity_add(ds.owned_expert_bytes, guard_slack));
            const std::uint64_t dev_hard_budget = std::min(avail_cs, max_useful_for_dev);
            ds.vram_budget.available_for_cs_bytes = dev_hard_budget;
            ds.vram_budget.fits = dev_hard_budget > 0;

            // Partition owned_layers into R_d (native direct resident) and P_d (paged).
            std::size_t dev_max_experts = 0;
            std::size_t dev_max_top_k = 0;
            for (const std::size_t il : ds.owned_layers) {
                dev_max_experts = std::max(dev_max_experts, source_->layer_experts(il));
                dev_max_top_k = std::max(dev_max_top_k, source_->layer_top_k(il));
            }
            const std::uint32_t dev_eff_ubatch =
                (ds.is_adreno_vulkan && adreno_max_ubatch_limit_ > 0U)
                    ? std::min<std::uint32_t>(
                          config_.effective_ubatch > 0u ? config_.effective_ubatch : 512u,
                          static_cast<std::uint32_t>(adreno_max_ubatch_limit_))
                    : (config_.effective_ubatch > 0u
                           ? config_.effective_ubatch
                           : (ds.is_adreno_vulkan ? 8u : 512u));

            // Estimate per-device share of remaining shared Host HS RAM for non-Adreno discrete GPUs.
            std::uint64_t host_usable_for_hs = 0;
            const bool is_discrete_d = (ds.device_info.topology == DeviceTopologyClass::discrete_gpu);
            if (is_discrete_d && !ds.is_adreno_vulkan &&
                total_host_usable_for_hs > cumulative_paged_expert_bytes) {
                const std::uint64_t rem_host_hs =
                    total_host_usable_for_hs - cumulative_paged_expert_bytes;
                if (remaining_discrete_owned_bytes > ds.owned_expert_bytes && ds.owned_expert_bytes > 0) {
                    host_usable_for_hs = static_cast<std::uint64_t>(
                        (static_cast<long double>(rem_host_hs) *
                         static_cast<long double>(ds.owned_expert_bytes)) /
                        static_cast<long double>(remaining_discrete_owned_bytes));
                } else {
                    host_usable_for_hs = rem_host_hs;
                }
            }

            std::vector<bool> chosen_res(n_layers, false);
            if (config_.enable_resident_layers) {
                if (all_can_be_resident && all_owned_res_bytes <= dev_hard_budget) {
                    for (const std::size_t il : ds.owned_layers) {
                        chosen_res[il] = true;
                        ds.resident_layers.push_back(il);
                    }
                    ds.dev_stats.memory_regime = MemoryRegime::Q1FullRes;
                    ds.dev_stats.effective_paged_floor_pct = 0u;
                    ds.dev_stats.paged_residency_ratio = 1.0;
                } else {
                    const std::uint64_t max_stride = max_expert_stride_in(*source_);
                    const std::uint64_t min_paged_floor = capacity_mul(
                        std::max<std::size_t>(source_->top_k() * 2 + 1, 17), max_stride);

                    // Group owned layers by full BankClassKey (matching DeviceSlotPool)
                    // and compute each layer's splittable max paged allocation capacity under
                    // effective_max_chunk (+1 guard slot, backend alignment, scales, and Metal 1023).
                    const bool is_metal_dev =
                        ds.is_metal_uma ||
                        ascii_contains_icase(ds.device_info.backend_name, "mtl") ||
                        ascii_contains_icase(ds.device_info.backend_name, "metal");
                    const std::size_t metal_bank_cap =
                        (is_metal_dev && dev_max_top_k <= 1023)
                        ? static_cast<std::size_t>(1023)
                        : static_cast<std::size_t>(0);

                    struct ResClassCap {
                        BankClassKey key;
                        std::size_t max_slots_per_bank = 0;
                    };
                    std::vector<ResClassCap> rclasses;
                    HeteroResidentPlanInput rpin{};
                    rpin.layers.reserve(ds.owned_layers.size());
                    for (const std::size_t il : ds.owned_layers) {
                        BankClassKey key;
                        key.layout = source_->layer_layout(il);
                        std::uint64_t scale_bytes = 0;
                        for (std::size_t r = 0; r < 3; ++r) {
                            if (!source_->has_role(il, roles[r])) {
                                key.role_types[r] = GGML_TYPE_COUNT;
                                key.role_bytes[r] = 0;
                                key.role_shapes[r] = {0, 0};
                                continue;
                            }
                            const auto blk = source_->block(il, 0, roles[r]);
                            key.role_types[r] = blk.type;
                            key.role_bytes[r] = blk.bytes;
                            key.role_shapes[r] = blk.shape;
                            key.weight_scale_rows[r] = source_->scale_info(il, roles[r], ScaleKind::weight).rows_per_expert;
                            key.input_scale_rows[r] = source_->scale_info(il, roles[r], ScaleKind::input).rows_per_expert;
                            scale_bytes = capacity_add(scale_bytes, res_scale_bytes[il][r][0]);
                            scale_bytes = capacity_add(scale_bytes, res_scale_bytes[il][r][1]);
                        }
                        std::size_t cid = kMissing;
                        for (std::size_t c = 0; c < rclasses.size(); ++c) {
                            if (rclasses[c].key == key) {
                                cid = c;
                                break;
                            }
                        }
                        if (cid == kMissing) {
                            cid = rclasses.size();
                            ResClassCap rc{};
                            rc.key = key;
                            std::size_t max_role = 0;
                            for (std::size_t r = 0; r < 3; ++r) {
                                max_role = std::max(max_role, key.role_bytes[r]);
                            }
                            if (max_role > 0 && effective_max_chunk >= max_role) {
                                std::size_t total = static_cast<std::size_t>(std::min<std::uint64_t>(
                                    effective_max_chunk / max_role, static_cast<std::uint64_t>(SIZE_MAX / 2)));
                                while (total > 0 &&
                                       aligned_allocation_size(capacity_mul(total, max_role)) > effective_max_chunk) {
                                    --total;
                                }
                                std::size_t usable = total > 1 ? (total - 1) : 0; // +1 guard slot
                                if (metal_bank_cap > 0) {
                                    usable = std::min(usable, metal_bank_cap);
                                }
                                rc.max_slots_per_bank = usable;
                            }
                            rclasses.push_back(rc);
                        }
                        const std::size_t n_exp = source_->layer_experts(il);
                        const std::size_t cap_slots = std::min(n_exp, rclasses[cid].max_slots_per_bank);
                        std::uint64_t layer_max_alloc = res_layer_bytes[il];
                        if (cap_slots < n_exp) {
                            std::uint64_t bank_b = 0;
                            for (std::size_t r = 0; r < 3; ++r) {
                                if (key.role_bytes[r] > 0) {
                                    bank_b = capacity_add(
                                        bank_b,
                                        align_up_sz(capacity_mul(cap_slots + 1, key.role_bytes[r]), buft_align));
                                }
                            }
                            const std::uint64_t scaled_scales = (n_exp > 0)
                                ? static_cast<std::uint64_t>(
                                      (static_cast<long double>(scale_bytes) * static_cast<long double>(cap_slots)) /
                                      static_cast<long double>(n_exp))
                                : 0ULL;
                            layer_max_alloc = std::min<std::uint64_t>(res_layer_bytes[il], capacity_add(bank_b, scaled_scales));
                        }
                        rpin.layers.push_back(HeteroResidentLayerInput{
                            il, cid, res_layer_bytes[il], layer_max_alloc,
                            virt_ref_count[il], layer_can_be_resident[il]
                        });
                    }

                    rpin.num_classes = rclasses.size();
                    rpin.dev_hard_budget = dev_hard_budget;
                    rpin.min_paged_floor = min_paged_floor;
                    rpin.topology = ds.device_info.topology;
                    rpin.is_adreno_vulkan = ds.is_adreno_vulkan;
                    rpin.host_usable_for_hs = host_usable_for_hs;
                    rpin.experts_per_layer = dev_max_experts;
                    rpin.top_k = dev_max_top_k;
                    rpin.effective_ubatch = dev_eff_ubatch;
                    rpin.explicit_paged_floor_pct = config_.explicit_paged_floor_pct;

                    const HeteroResidentPlanResult rpres = select_hetero_resident_layers(rpin);
                    ds.resident_layers = rpres.resident_layers;
                    ds.dev_stats.memory_regime = rpres.memory_regime;
                    ds.dev_stats.effective_paged_floor_pct = rpres.effective_paged_floor_pct;
                    ds.dev_stats.paged_residency_ratio = rpres.paged_residency_ratio;
                    for (const std::size_t il : ds.resident_layers) {
                        chosen_res[il] = true;
                    }
                }
            } else {
                PagedFloorInput pfin{};
                pfin.topology = ds.device_info.topology;
                pfin.is_adreno_vulkan = ds.is_adreno_vulkan;
                pfin.is_upload_bound_typec =
                    is_discrete_d &&
                    host_usable_for_hs > 0ULL &&
                    all_owned_res_bytes <= host_usable_for_hs;
                pfin.gross_residency_ratio = (all_owned_res_bytes > 0ULL)
                    ? (static_cast<double>(dev_hard_budget) / static_cast<double>(all_owned_res_bytes))
                    : 1.0;
                pfin.fits_all_resident = false;
                pfin.experts_per_layer = dev_max_experts;
                pfin.top_k = dev_max_top_k;
                pfin.effective_ubatch = dev_eff_ubatch;
                pfin.explicit_paged_floor_pct = config_.explicit_paged_floor_pct;
                const PagedFloorDecision pfdec = compute_effective_paged_floor_bps(pfin);
                ds.dev_stats.memory_regime = pfdec.regime;
                ds.dev_stats.effective_paged_floor_pct = pfdec.floor_pct;
                ds.dev_stats.paged_residency_ratio = std::clamp(pfin.gross_residency_ratio, 0.0, 1.0);
            }
            std::uint64_t dev_paged_expert_bytes = 0;
            for (const std::size_t il : ds.owned_layers) {
                if (chosen_res[il]) {
                    phys_is_resident_[il] = true;
                } else {
                    ds.paged_layers.push_back(il);
                    dev_paged_expert_bytes = capacity_add(dev_paged_expert_bytes, res_layer_bytes[il]);
                }
            }
            if (ds.device_info.topology == DeviceTopologyClass::discrete_gpu && !ds.is_adreno_vulkan) {
                cumulative_paged_expert_bytes = capacity_add(cumulative_paged_expert_bytes, dev_paged_expert_bytes);
                remaining_discrete_owned_bytes = remaining_discrete_owned_bytes > ds.owned_expert_bytes
                    ? (remaining_discrete_owned_bytes - ds.owned_expert_bytes)
                    : 0ULL;
            }

            std::uint64_t dev_resident_alloc = 0;
            std::uint64_t dev_paged_alloc = 0;
            std::size_t dev_chunks = 0;
            std::size_t dev_resident_slots = 0;
            std::size_t dev_paged_slots = 0;

            if (!ds.resident_layers.empty()) {
                if (!verified_res_load) {
                    source_->verify_identity();
                    verified_res_load = true;
                }
                ds.resident_ctx = ggml_init({ggml_tensor_overhead() * (ds.resident_layers.size() * 9 + 8), nullptr, true});
                if (!ds.resident_ctx) {
                    throw Error(Failure::allocation, "failed to create HeteroExperts resident ggml_context");
                }
                for (const std::size_t il : ds.resident_layers) {
                    const std::size_t n_exp = source_->layer_experts(il);
                    auto & rs = ds.resident_storage[il];
                    for (std::size_t r = 0; r < 3; ++r) {
                        if (!source_->has_role(il, roles[r])) {
                            continue;
                        }
                        const auto blk = source_->block(il, 0, roles[r]);
                        ggml_tensor * t = ggml_new_tensor_3d(
                            ds.resident_ctx, blk.type, blk.shape[0], blk.shape[1],
                            static_cast<std::int64_t>(n_exp));
                        ggml_format_name(t, "ppr.hetero.res.d%zu.l%zu.%s", d, il, role_name(roles[r]));

                        // Match upstream llama.cpp weight placement: if the GPU backend does not
                        // natively support MUL_MAT_ID for this resident weight/scale type (e.g.
                        // F8_E4M3 or scaled MUL_MAT_ID on Vulkan), place the resident tensor and
                        // its scales on CPU buffer rather than GPU VRAM so scheduler splits and
                        // elementwise placement match native execution bit-for-bit.
                        const bool gpu_native_res = gpu_supports_mmid_role(
                            dev, ds.gpu_buft, *source_, il, roles[r],
                            static_cast<std::int64_t>(n_exp), /*n_tokens=*/1);
                        ggml_backend_buffer_type_t res_buft = gpu_native_res
                            ? ds.gpu_buft
                            : ggml_backend_cpu_buffer_type();
                        const std::size_t res_align = std::max<std::size_t>(
                            64, ggml_backend_buft_get_alignment(res_buft));
                        const std::size_t buf_b = gpu_native_res
                            ? res_role_bytes[il][r]
                            : align_up_sz(
                                  std::max<std::size_t>(
                                      ggml_backend_buft_get_alloc_size(res_buft, t),
                                      ggml_nbytes(t)),
                                  res_align);

                        if (gpu_native_res) {
                            const LiveVramReading live = query_effective_live_vram(
                                dev, /*allow_approx_sysfs_fallback=*/(d == 0 && n_devices == 1));
                            if (live.total_bytes > 0 &&
                                (buf_b > live.effective_free_bytes ||
                                 live.effective_free_bytes - buf_b < dev_min_free_guard)) {
                                throw Error(Failure::insufficient_budget,
                                            "refusing GPU " + std::to_string(ds.device_index) +
                                            " resident layer " + std::to_string(il) +
                                            " buffer (" + std::to_string(buf_b) +
                                            " B) to protect free VRAM guard (free=" +
                                            std::to_string(live.effective_free_bytes) + " B)");
                            }
                        }
                        ggml_backend_buffer_t raw_buf = ggml_backend_buft_alloc_buffer(res_buft, buf_b);
                        if (!raw_buf) {
                            throw Error(Failure::allocation,
                                        "failed to allocate GPU " + std::to_string(ds.device_index) +
                                        " resident buffer for layer " + std::to_string(il) +
                                        " role " + role_name(roles[r]));
                        }
                        // RAII guard ensures zero leaked VRAM if res_load_buf.resize(), read_contiguous(),
                        // or ggml_backend_tensor_set() throws before ownership transfers to rs.buffers[r].
                        struct BackendBufferGuard {
                            ggml_backend_buffer_t buf = nullptr;
                            ~BackendBufferGuard() {
                                if (buf) {
                                    ggml_backend_buffer_free(buf);
                                }
                            }
                            ggml_backend_buffer_t release() noexcept {
                                ggml_backend_buffer_t out = buf;
                                buf = nullptr;
                                return out;
                            }
                        } buf_guard{raw_buf};

                        ggml_backend_buffer_set_usage(buf_guard.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                        ggml_backend_tensor_alloc(buf_guard.buf, t, ggml_backend_buffer_get_base(buf_guard.buf));

                        const std::size_t exp_bytes = blk.bytes;
                        const std::size_t chunk_exps = std::max<std::size_t>(
                            1, (32ULL << 20) / std::max<std::size_t>(1, exp_bytes));
                        const std::size_t need_buf = std::min(n_exp, chunk_exps) * exp_bytes;
                        if (res_load_buf.size() < need_buf) {
                            res_load_buf.resize(need_buf);
                        }
                        for (std::size_t e0 = 0; e0 < n_exp; e0 += chunk_exps) {
                            const std::size_t cnt = std::min(chunk_exps, n_exp - e0);
                            const std::size_t bytes = cnt * exp_bytes;
                            const std::size_t got = source_->read_contiguous(
                                il, e0, cnt, roles[r], res_load_buf.data(), bytes,
                                /*verify_block_identity=*/false, /*use_direct=*/false);
                            if (got != bytes) {
                                throw Error(Failure::short_read,
                                            "short read while loading resident layer " + std::to_string(il));
                            }
                            ggml_backend_tensor_set(t, res_load_buf.data(), e0 * exp_bytes, bytes);
                        }

                        rs.buffers[r] = buf_guard.release();
                        rs.tensors[r] = t;
                        rs.total_bytes = capacity_add(rs.total_bytes, buf_b);
                        if (gpu_native_res) {
                            dev_resident_alloc = capacity_add(dev_resident_alloc, buf_b);
                        }
                        ++dev_chunks;

                        for (std::size_t k = 0; k < 2; ++k) {
                            const auto kind = static_cast<ScaleKind>(k);
                            const auto sinfo = source_->scale_info(il, roles[r], kind);
                            if (!sinfo.present) {
                                continue;
                            }
                            ggml_tensor * st = sinfo.is_scalar()
                                ? ggml_new_tensor_1d(ds.resident_ctx, GGML_TYPE_F32, 1)
                                : (sinfo.rows_per_expert == 1
                                    ? ggml_new_tensor_1d(ds.resident_ctx, GGML_TYPE_F32, static_cast<std::int64_t>(n_exp))
                                    : ggml_new_tensor_2d(ds.resident_ctx, GGML_TYPE_F32,
                                                         static_cast<std::int64_t>(sinfo.rows_per_expert),
                                                         static_cast<std::int64_t>(n_exp)));
                            ggml_format_name(st, "ppr.hetero.res.d%zu.l%zu.%s.%s", d, il, role_name(roles[r]),
                                             k == 0 ? "scale" : "input_scale");
                            const std::size_t sbuf_b = gpu_native_res
                                ? res_scale_bytes[il][r][k]
                                : align_up_sz(
                                      std::max<std::size_t>(
                                          ggml_backend_buft_get_alloc_size(res_buft, st),
                                          ggml_nbytes(st)),
                                      res_align);
                            ggml_backend_buffer_t sbuf = ggml_backend_buft_alloc_buffer(res_buft, sbuf_b);
                            if (!sbuf) {
                                throw Error(Failure::allocation,
                                            "failed to allocate resident scale buffer for layer " + std::to_string(il));
                            }
                            BackendBufferGuard sbuf_guard{sbuf};
                            ggml_backend_buffer_set_usage(sbuf_guard.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                            ggml_backend_tensor_alloc(sbuf_guard.buf, st, ggml_backend_buffer_get_base(sbuf_guard.buf));
                            ggml_backend_tensor_set(st, source_->scale_data(il, roles[r], kind), 0, sinfo.bytes);
                            rs.scale_buffers[r][k] = sbuf_guard.release();
                            rs.scale_tensors[r][k] = st;
                            rs.total_bytes = capacity_add(rs.total_bytes, sbuf_b);
                            if (gpu_native_res) {
                                dev_resident_alloc = capacity_add(dev_resident_alloc, sbuf_b);
                            }
                            ++dev_chunks;
                        }
                    }
                    dev_resident_slots = capacity_add(dev_resident_slots, n_exp);
                }
            }

            if (ds.paged_layers.empty()) {
                ds.pool_plan.max_chunk_bytes = effective_max_chunk;
                ds.pool_plan.layers.assign(n_layers, DeviceSlotLayerPlan{0, SIZE_MAX, 0, 0, {0, 0, 0}});
                for (std::size_t l = 0; l < n_layers; ++l) {
                    ds.pool_plan.layers[l].layer = l;
                }
            } else {
                // Early fail-closed check before VRAM allocation: paged MoE banks are mutated
                // dynamically on GPU during GET_ROWS; reject unsupported weight/scale/prec combos.
                if (ggml_backend_dev_t dev = ggml_backend_get_device(ds.gpu_backend)) {
                    for (const std::size_t il : ds.paged_layers) {
                        const std::int64_t probe_slots = std::max<std::int64_t>(
                            2, static_cast<std::int64_t>(source_->layer_top_k(il) + 1));
                        for (std::size_t r = 0; r < 3; ++r) {
                            if (!source_->has_role(il, roles[r])) continue;
                            const auto blk = source_->block(il, 0, roles[r]);
                            const auto ws = source_->scale_info(il, roles[r], ScaleKind::weight);
                            const auto xs = source_->scale_info(il, roles[r], ScaleKind::input);
                            if (!gpu_supports_mmid_role(dev, ds.gpu_buft, *source_, il, roles[r], probe_slots, 1)) {
                                throw Error(
                                    Failure::unsupported,
                                    "GPU backend " + ds.device_info.backend_name + " (" +
                                    ds.device_info.device_name + ") does not support paged MUL_MAT_ID for "
                                    "layer " + std::to_string(il) + " " + role_name(roles[r]) +
                                    " (type=" + std::string(ggml_type_name(blk.type)) +
                                    ", weight_scale=" + (ws.present ? "1" : "0") +
                                    ", input_scale=" + (xs.present ? "1" : "0") +
                                    "); use resident mode (fit layers in VRAM/UMA), pure CPU mode (-ngl 0), "
                                    "or a backend with native MUL_MAT_ID support (HIP/CUDA)");
                            }
                        }
                    }
                }

                const std::uint64_t paged_hard_budget = dev_hard_budget > dev_resident_alloc
                    ? (dev_hard_budget - dev_resident_alloc)
                    : 0;
                // On Apple Silicon Metal, ggml_metal_op_mul_mat_id_use_mm() requires src0->ne[2] <= 1024
                // to engage the simdgroup_mm GEMM prefill kernel (kernel_mul_mm_id) instead of falling
                // back to mul_mv_id. Capping usable slots per bank class to 1023 (+1 guard slot = 1024)
                // auto-splits large paged classes into balanced sub-classes while keeping full VRAM
                // pool capacity and 0 ggml/ diff.
                const bool is_metal_dev =
                    ds.is_metal_uma ||
                    ascii_contains_icase(ds.device_info.backend_name, "mtl") ||
                    ascii_contains_icase(ds.device_info.backend_name, "metal");
                std::size_t dev_paged_max_top_k = 0;
                for (const std::size_t il : ds.paged_layers) {
                    dev_paged_max_top_k = std::max(dev_paged_max_top_k, source_->layer_top_k(il));
                }
                const std::size_t metal_max_class_slots =
                    (is_metal_dev && dev_paged_max_top_k <= 1023)
                    ? static_cast<std::size_t>(1023)
                    : static_cast<std::size_t>(0);
                DeviceSlotPoolConfig dcfg;
                dcfg.vram_cs_budget_bytes = paged_hard_budget;
                dcfg.max_chunk_bytes = effective_max_chunk;
                dcfg.extra_guard_slots = 1;
                dcfg.max_slots_per_class = metal_max_class_slots;
                dcfg.active_layers = ds.paged_layers;
                ds.pool_plan = plan_device_slot_pool(*source_, ds.device_info, dcfg);

                const std::size_t n_classes = ds.pool_plan.classes.size();
                ds.classes.resize(n_classes);

                std::vector<std::size_t> owned_in_class(n_classes, 0);
                std::vector<std::size_t> owned_experts_in_class(n_classes, 0);
                std::vector<std::size_t> max_layer_experts_in_class(n_classes, 0);
                std::uint64_t total_class_weight = 0;
                for (const std::size_t il : ds.paged_layers) {
                    const std::size_t cid = ds.pool_plan.layers[il].class_id;
                    ++owned_in_class[cid];
                    const std::size_t le = source_->layer_experts(il);
                    owned_experts_in_class[cid] = capacity_add(owned_experts_in_class[cid], le);
                    max_layer_experts_in_class[cid] = std::max(max_layer_experts_in_class[cid], le);
                }
                for (std::size_t c = 0; c < n_classes; ++c) {
                    if (owned_in_class[c] > 0) {
                        total_class_weight = capacity_add(
                            total_class_weight,
                            capacity_mul(owned_in_class[c], ds.pool_plan.classes[c].stride));
                    }
                }

                ds.bank_ctx = ggml_init({ggml_tensor_overhead() * (n_classes * 9 + ds.paged_layers.size() * 6 + 16), nullptr, true});
                if (!ds.bank_ctx) {
                    throw Error(Failure::allocation, "failed to create HeteroExperts bank ggml_context");
                }
                ds.paged_scalar_scales.assign(n_layers, {});

                // Allocate any per-tensor scalar scales for paged layers upfront in one tiny GPU buffer.
                std::size_t paged_scalar_bytes = 0;
                struct ScalarScaleInit {
                    ggml_tensor * tensor = nullptr;
                    const float * host_ptr = nullptr;
                    std::size_t offset = 0;
                };
                std::vector<ScalarScaleInit> scalar_inits;
                for (const std::size_t il : ds.paged_layers) {
                    for (std::size_t r = 0; r < 3; ++r) {
                        if (!source_->has_role(il, roles[r])) continue;
                        for (std::size_t k = 0; k < 2; ++k) {
                            const auto kind = static_cast<ScaleKind>(k);
                            const auto sinfo = source_->scale_info(il, roles[r], kind);
                            if (!sinfo.is_scalar()) continue;
                            ggml_tensor * st = ggml_new_tensor_1d(ds.bank_ctx, GGML_TYPE_F32, 1);
                            ggml_format_name(st, "ppr.hetero.d%zu.l%zu.%s.%s.s", d, il, role_name(roles[r]),
                                             k == 0 ? "scale" : "input_scale");
                            const std::size_t raw = ggml_backend_buft_get_alloc_size(ds.gpu_buft, st);
                            const std::size_t sz = align_up_sz(std::max<std::size_t>(raw, sizeof(float)), buft_align);
                            scalar_inits.push_back({st, source_->scale_data(il, roles[r], kind), paged_scalar_bytes});
                            ds.paged_scalar_scales[il][r][k] = st;
                            paged_scalar_bytes = capacity_add(paged_scalar_bytes, sz);
                        }
                    }
                }
                if (paged_scalar_bytes > 0) {
                    ds.paged_scalar_buf = ggml_backend_buft_alloc_buffer(ds.gpu_buft, paged_scalar_bytes);
                    if (!ds.paged_scalar_buf) {
                        throw Error(Failure::allocation, "failed to allocate GPU paged scalar scale buffer");
                    }
                    ggml_backend_buffer_set_usage(ds.paged_scalar_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    auto * base_ptr = static_cast<unsigned char *>(ggml_backend_buffer_get_base(ds.paged_scalar_buf));
                    for (const auto & si : scalar_inits) {
                        ggml_backend_tensor_alloc(ds.paged_scalar_buf, si.tensor, base_ptr + si.offset);
                        ggml_backend_tensor_set(si.tensor, si.host_ptr, 0, sizeof(float));
                    }
                    dev_paged_alloc = capacity_add(dev_paged_alloc, paged_scalar_bytes);
                    ++dev_chunks;
                }

                std::vector<std::size_t> class_usable_slots(n_classes, 0);
                std::vector<std::array<ggml_tensor *, 3>> class_role_tensors(n_classes, {nullptr, nullptr, nullptr});
                std::vector<std::array<std::size_t, 3>> class_role_buf_bytes(n_classes, {0, 0, 0});
                std::vector<std::array<std::array<ggml_tensor *, 2>, 3>> class_scale_tensors(n_classes);
                std::vector<std::array<std::array<std::size_t, 2>, 3>> class_scale_buf_bytes(n_classes);

                auto measure_class = [&](std::size_t c, std::size_t slots_n, bool & fits_chunk) -> std::uint64_t {
                    const auto & cp = ds.pool_plan.classes[c];
                    fits_chunk = (metal_max_class_slots == 0 || slots_n <= metal_max_class_slots);
                    std::uint64_t class_total = 0;
                    for (std::size_t r = 0; r < 3; ++r) {
                        if (cp.key.role_bytes[r] == 0) {
                            class_role_buf_bytes[c][r] = 0;
                            continue;
                        }
                        const auto shape = cp.key.role_shapes[r];
                        ggml_tensor * t = class_role_tensors[c][r];
                        if (!t) {
                            t = ggml_new_tensor_3d(
                                ds.bank_ctx, cp.key.role_types[r], shape[0], shape[1],
                                static_cast<std::int64_t>(slots_n + 1));
                            ggml_format_name(t, "ppr.hetero.d%zu.c%zu.%s", d, c, role_name(roles[r]));
                            class_role_tensors[c][r] = t;
                        } else {
                            t->ne[2] = static_cast<std::int64_t>(slots_n + 1);
                            t->nb[3] = t->nb[2] * static_cast<std::size_t>(t->ne[2]);
                        }
                        const std::size_t raw_alloc = ggml_backend_buft_get_alloc_size(ds.gpu_buft, t);
                        const std::size_t buf_b = align_up_sz(
                            std::max<std::size_t>(raw_alloc, ggml_nbytes(t)), buft_align);
                        class_role_buf_bytes[c][r] = buf_b;
                        if (buf_b > effective_max_chunk) {
                            fits_chunk = false;
                        }
                        class_total = capacity_add(class_total, buf_b);

                        const std::array<std::size_t, 2> srows = {
                            cp.key.weight_scale_rows[r], cp.key.input_scale_rows[r]};
                        for (std::size_t k = 0; k < 2; ++k) {
                            if (srows[k] == 0) {
                                class_scale_buf_bytes[c][r][k] = 0;
                                continue;
                            }
                            ggml_tensor * st = class_scale_tensors[c][r][k];
                            if (!st) {
                                st = (srows[k] == 1)
                                    ? ggml_new_tensor_1d(ds.bank_ctx, GGML_TYPE_F32, static_cast<std::int64_t>(slots_n + 1))
                                    : ggml_new_tensor_2d(ds.bank_ctx, GGML_TYPE_F32,
                                                         static_cast<std::int64_t>(srows[k]),
                                                         static_cast<std::int64_t>(slots_n + 1));
                                ggml_format_name(st, "ppr.hetero.d%zu.c%zu.%s.%s", d, c, role_name(roles[r]),
                                                 k == 0 ? "scale" : "input_scale");
                                class_scale_tensors[c][r][k] = st;
                            } else if (srows[k] == 1) {
                                st->ne[0] = static_cast<std::int64_t>(slots_n + 1);
                                st->nb[1] = st->nb[0] * static_cast<std::size_t>(st->ne[0]);
                                st->nb[2] = st->nb[1];
                                st->nb[3] = st->nb[2];
                            } else {
                                st->ne[1] = static_cast<std::int64_t>(slots_n + 1);
                                st->nb[2] = st->nb[1] * static_cast<std::size_t>(st->ne[1]);
                                st->nb[3] = st->nb[2];
                            }
                            const std::size_t sraw = ggml_backend_buft_get_alloc_size(ds.gpu_buft, st);
                            const std::size_t sbuf_b = align_up_sz(
                                std::max<std::size_t>(sraw, ggml_nbytes(st)), buft_align);
                            class_scale_buf_bytes[c][r][k] = sbuf_b;
                            if (sbuf_b > effective_max_chunk) {
                                fits_chunk = false;
                            }
                            class_total = capacity_add(class_total, sbuf_b);
                        }
                    }
                    return class_total;
                };

                std::vector<std::uint64_t> class_total_bytes(n_classes, 0);
                std::vector<std::size_t> class_max_slots(n_classes, 0);
                std::uint64_t planned_dev_total = paged_scalar_bytes;
                for (std::size_t c = 0; c < n_classes; ++c) {
                    if (owned_in_class[c] == 0) {
                        continue;
                    }
                    const auto & cp = ds.pool_plan.classes[c];
                    // Prefer plan_device_slot_pool()'s 2-pass redistributed & topped-up slot count
                    // (which already reflects active_layers = ds.paged_layers, extra_guard_slots = 1,
                    // and metal_max_class_slots); only fall back to proportional split if a class
                    // was marked fallback_to_host.
                    std::size_t target_slots = 0;
                    if (!cp.fallback_to_host && cp.slots > 0) {
                        target_slots = std::min(cp.slots, owned_experts_in_class[c]);
                    } else if (total_class_weight > 0) {
                        const std::uint64_t cw = capacity_mul(owned_in_class[c], cp.stride);
                        const double frac = static_cast<double>(cw) / static_cast<double>(total_class_weight);
                        const std::uint64_t class_bytes = static_cast<std::uint64_t>(
                            static_cast<double>(paged_hard_budget) * frac);
                        const std::size_t raw_total = cp.stride > 0 ? static_cast<std::size_t>(class_bytes / cp.stride) : 0;
                        target_slots = raw_total > 1 ? (raw_total - 1) : 0;
                        target_slots = std::min(target_slots, owned_experts_in_class[c]);
                    }
                    // P2-4: Floor minority heterogeneous bank classes (e.g. 1-layer Q6_K alongside 47-layer
                    // Q4_K) to max_top_k so the budget trim loop (which trims larger classes first) and
                    // rebalance_bank_class_slots_for_ubatch() can rescue them before failing closed.
                    if (target_slots < cp.max_top_k && owned_experts_in_class[c] >= cp.max_top_k) {
                        target_slots = cp.max_top_k;
                    }
                    if (target_slots < cp.max_top_k) {
                        throw Error(Failure::insufficient_budget,
                                    "GPU " + std::to_string(ds.device_index) +
                                    " VRAM CS budget cannot hold top_k experts for bank class " + std::to_string(c));
                    }
                    std::size_t max_allowed_slots = owned_experts_in_class[c];
                    for (std::size_t r = 0; r < 3; ++r) {
                        const std::uint64_t role_b = cp.key.role_bytes[r];
                        if (role_b == 0) continue;
                        const std::size_t max_with_guard = static_cast<std::size_t>(effective_max_chunk / role_b);
                        if (max_with_guard <= 1) {
                            throw Error(Failure::insufficient_budget,
                                        "role tensor exceeds max_chunk_bytes for class " + std::to_string(c));
                        }
                        max_allowed_slots = std::min(max_allowed_slots, max_with_guard - 1);
                    }
                    if (metal_max_class_slots > 0) {
                        max_allowed_slots = std::min(max_allowed_slots, metal_max_class_slots);
                    }
                    class_max_slots[c] = max_allowed_slots;
                    std::size_t usable_slots = std::min(target_slots, max_allowed_slots);
                    if (usable_slots < cp.max_top_k) {
                        throw Error(Failure::insufficient_budget,
                                    "VRAM chunk cap cannot hold top_k + 1 guard slot for class " + std::to_string(c));
                    }
                    for (;;) {
                        bool fits_chunk = true;
                        const std::uint64_t total_c = measure_class(c, usable_slots, fits_chunk);
                        if (fits_chunk) {
                            class_total_bytes[c] = total_c;
                            break;
                        }
                        if (usable_slots <= cp.max_top_k) {
                            throw Error(Failure::insufficient_budget,
                                        "HeteroExperts role buffer exceeds max_chunk_bytes after backend padding");
                        }
                        --usable_slots;
                    }
                    class_usable_slots[c] = usable_slots;
                    planned_dev_total = capacity_add(planned_dev_total, class_total_bytes[c]);
                }

                while (planned_dev_total > paged_hard_budget) {
                    std::size_t best_c = kMissing;
                    std::size_t best_slack = 0;
                    for (std::size_t c = 0; c < n_classes; ++c) {
                        if (owned_in_class[c] == 0) continue;
                        const std::size_t min_k = ds.pool_plan.classes[c].max_top_k;
                        if (class_usable_slots[c] > min_k) {
                            const std::size_t slack = class_usable_slots[c] - min_k;
                            if (slack > best_slack) {
                                best_slack = slack;
                                best_c = c;
                            }
                        }
                    }
                    if (best_c == kMissing) {
                        throw Error(Failure::insufficient_budget,
                                    "GPU " + std::to_string(ds.device_index) +
                                    " VRAM CS budget (" + std::to_string(paged_hard_budget) +
                                    " B) cannot hold top_k + guard_slot + backend padding across owned bank classes (need " +
                                    std::to_string(planned_dev_total) + " B)");
                    }
                    --class_usable_slots[best_c];
                    bool fits_chunk = true;
                    const std::uint64_t prev_c = class_total_bytes[best_c];
                    const std::uint64_t next_c = measure_class(best_c, class_usable_slots[best_c], fits_chunk);
                    class_total_bytes[best_c] = next_c;
                    planned_dev_total = (planned_dev_total - prev_c) + next_c;
                }

                // Greedy top-up pass: reclaim any residual VRAM budget stranded after class caps
                // or backend-padding adjustments (strictly honoring chunk cap & metal_max_class_slots).
                while (planned_dev_total < paged_hard_budget) {
                    bool added = false;
                    for (std::size_t c = 0; c < n_classes; ++c) {
                        if (owned_in_class[c] == 0) continue;
                        if (class_usable_slots[c] >= class_max_slots[c]) continue;
                        bool fits_chunk = true;
                        const std::uint64_t prev_c = class_total_bytes[c];
                        const std::uint64_t next_c = measure_class(c, class_usable_slots[c] + 1, fits_chunk);
                        if (fits_chunk && (planned_dev_total - prev_c) + next_c <= paged_hard_budget) {
                            ++class_usable_slots[c];
                            class_total_bytes[c] = next_c;
                            planned_dev_total = (planned_dev_total - prev_c) + next_c;
                            added = true;
                        } else {
                            // Restore cached tensor shapes/bytes to class_usable_slots[c].
                            bool restore_ok = true;
                            (void) measure_class(c, class_usable_slots[c], restore_ok);
                        }
                    }
                    if (!added) break;
                }

                // Same-budget bank-class slot rebalancing to cross whole-layer expert thresholds
                // or raise the minimum safe_ubatch across heterogeneous bank classes.
                if (slot_rebalance_enabled_ && n_classes >= 2) {
                    std::vector<BankClassSlotConstraint> reb_in(n_classes);
                    for (std::size_t c = 0; c < n_classes; ++c) {
                        if (owned_in_class[c] == 0) continue;
                        const auto & cp = ds.pool_plan.classes[c];
                        std::size_t max_s = owned_experts_in_class[c];
                        for (std::size_t r = 0; r < 3; ++r) {
                            const std::uint64_t role_b = cp.key.role_bytes[r];
                            if (role_b == 0) continue;
                            const std::size_t max_with_guard = static_cast<std::size_t>(effective_max_chunk / role_b);
                            if (max_with_guard > 1) {
                                max_s = std::min(max_s, max_with_guard - 1);
                            }
                        }
                        if (metal_max_class_slots > 0) {
                            max_s = std::min(max_s, metal_max_class_slots);
                        }
                        reb_in[c].active = true;
                        reb_in[c].current_slots = class_usable_slots[c];
                        reb_in[c].min_slots = cp.max_top_k;
                        reb_in[c].max_slots = std::max(class_usable_slots[c], max_s);
                        reb_in[c].layer_experts = max_layer_experts_in_class[c];
                        reb_in[c].top_k = cp.max_top_k;
                        reb_in[c].weight = capacity_mul(owned_in_class[c], cp.stride);
                    }
                    const std::size_t ext_ub_cap = (adreno_max_ubatch_limit_ > 0)
                        ? adreno_max_ubatch_limit_
                        : std::numeric_limits<std::size_t>::max();
                    const auto reb = rebalance_bank_class_slots_for_ubatch(
                        reb_in, paged_scalar_bytes, paged_hard_budget, ext_ub_cap, measure_class);
                    if (reb.rebalanced) {
                        std::string old_str, new_str;
                        for (std::size_t c = 0; c < n_classes; ++c) {
                            if (owned_in_class[c] == 0) continue;
                            if (!old_str.empty()) { old_str += "/"; new_str += "/"; }
                            old_str += std::to_string(class_usable_slots[c]);
                            new_str += std::to_string(reb.slots[c]);
                            class_usable_slots[c] = reb.slots[c];
                        }
                        std::fprintf(stderr,
                            "[ppr-hetero] gpu[%d]: rebalanced bank class slots for ubatch "
                            "(slots %s -> %s, min_ub %zu -> %s, planned %.2f -> %.2f MiB, budget %.2f MiB)\n",
                            ds.device_index,
                            old_str.c_str(),
                            new_str.c_str(),
                            reb.old_min_ubatch,
                            (reb.new_min_ubatch == std::numeric_limits<std::size_t>::max())
                                ? "unrestricted"
                                : std::to_string(reb.new_min_ubatch).c_str(),
                            static_cast<double>(reb.old_total_bytes) / (1024.0 * 1024.0),
                            static_cast<double>(reb.new_total_bytes) / (1024.0 * 1024.0),
                            static_cast<double>(paged_hard_budget) / (1024.0 * 1024.0));
                    }
                    // Synchronize class_role_tensors/class_role_buf_bytes with final chosen slot counts
                    // after candidate exploration inside rebalance_bank_class_slots_for_ubatch().
                    planned_dev_total = paged_scalar_bytes;
                    for (std::size_t c = 0; c < n_classes; ++c) {
                        if (owned_in_class[c] == 0) continue;
                        bool fits_chunk = true;
                        class_total_bytes[c] = measure_class(c, class_usable_slots[c], fits_chunk);
                        planned_dev_total = capacity_add(planned_dev_total, class_total_bytes[c]);
                    }
                }

                // Real-shape fail-closed check after bank class sizing (catches backend max-tensor-size
                // / storage-buffer-range limits at actual `usable_slots + 1`, `top_k`, and `n_seq_max`).
                if (ggml_backend_dev_t dev_chk = ggml_backend_get_device(ds.gpu_backend)) {
                    const std::int64_t probe_batch = std::max<std::int64_t>(
                        1, static_cast<std::int64_t>(config_.n_seq_max));
                    for (const std::size_t il : ds.paged_layers) {
                        const std::size_t cid = ds.pool_plan.layers[il].class_id;
                        if (cid >= n_classes) continue;
                        const std::int64_t real_slots = static_cast<std::int64_t>(class_usable_slots[cid] + 1);
                        for (std::size_t r = 0; r < 3; ++r) {
                            if (!source_->has_role(il, roles[r])) continue;
                            const bool ok1 = gpu_supports_mmid_role(
                                dev_chk, ds.gpu_buft, *source_, il, roles[r], real_slots, 1);
                            const bool okb = (probe_batch <= 1) || gpu_supports_mmid_role(
                                dev_chk, ds.gpu_buft, *source_, il, roles[r], real_slots, probe_batch);
                            if (!ok1 || !okb) {
                                const auto blk = source_->block(il, 0, roles[r]);
                                throw Error(
                                    Failure::unsupported,
                                    "GPU backend " + ds.device_info.backend_name + " (" +
                                    ds.device_info.device_name + ") does not support paged MUL_MAT_ID at "
                                    "real bank shape (layer=" + std::to_string(il) + " " + role_name(roles[r]) +
                                    ", type=" + std::string(ggml_type_name(blk.type)) +
                                    ", slots=" + std::to_string(real_slots) +
                                    ", batch=" + std::to_string(probe_batch) + ")");
                            }
                        }
                    }
                }

                for (std::size_t c = 0; c < n_classes; ++c) {
                    if (owned_in_class[c] == 0) {
                        continue;
                    }
                    const auto & cp = ds.pool_plan.classes[c];
                    const std::size_t usable_slots = class_usable_slots[c];

                    auto & cs = ds.classes[c];
                    cs.slots = usable_slots;
                    cs.occupied_count = 0;
                    cs.guard_slot = usable_slots;
                    const std::size_t probation_reserve = std::min<std::size_t>(
                        usable_slots, std::max<std::size_t>(cp.max_top_k * 2, usable_slots / 8));
                    cs.protected_cap = usable_slots > probation_reserve ? (usable_slots - probation_reserve) : 0;
                    cs.protected_count = 0;
                    cs.invalidate_weakest_prot();
                    cs.free_scan_cursor = 0;
                    cs.prob_slots.clear();
                    cs.prob_slots.reserve(usable_slots);
                    cs.slot_prob_pos.assign(usable_slots, -1);
                    cs.role_bytes = cp.key.role_bytes;
                    cs.stride = cp.stride;
                    cs.entries.resize(usable_slots);

                    for (std::size_t r = 0; r < 3; ++r) {
                        if (cp.key.role_bytes[r] == 0) {
                            cs.buffers[r] = nullptr;
                            cs.banks[r] = nullptr;
                            continue;
                        }
                        ggml_tensor * t = class_role_tensors[c][r];
                        const std::size_t buf_bytes = class_role_buf_bytes[c][r];

                        const LiveVramReading live = query_effective_live_vram(
                            dev, /*allow_approx_sysfs_fallback=*/(d == 0 && n_devices == 1));
                        if (live.total_bytes > 0 &&
                            (buf_bytes > live.effective_free_bytes ||
                             live.effective_free_bytes - buf_bytes < dev_min_free_guard)) {
                            throw Error(Failure::insufficient_budget,
                                        "refusing GPU " + std::to_string(ds.device_index) +
                                        " bank chunk (" + std::to_string(buf_bytes) +
                                        " B) to protect free VRAM guard (free=" +
                                        std::to_string(live.effective_free_bytes) +
                                        " B, api_free=" + std::to_string(live.api_free_bytes) +
                                        " B, guard=" + std::to_string(dev_min_free_guard) + " B)");
                        }

                        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(ds.gpu_buft, buf_bytes);
                        if (!buf) {
                            throw Error(Failure::allocation,
                                        "failed to allocate GPU " + std::to_string(ds.device_index) +
                                        " bank buffer for class " + std::to_string(c) +
                                        " role " + role_name(roles[r]));
                        }
                        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                        ggml_backend_tensor_alloc(buf, t, ggml_backend_buffer_get_base(buf));
                        ggml_backend_tensor_set(t, zero_guard.data(),
                                                cs.guard_slot * cs.role_bytes[r], cs.role_bytes[r]);
                        cs.buffers[r] = buf;
                        cs.banks[r] = t;
                        dev_paged_alloc = capacity_add(dev_paged_alloc, buf_bytes);
                        ++dev_chunks;

                        const std::array<std::size_t, 2> srows = {
                            cp.key.weight_scale_rows[r], cp.key.input_scale_rows[r]};
                        for (std::size_t k = 0; k < 2; ++k) {
                            cs.scale_rows[r][k] = srows[k];
                            if (srows[k] == 0) {
                                cs.scale_buffers[r][k] = nullptr;
                                cs.scale_banks[r][k] = nullptr;
                                continue;
                            }
                            ggml_tensor * st = class_scale_tensors[c][r][k];
                            const std::size_t sbuf_bytes = class_scale_buf_bytes[c][r][k];
                            ggml_backend_buffer_t sbuf = ggml_backend_buft_alloc_buffer(ds.gpu_buft, sbuf_bytes);
                            if (!sbuf) {
                                throw Error(Failure::allocation,
                                            "failed to allocate GPU scale bank buffer for class " + std::to_string(c));
                            }
                            ggml_backend_buffer_set_usage(sbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                            ggml_backend_tensor_alloc(sbuf, st, ggml_backend_buffer_get_base(sbuf));
                            const std::size_t slot_sbytes = srows[k] * sizeof(float);
                            std::vector<unsigned char> zero_s(slot_sbytes, 0);
                            ggml_backend_tensor_set(st, zero_s.data(), cs.guard_slot * slot_sbytes, slot_sbytes);
                            cs.scale_buffers[r][k] = sbuf;
                            cs.scale_banks[r][k] = st;
                            dev_paged_alloc = capacity_add(dev_paged_alloc, sbuf_bytes);
                            ++dev_chunks;
                        }
                    }
                    {
                        const auto shared_probe = ggml_ext::TransferBridge::probe_metal_shared_bank(
                            cs.banks, cs.role_bytes, class_role_buf_bytes[c], cs.guard_slot,
                            ds.is_metal_uma, metal_direct_shared_enabled_);
                        if (shared_probe.enabled) {
                            cs.metal_direct_shared = true;
                            cs.metal_role_ptrs = shared_probe.role_ptrs;
                        }
                    }
                    dev_paged_slots = capacity_add(dev_paged_slots, usable_slots);
                    if (usable_slots < max_layer_experts_in_class[c] && cp.max_top_k > 0) {
                        const std::size_t cls_safe_ub = std::max<std::size_t>(1, usable_slots / cp.max_top_k);
                        computed_safe_ubatch = std::min(computed_safe_ubatch, cls_safe_ub);
                    }
                }
            }

            const std::uint64_t dev_vram_alloc = capacity_add(dev_resident_alloc, dev_paged_alloc);
            if (dev_budget_snap.matched && dev_budget_snap.has_authorized_pool_cap_d) {
                auto & rem_ref = shared_pool_rem_by_id[dev_budget_snap.mem_pool_id];
                rem_ref = (rem_ref > dev_vram_alloc) ? (rem_ref - dev_vram_alloc) : 0ULL;
            }
            const std::size_t dev_slots = capacity_add(dev_resident_slots, dev_paged_slots);
            std::size_t dev_owned_experts = 0;
            for (const std::size_t il : ds.owned_layers) {
                dev_owned_experts = capacity_add(dev_owned_experts, source_->layer_experts(il));
            }
            ds.base_vram_slots = dev_slots;
            ds.owned_expert_count = dev_owned_experts;

            ExpertCacheRuntimePolicyInput cache_pol_in{};
            cache_pol_in.requested_policy = config_.vram_policy;
            cache_pol_in.resident_slots = static_cast<std::uint64_t>(dev_resident_slots);
            cache_pol_in.paged_slots = static_cast<std::uint64_t>(dev_paged_slots);
            cache_pol_in.owned_experts = static_cast<std::uint64_t>(dev_owned_experts);
            const ExpertCacheRuntimePolicyDecision cache_pol = resolve_expert_cache_runtime_policy(cache_pol_in);
            ds.vram_residency_ratio = cache_pol.residency_ratio;
            ds.effective_vram_residency_ratio = cache_pol.residency_ratio;
            ds.effective_vram_policy = cache_pol.effective_policy;
            {
                const bool explicit_pfprot = prefill_protect_decode_hot_explicit_ || !auto_opt_enabled_;
                ds.effective_prefill_protect_decode_hot = resolve_auto_prefill_protect_decode_hot(
                    ds.dev_stats.memory_regime,
                    ds.paged_layers.size(),
                    ds.effective_vram_policy == HeteroVramPolicy::freq_2q,
                    explicit_pfprot,
                    config_.prefill_protect_decode_hot);
            }

            ds.dev_stats.resident_layers = ds.resident_layers.size();
            ds.dev_stats.paged_layers = ds.paged_layers.size();
            ds.dev_stats.owned_experts = dev_owned_experts;
            ds.dev_stats.resident_slots = dev_resident_slots;
            ds.dev_stats.paged_slots = dev_paged_slots;
            ds.dev_stats.requested_vram_policy = cache_pol.requested_policy;
            ds.dev_stats.vram_residency_numerator = cache_pol.residency_numerator;
            ds.dev_stats.vram_residency_denominator = cache_pol.residency_denominator;
            ds.dev_stats.resident_layer_ids.clear();
            ds.dev_stats.resident_layer_ids.reserve(ds.resident_layers.size());
            for (const std::size_t il : ds.resident_layers) {
                ds.dev_stats.resident_layer_ids.push_back(static_cast<std::uint32_t>(il));
            }
            std::sort(ds.dev_stats.resident_layer_ids.begin(), ds.dev_stats.resident_layer_ids.end());
            ds.dev_stats.paged_layer_ids.clear();
            ds.dev_stats.paged_layer_ids.reserve(ds.paged_layers.size());
            for (const std::size_t il : ds.paged_layers) {
                ds.dev_stats.paged_layer_ids.push_back(static_cast<std::uint32_t>(il));
            }
            std::sort(ds.dev_stats.paged_layer_ids.begin(), ds.dev_stats.paged_layer_ids.end());
            ds.dev_stats.vram_policy = ds.effective_vram_policy;
            ds.dev_stats.vram_budget_bytes = ds.vram_budget.available_for_cs_bytes;
            ds.dev_stats.vram_allocated_bytes = dev_vram_alloc;
            ds.dev_stats.resident_vram_bytes = dev_resident_alloc;
            ds.dev_stats.paged_vram_bytes = dev_paged_alloc;
            ds.dev_stats.vram_chunks = dev_chunks;
            ds.dev_stats.vram_slots = dev_slots;
            ds.dev_stats.vram_residency_ratio = ds.vram_residency_ratio;
            ds.dev_stats.effective_vram_residency_ratio = ds.effective_vram_residency_ratio;

            agg_vram_budget = capacity_add(agg_vram_budget, ds.vram_budget.available_for_cs_bytes);
            agg_vram_alloc = capacity_add(agg_vram_alloc, dev_vram_alloc);
            agg_resident_vram = capacity_add(agg_resident_vram, dev_resident_alloc);
            agg_paged_vram = capacity_add(agg_paged_vram, dev_paged_alloc);
            agg_resident_layers += ds.resident_layers.size();
            agg_paged_layers += ds.paged_layers.size();
            agg_vram_chunks += dev_chunks;
            agg_vram_slots += dev_slots;
            agg_paged_vram_slots += dev_paged_slots;
        }

        if (prefill_protect_decode_hot_explicit_) {
            prefill_protect_decode_hot_enabled_ = config_.prefill_protect_decode_hot;
        } else {
            bool any_dev_pfprot = false;
            for (const auto & ds : devices_) {
                if (ds.effective_prefill_protect_decode_hot) {
                    any_dev_pfprot = true;
                    break;
                }
            }
            prefill_protect_decode_hot_enabled_ = any_dev_pfprot;
        }

        if (verified_res_load) {
            source_->verify_identity();
            stats_.resident_load_ms = std::chrono::duration<double, std::milli>(
                Clock::now() - t_res_load_start).count();
        }
        res_load_buf.clear();
        res_load_buf.shrink_to_fit();

        if (has_adreno_vulkan_ && adreno_max_ubatch_limit_ > 0U) {
            computed_safe_ubatch = (computed_safe_ubatch == kMissing)
                ? adreno_max_ubatch_limit_
                : std::min(computed_safe_ubatch, adreno_max_ubatch_limit_);
        }
        safe_ubatch_limit_ = computed_safe_ubatch;

        first_moe_virt_layer_ = kMissing;
        for (std::size_t v = 0; v < n_virt_layers; ++v) {
            const std::size_t phys = virtual_to_phys_[v];
            if (source_->is_moe_layer(phys) && !phys_is_resident_[phys]) {
                first_moe_virt_layer_ = v;
                break;
            }
        }

        phys_slot_maps_.resize(n_layers);
        layer_slots_.resize(n_layers);
        expert_freq_.resize(n_layers);
        cs_cooldown_until_step_.resize(n_layers);
        last_routed_.resize(n_layers);
        last_l1_evict_step_.resize(n_layers);

        for (std::size_t il = 0; il < n_layers; ++il) {
            if (!source_->is_moe_layer(il) || phys_is_resident_[il]) {
                continue;
            }
            const std::size_t n_exp = source_->layer_experts(il);
            layer_slots_[il].assign(n_exp, kMissing);
            expert_freq_[il].assign(n_exp, 0);
            cs_cooldown_until_step_[il].assign(n_exp, 0);
            last_l1_evict_step_[il].assign(n_exp, 0);
            const auto & ds = devices_[layer_owner_[il]];
            const std::size_t cid = ds.pool_plan.layers[il].class_id;
            const std::int32_t guard_idx = static_cast<std::int32_t>(ds.classes[cid].guard_slot);
            phys_slot_maps_[il].assign(n_exp, guard_idx);
        }
        for (std::size_t v = 0; v < n_virt_layers; ++v) {
            if (!slot_maps_[v]) {
                continue;
            }
            const std::size_t phys_il = virtual_to_phys_[v];
            if (!phys_is_resident_[phys_il] && !phys_slot_maps_[phys_il].empty()) {
                std::memcpy(host_slot_map_ptrs_[v], phys_slot_maps_[phys_il].data(),
                            phys_slot_maps_[phys_il].size() * sizeof(std::int32_t));
            }
        }

        // Resolve and optionally auto-pack AoS sidecar after device placement & regimes settle,
        // strictly before io_uring fd registration and worker thread startup (zero shared mutation).
        {
            aos_sidecar_receipt_ = AosSidecarReceipt{};
            aos_sidecar_receipt_.populated = true;
            const bool allow_aos_direct = (direct_io_mode_ != IoDirectMode::off || source_->has_direct_io());

            if (source_->has_aos_cache()) {
                aos_sidecar_receipt_.status = source_->aos_cache_origin().empty()
                    ? std::string("reused_adjacent")
                    : source_->aos_cache_origin();
                aos_sidecar_receipt_.path = source_->aos_cache_path();
                aos_sidecar_receipt_.packed_experts = static_cast<std::uint64_t>(source_->aos_packed_experts());
                aos_sidecar_receipt_.direct_io_active = source_->aos_direct_io_active();
                aos_sidecar_receipt_.detail = "loaded_at_model_open";
            } else if (aos_cache_setting_ == "off") {
                aos_sidecar_receipt_.status = "skipped_disabled";
                aos_sidecar_receipt_.detail = "aos_cache_disabled";
            } else {
                // First check explicit aos_cache_dir read-only when auto/auto_pack is configured via pass config.
                const bool is_auto_mode = (aos_cache_setting_.empty() || aos_cache_setting_ == "auto");
                const bool is_auto_pack = (aos_cache_setting_ == "auto_pack");
                std::string fp16;
                if ((is_auto_mode || is_auto_pack) && !source_->model_path().empty()) {
                    try {
                        fp16 = format_aos_fingerprint_hex16(source_->aos_model_fingerprint());
                    } catch (...) {
                        fp16.clear();
                    }
                }
                const std::string resolved_dir = (is_auto_mode || is_auto_pack)
                    ? resolve_default_aos_cache_dir(aos_cache_dir_)
                    : std::string{};
                if ((is_auto_mode || is_auto_pack) && !resolved_dir.empty() && !fp16.empty() &&
                    aos_pack_scope_ != "paged_only") {
                    const std::string ro_target = build_aos_cache_target_path(
                        resolved_dir, source_->model_path(), fp16);
                    if (!ro_target.empty() && ::access(ro_target.c_str(), R_OK) == 0) {
                        auto mounted = ExpertSource::open_with_aos_sidecar_path(
                            *source_, ro_target, allow_aos_direct);
                        if (mounted && mounted->has_aos_cache()) {
                            source_ = std::move(mounted);
                            aos_sidecar_receipt_.status = "reused_cache_dir";
                            aos_sidecar_receipt_.path = source_->aos_cache_path();
                            aos_sidecar_receipt_.packed_experts = static_cast<std::uint64_t>(source_->aos_packed_experts());
                            aos_sidecar_receipt_.direct_io_active = source_->aos_direct_io_active();
                            aos_sidecar_receipt_.detail = "reused_existing_cache_dir";
                        }
                    }
                }

                if (!source_->has_aos_cache()) {
                    if (!is_auto_pack) {
                        aos_sidecar_receipt_.status = is_auto_mode ? "not_active" : "fallback_pack_error";
                        aos_sidecar_receipt_.detail = is_auto_mode
                            ? "auto_mode_readonly_no_sidecar"
                            : "explicit_sidecar_unavailable";
                    } else {
                        bool any_disk_paged_regime = false;
                        std::vector<std::size_t> all_paged_layers;
                        for (const auto & ds : devices_) {
                            if (!ds.paged_layers.empty()) {
                                all_paged_layers.insert(all_paged_layers.end(),
                                                        ds.paged_layers.begin(), ds.paged_layers.end());
                                if (ds.dev_stats.memory_regime == MemoryRegime::Q3TypeCDisk ||
                                    ds.dev_stats.memory_regime == MemoryRegime::Q4aUmaMid ||
                                    ds.dev_stats.memory_regime == MemoryRegime::Q4bUmaLow) {
                                    any_disk_paged_regime = true;
                                }
                            }
                        }
                        if (!any_disk_paged_regime || agg_paged_layers == 0 || all_paged_layers.empty()) {
                            aos_sidecar_receipt_.status = "skipped_regime";
                            aos_sidecar_receipt_.detail = "regime_not_disk_paged_or_zero_paged_layers";
                        } else if (resolved_dir.empty() || fp16.empty()) {
                            aos_sidecar_receipt_.status = "fallback_space_or_perm";
                            aos_sidecar_receipt_.detail = resolved_dir.empty()
                                ? "cache_dir_unresolved"
                                : "model_path_or_fingerprint_missing";
                            std::fprintf(stderr,
                                         "[ppr-aos] warning: auto_pack skipped (%s); falling back to original GGUF\n",
                                         aos_sidecar_receipt_.detail.c_str());
                        } else {
                            AosPackOptions pack_opts{};
                            std::string scope_tag;
                            if (aos_pack_scope_ == "paged_only") {
                                std::sort(all_paged_layers.begin(), all_paged_layers.end());
                                all_paged_layers.erase(
                                    std::unique(all_paged_layers.begin(), all_paged_layers.end()),
                                    all_paged_layers.end());
                                std::uint64_t lh = 1469598103934665603ULL;
                                for (const std::size_t pl : all_paged_layers) {
                                    lh ^= static_cast<std::uint64_t>(pl) + 0x9e3779b97f4a7c15ULL;
                                    lh *= 1099511628211ULL;
                                    if (pack_opts.layer_ranges.empty() ||
                                        pack_opts.layer_ranges.back().second + 1u != pl) {
                                        pack_opts.layer_ranges.emplace_back(pl, pl);
                                    } else {
                                        pack_opts.layer_ranges.back().second = pl;
                                    }
                                }
                                char tag_buf[32];
                                std::snprintf(tag_buf, sizeof(tag_buf), "paged_%08x",
                                              static_cast<unsigned>(lh & 0xFFFFFFFFULL));
                                scope_tag = tag_buf;
                            }

                            const std::string target_path = build_aos_cache_target_path(
                                resolved_dir, source_->model_path(), fp16, scope_tag);
                            const AosSidecarEstimate est = estimate_aos_sidecar_bytes(*source_, pack_opts);
                            const double est_mib = static_cast<double>(est.estimated_file_bytes) / (1024.0 * 1024.0);
                            auto last_progress_tp = std::chrono::steady_clock::now() - std::chrono::seconds(10);
                            pack_opts.progress_cb = [&, est_mib](std::size_t done, std::size_t total, std::uint64_t written) {
                                const auto now_tp = std::chrono::steady_clock::now();
                                if (done == 1u || done == total ||
                                    std::chrono::duration_cast<std::chrono::milliseconds>(now_tp - last_progress_tp).count() >= 2000) {
                                    last_progress_tp = now_tp;
                                    std::fprintf(stderr,
                                                 "[ppr-aos] auto-packing layer %zu/%zu (%.1f / %.1f MiB)...\n",
                                                 done, total,
                                                 static_cast<double>(written) / (1024.0 * 1024.0),
                                                 est_mib);
                                }
                            };

                            std::shared_ptr<const ExpertSource> verified_mounted;
                            auto verify_cb = [&](const std::string & p) -> bool {
                                auto cand = ExpertSource::open_with_aos_sidecar_path(
                                    *source_, p, allow_aos_direct);
                                if (cand && cand->has_aos_cache()) {
                                    verified_mounted = std::move(cand);
                                    return true;
                                }
                                return false;
                            };

                            const AosAutoPackResult ap_res = ensure_aos_sidecar_auto_packed(
                                *source_, target_path, pack_opts, aos_pack_min_free_bytes_, verify_cb);
                            aos_sidecar_receipt_.pack_elapsed_ms = ap_res.elapsed_ms;
                            if (ap_res.ok) {
                                if (!verified_mounted) {
                                    verified_mounted = ExpertSource::open_with_aos_sidecar_path(
                                        *source_, ap_res.target_path, allow_aos_direct);
                                }
                                if (verified_mounted && verified_mounted->has_aos_cache()) {
                                    source_ = std::move(verified_mounted);
                                    aos_sidecar_receipt_.status = ap_res.status;
                                    aos_sidecar_receipt_.path = source_->aos_cache_path();
                                    aos_sidecar_receipt_.packed_experts = static_cast<std::uint64_t>(source_->aos_packed_experts());
                                    aos_sidecar_receipt_.direct_io_active = source_->aos_direct_io_active();
                                    aos_sidecar_receipt_.detail = ap_res.detail;
                                    std::fprintf(stderr,
                                                 "[ppr-aos] auto_pack ready: status=%s path='%s' experts=%zu elapsed=%llu ms direct_io=%d stale_tmp_cleaned=%zu\n",
                                                 aos_sidecar_receipt_.status.c_str(),
                                                 aos_sidecar_receipt_.path.c_str(),
                                                 source_->aos_packed_experts(),
                                                 static_cast<unsigned long long>(ap_res.elapsed_ms),
                                                 source_->aos_direct_io_active() ? 1 : 0,
                                                 ap_res.stale_tmp_cleaned);
                                } else {
                                    aos_sidecar_receipt_.status = "fallback_pack_error";
                                    aos_sidecar_receipt_.path = ap_res.target_path;
                                    aos_sidecar_receipt_.detail = "post_pack_open_verification_failed";
                                    std::fprintf(stderr,
                                                 "[ppr-aos] warning: auto-packed sidecar '%s' failed post-pack verification; falling back to original GGUF\n",
                                                 ap_res.target_path.c_str());
                                }
                            } else {
                                aos_sidecar_receipt_.status = ap_res.status;
                                aos_sidecar_receipt_.path = ap_res.target_path;
                                aos_sidecar_receipt_.detail = ap_res.detail;
                                std::fprintf(stderr,
                                             "[ppr-aos] warning: auto_pack did not activate (status=%s, detail=%s); falling back to original GGUF\n",
                                             ap_res.status.c_str(), ap_res.detail.c_str());
                            }
                        }
                    }
                }
            }
        }

        std::size_t staging_bytes = 0;
        cold_cpu_active_ = false;
        if (agg_paged_layers > 0) {
            const std::size_t page = static_cast<std::size_t>(source_->page_size());
            staging_slot_stride_ = align_up_sz(max_expert_stride_in(*source_), page);
            std::size_t wave_slots = 1;
            if (config_.staging_slots > 0) {
                wave_slots = config_.staging_slots;
            } else {
                const std::size_t cap_256m = std::max<std::size_t>(1, (256ULL * 1024 * 1024) / staging_slot_stride_);
                wave_slots = std::min<std::size_t>(cap_256m, std::max<std::size_t>(source_->top_k() * 4, 64));
            }
            // On Apple Metal UMA when every paged class uses zero-copy direct-shared reads into
            // Metal buffers, keep full parallel wave_slots in demand_slots_ while allocating only
            // a single fallback slot in staging_buf_ (saves ~184 MiB of unused UMA staging RAM).
            bool all_paged_metal_direct_shared = true;
            for (const auto & ds : devices_) {
                for (const auto & cs : ds.classes) {
                    if (cs.slots > 0 && !cs.metal_direct_shared) {
                        all_paged_metal_direct_shared = false;
                        break;
                    }
                }
                if (!all_paged_metal_direct_shared) {
                    break;
                }
            }
            staging_slots_ = (config_.staging_slots == 0 && all_paged_metal_direct_shared)
                ? std::size_t(1)
                : wave_slots;
            staging_bytes = capacity_mul(staging_slots_, staging_slot_stride_);
            ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
            ggml_backend_dev_t primary_dev = ggml_backend_get_device(devices_[0].gpu_backend);
            ggml_backend_buffer_type_t host_buft = primary_dev ? ggml_backend_dev_host_buffer_type(primary_dev) : nullptr;
            if (!host_buft) {
                host_buft = cpu_buft;
            }
            staging_buf_ = ggml_backend_buft_alloc_buffer(host_buft, staging_bytes);
            if (!staging_buf_) {
                staging_buf_ = ggml_backend_buft_alloc_buffer(cpu_buft, staging_bytes);
            }
            if (!staging_buf_) {
                throw Error(Failure::allocation, "failed to allocate HeteroExperts staging buffer");
            }
            staging_base_ = static_cast<unsigned char *>(ggml_backend_buffer_get_base(staging_buf_));

            // Optional tiny pinned control DMA buffer for router ids (D2H) & slot_map (H2D)
            // without changing slot_map_buf_'s CPU weight buft (preserves ggml_backend_sched splits).
            pinned_slotmap_ptrs_.assign(n_virt_layers, nullptr);
            pinned_miss_slotmap_ptrs_.assign(n_virt_layers, nullptr);
            if (host_buft && host_buft != cpu_buft) {
                constexpr std::size_t kPinnedIdsCap = 4096;
                std::size_t ctrl_bytes = align_up_sz(kPinnedIdsCap * sizeof(std::int32_t), 64);
                std::vector<std::size_t> sm_offsets(n_virt_layers, kMissing);
                std::vector<std::size_t> msm_offsets(n_virt_layers, kMissing);
                for (std::size_t v = 0; v < n_virt_layers; ++v) {
                    if (slot_maps_[v]) {
                        sm_offsets[v] = ctrl_bytes;
                        ctrl_bytes = capacity_add(ctrl_bytes, align_up_sz(ggml_nbytes(slot_maps_[v]), 64));
                    }
                    if (v < miss_slot_maps_.size() && miss_slot_maps_[v]) {
                        msm_offsets[v] = ctrl_bytes;
                        ctrl_bytes = capacity_add(ctrl_bytes, align_up_sz(ggml_nbytes(miss_slot_maps_[v]), 64));
                    }
                }
                pinned_ctrl_buf_ = ggml_backend_buft_alloc_buffer(host_buft, ctrl_bytes);
                if (pinned_ctrl_buf_) {
                    auto * cbase = static_cast<unsigned char *>(ggml_backend_buffer_get_base(pinned_ctrl_buf_));
                    std::memset(cbase, 0, ctrl_bytes);
                    pinned_ids_ptr_ = reinterpret_cast<std::int32_t *>(cbase);
                    pinned_ids_cap_ = kPinnedIdsCap;
                    for (std::size_t v = 0; v < n_virt_layers; ++v) {
                        if (sm_offsets[v] != kMissing) {
                            pinned_slotmap_ptrs_[v] = reinterpret_cast<std::int32_t *>(cbase + sm_offsets[v]);
                        }
                        if (msm_offsets[v] != kMissing) {
                            pinned_miss_slotmap_ptrs_[v] = reinterpret_cast<std::int32_t *>(cbase + msm_offsets[v]);
                        }
                    }
                }
            }

            worker_count_ = config_.io_threads > 1 ? config_.io_threads : 0;
            demand_slots_ = wave_slots;

            wave_ready_ = std::make_unique<std::atomic<std::uint8_t>[]>(demand_slots_);
            wave_role_ready_mask_ = std::make_unique<std::atomic<std::uint8_t>[]>(demand_slots_);
            wave_roles_left_ = std::make_unique<std::atomic<std::uint8_t>[]>(demand_slots_);
            wave_from_hs_ = std::make_unique<std::atomic<std::uint8_t>[]>(demand_slots_);
            wave_issued_.assign(demand_slots_, 0);
            wave_role_issued_.assign(demand_slots_, 0);
            wave_retain_leases_.resize(demand_slots_);
            wave_metal_dst_ptrs_.assign(demand_slots_, {nullptr, nullptr, nullptr});
            wave_tasks_.reserve(demand_slots_ * 3);
            for (std::size_t i = 0; i < demand_slots_; ++i) {
                wave_ready_[i].store(0, std::memory_order_relaxed);
                wave_role_ready_mask_[i].store(0, std::memory_order_relaxed);
                wave_roles_left_[i].store(0, std::memory_order_relaxed);
                wave_from_hs_[i].store(0, std::memory_order_relaxed);
            }

            // +1 extra bounce slot so main thread can participate safely in pure-HS demand waves.
            const std::size_t bounce_slots = worker_count_ + 1;
            {
                const std::size_t max_rb = max_role_bytes_in(*source_);
                const std::size_t max_exp = max_expert_stride_in(*source_);
                const std::size_t coalesce_cap = std::max<std::size_t>(std::max(max_rb, max_exp), 4ULL << 20);
                const std::size_t usable = align_up_sz(
                    capacity_add(coalesce_cap, capacity_mul(2, page)), page);
                const std::size_t per_worker_alloc = capacity_add(usable, page);
                const std::size_t total_bounce = capacity_mul(bounce_slots, per_worker_alloc);
                io_ledger_ = AllocationLedger::create(capacity_add(total_bounce, page * bounce_slots));
                worker_bounces_.resize(bounce_slots);
                for (std::size_t w = 0; w < bounce_slots; ++w) {
                    worker_bounces_[w].alloc = io_ledger_->allocate(per_worker_alloc);
                    const auto raw = reinterpret_cast<std::uintptr_t>(worker_bounces_[w].alloc.data());
                    const auto aligned = (raw + static_cast<std::uintptr_t>(page - 1)) &
                                         ~static_cast<std::uintptr_t>(page - 1);
                    worker_bounces_[w].aligned = reinterpret_cast<unsigned char *>(aligned);
                    worker_bounces_[w].usable = per_worker_alloc - static_cast<std::size_t>(aligned - raw);
                }
            }

#ifdef __linux__
            if (use_io_uring_) {
                try {
                    std::vector<int> fds = source_->all_fds();
                    for (const int dfd : source_->all_direct_fds()) {
                        if (dfd >= 0) {
                            fds.push_back(dfd);
                        }
                    }
                    if (source_->aos_fd() >= 0) {
                        fds.push_back(source_->aos_fd());
                    }
                    if (source_->aos_direct_fd() >= 0) {
                        fds.push_back(source_->aos_direct_fd());
                    }
                    hetero_uring_ = std::make_unique<IoUringRing>(
                        static_cast<std::uint32_t>(uring_qd_), fds, /*single_issuer=*/false);
                } catch (...) {
                    hetero_uring_.reset();
                    use_io_uring_ = false;
                }
            }
#endif

            // Authoritative EnvClass resolution from final measured per-device VRAM budget,
            // cgroup-aware host memory availability, and explicit HS budget (shared across
            // native llama-cli and llama-server).
            // When PprHostBudgetBroker is bound, use its single pre-init available RAM sample
            // rather than re-reading live MemAvailable (immune to pretouch=false unfaulted pages).
            const std::optional<std::uint64_t> mem_avail_opt = host_budget_broker_
                ? host_budget_broker_->initial_avail_host_bytes()
                : query_host_mem_available_opt();
            const std::uint64_t mem_avail = mem_avail_opt.value_or(0);
            {
                EnvClassificationInput env_in;
                env_in.topology = all_strong_uma_
                    ? DeviceTopologyClass::strong_uma_gpu
                    : DeviceTopologyClass::discrete_gpu;
                // agg_vram_budget is already net VRAM available for CS after deducting
                // non-expert weights, KV/SSM, compute workspace, driver reserve, and safety headroom.
                env_in.total_free_vram_bytes = agg_vram_budget;
                env_in.model_expert_bytes = total_owned_expert_bytes_;
                env_in.host_mem_available_bytes = mem_avail;
                if (config_.host_hs_budget_explicit) {
                    env_in.explicit_hs_budget_bytes = config_.host_hs_budget_bytes;
                }
                const EnvClassificationResult env_res = classify_runtime_env(env_in);
                env_class_ = env_res.env_class;
                env_host_hs_usable_ = env_res.host_hs_usable;
                if (env_class_ == EnvClass::type_b) {
                    env_policy_reason_ = "type_b_strong_uma_unified_pool";
                } else if (env_class_ == EnvClass::type_a) {
                    env_policy_reason_ = (env_res.vram_coverage_ratio >= 0.80)
                        ? "type_a_vram_dominant_ge_80pct"
                        : "type_a_host_hs_below_25pct_overflow";
                } else if (env_class_ == EnvClass::type_c) {
                    env_policy_reason_ = "type_c_tiered_vram_cs_host_hs";
                } else {
                    env_policy_reason_ = "cpu_fallback";
                }
            }
            {
                ProfileValidationContext pm_ctx;
                pm_ctx.arch = source_->architecture();
                pm_ctx.layers = source_->layers();
                pm_ctx.experts = source_->experts();
                pm_ctx.top_k = source_->top_k();
                pm_ctx.env_class = env_class_;
                pm_ctx.topology = all_strong_uma_
                    ? DeviceTopologyClass::strong_uma_gpu
                    : DeviceTopologyClass::discrete_gpu;
                if (!devices_.empty()) {
                    const std::string & bname = devices_[0].device_info.backend_name;
                    if (ascii_contains_icase(bname, "vulkan")) {
                        pm_ctx.backend = BackendPreference::vulkan;
                    } else if (ascii_contains_icase(bname, "rocm") || ascii_contains_icase(bname, "hip")) {
                        pm_ctx.backend = BackendPreference::hip;
                    } else if (ascii_contains_icase(bname, "cuda")) {
                        pm_ctx.backend = BackendPreference::cuda;
                    } else if (ascii_contains_icase(bname, "mtl") || ascii_contains_icase(bname, "metal")) {
                        pm_ctx.backend = BackendPreference::metal;
                    }
                }
                validate_server_profile_matches(pm_ctx);
            }

            const bool allow_hs = !all_strong_uma_ || uma_host_hs_override_;
            std::uint64_t paged_expert_bytes = 0;
            for (std::size_t il = 0; il < n_layers; ++il) {
                if (!source_->is_moe_layer(il) || phys_is_resident_[il]) {
                    continue;
                }
                const std::size_t n_exp = source_->layer_experts(il);
                for (const auto role : roles) {
                    if (source_->has_role(il, role)) {
                        paged_expert_bytes += static_cast<std::uint64_t>(source_->block(il, 0, role).bytes) *
                                              static_cast<std::uint64_t>(n_exp);
                    }
                }
            }
            // v0.6.4 Step 3 (Probe 3A): True over-RAM Disk-Bound gate for PPR_DIRECT_IO=auto.
            // Probe 3A on RX 7900 XT proved full O_DIRECT yields +48.7% decode & -24.0% prefill
            // when paged model experts exceed available Host RAM (e.g. 235B 133 GiB @ 96 GiB RAM),
            // whereas in-RAM models (e.g. GLM 69 GiB) benefit from keeping buffered page cache.
            over_ram_disk_bound_ = (env_class_ == EnvClass::type_c) &&
                                   (mem_avail > 0) &&
                                   (paged_expert_bytes > mem_avail);
            auto_direct_io_active_ = (direct_io_mode_ == IoDirectMode::auto_select) &&
                                     source_->has_direct_io() &&
                                     over_ram_disk_bound_;
            stats_.over_ram_disk_bound = over_ram_disk_bound_;
            stats_.auto_direct_io_active = auto_direct_io_active_;
            for (auto & ds : devices_) {
                ds.dev_stats.over_ram_disk_bound = over_ram_disk_bound_;
                ds.dev_stats.auto_direct_io_active = auto_direct_io_active_;
            }
            std::uint64_t effective_hs_budget = config_.host_hs_budget_bytes;
            if (host_budget_broker_) {
                ExpertHsLeaseRequest hs_req;
                hs_req.allow_hs = allow_hs && (config_.host_hs_budget_explicit || config_.auto_host_hs_budget);
                hs_req.desktop_active = resolved_guard_.guard_active;
                hs_req.paged_expert_bytes = paged_expert_bytes;
                hs_req.fixed_overhead_bytes = capacity_add(
                    capacity_add(static_cast<std::uint64_t>(staging_bytes), source_->expert_scale_bytes()),
                    512ULL << 20);
                if (config_.host_hs_budget_explicit) {
                    hs_req.explicit_hs_bytes = config_.host_hs_budget_bytes;
                } else if (effective_hs_budget > 0) {
                    hs_req.explicit_hs_bytes = effective_hs_budget;
                }
                hs_req.env_class = env_class_;
                hs_req.env_host_hs_usable = env_host_hs_usable_;
                hs_req.min_top_k_bytes =
                    static_cast<std::uint64_t>(source_->top_k()) *
                    static_cast<std::uint64_t>(max_expert_stride_in(*source_));
                effective_hs_budget = host_budget_broker_->reserve_expert_hs(hs_req);
            } else if (allow_hs && !config_.host_hs_budget_explicit && effective_hs_budget == 0 &&
                config_.auto_host_hs_budget) {
                effective_hs_budget = compute_auto_host_hs_budget_bytes(
                    mem_avail, paged_expert_bytes,
                    capacity_add(static_cast<std::uint64_t>(staging_bytes), source_->expert_scale_bytes()),
                    resolved_guard_.guard_active);
                // Preserve Type A small-buffer contract ONLY when Host HS is unusable (< 25% of overflow).
                // When VRAM >= 80% AND env_host_hs_usable_ == true, compute_auto_host_hs_budget_bytes()
                // already bounds effective_hs_budget <= paged_expert_bytes within safe RAM headroom.
                if (env_class_ == EnvClass::type_a && !env_host_hs_usable_ && effective_hs_budget > 0) {
                    constexpr std::uint64_t kTypeAUnusableCap = 256ULL << 20;
                    effective_hs_budget = std::min(effective_hs_budget, kTypeAUnusableCap);
                    constexpr std::uint64_t kGranularity = 16ULL << 20;
                    effective_hs_budget = (effective_hs_budget / kGranularity) * kGranularity;
                    const std::uint64_t min_top_k_bytes =
                        static_cast<std::uint64_t>(source_->top_k()) *
                        static_cast<std::uint64_t>(max_expert_stride_in(*source_));
                    if (effective_hs_budget < min_top_k_bytes) {
                        effective_hs_budget = 0;
                    }
                }
            }
            if (allow_hs && effective_hs_budget > 0) {
                SlotPoolConfig hs_cfg;
                hs_cfg.residency.policy = CsPolicy::shared;
                hs_cfg.residency.budget = static_cast<std::size_t>(effective_hs_budget);
                hs_cfg.domain = SlotMemoryDomain::host_hs;
                const auto hs_plan = plan_slot_pool(*source_, hs_cfg);
                host_hs_ledger_ = AllocationLedger::create(
                    capacity_add(hs_plan.total_bytes, 16ULL * 1024 * 1024));
                host_hs_pool_ = std::make_unique<SlotPool>(hs_plan, host_hs_ledger_, false);
                stats_.host_hs_bytes = hs_plan.total_bytes;
                stats_.host_hs_slots = hs_plan.total_slots;
                // Direction 3: Register bounded pinned Host HS bands BEFORE spawning workers/warmer.
                register_pinned_hs(mem_avail_opt);
            }

            const bool has_usable_hs = host_hs_pool_ &&
                host_hs_pool_->max_active_class_slots() >= source_->top_k();
            for (auto & ds : devices_) {
                const bool is_uma = (ds.device_info.topology == DeviceTopologyClass::strong_uma_gpu);
                bool paged_types_cpu_supported = true;
                ggml_type unsupported_cold_type = GGML_TYPE_COUNT;
                for (const std::size_t il : ds.paged_layers) {
                    for (const auto role : roles) {
                        if (!source_->has_role(il, role)) continue;
                        const auto btype = source_->block(il, 0, role).type;
                        if (!cpu_supports_expert_type(btype)) {
                            paged_types_cpu_supported = false;
                            unsupported_cold_type = btype;
                            break;
                        }
                    }
                    if (!paged_types_cpu_supported) break;
                }
                ds.cold_auto_threshold = (config_.n_seq_max > 1) ? 0.55 : 0.25;
                ds.cold_cpu_capable = config_.allow_cold_cpu && has_usable_hs && !is_uma &&
                                      !ds.paged_layers.empty() && paged_types_cpu_supported;
                if (config_.allow_cold_cpu && has_usable_hs && !is_uma && !ds.paged_layers.empty() &&
                    !paged_types_cpu_supported && config_.cold_cpu_mode == HeteroColdCpuMode::always_on) {
                    throw Error(Failure::unsupported,
                                std::string("Cold-CPU executor does not support expert block type ") +
                                ggml_type_name(unsupported_cold_type));
                }
                const std::vector<PerDeviceResidencyFacts> dev_res = {{
                    ds.device_index,
                    is_uma,
                    !ds.paged_layers.empty(),
                    ds.base_vram_slots,
                    ds.owned_expert_count,
                }};
                const ColdCpuDecision cdec = evaluate_cold_cpu_per_device(
                    config_.cold_cpu_mode,
                    env_class_,
                    has_usable_hs,
                    /*model_traits_ok=*/config_.allow_cold_cpu,
                    /*quant_types_ok=*/paged_types_cpu_supported,
                    /*n_slots=*/static_cast<std::size_t>(std::max<std::uint32_t>(1u, config_.n_seq_max)),
                    /*fallback_global_coverage=*/ds.vram_residency_ratio,
                    /*is_uma_or_cpu=*/is_uma,
                    /*is_paged_moe=*/!ds.paged_layers.empty(),
                    dev_res);
                ds.cold_cpu_active = cdec.any_active;
                ds.dev_stats.cold_cpu_active = ds.cold_cpu_active;
                if (ds.cold_cpu_active) {
                    cold_cpu_active_ = true;
                }
            }

            if (cold_cpu_active_) {
                if (host_hs_pool_ && config_.hs_cold_warm_tiering) {
                    host_hs_pool_->set_demand_cold_warm_tiering(true);
                }
                max_cold_batch_tokens_ = std::clamp<std::size_t>(
                    max_decode_batch_tokens(), 1, kMaxColdCpuBatchTokens);
                cold_executor_ = create_cpu_cold_executor(
                    source_, host_hs_pool_->max_active_class_slots(),
                    config_.cold_cpu_threads, max_cold_batch_tokens_);
                cold_ids_scratch_.reserve(source_->experts());
                cold_phys_slot_for_rank_.assign(source_->top_k(), -1);
                cold_p1_slots_.reserve(source_->top_k());
                cold_p1_ranks_.reserve(source_->top_k());
                cold_p2_slots_.reserve(source_->top_k());
                cold_p2_ranks_.reserve(source_->top_k());
                cold_p1_matrix_.reserve(max_cold_batch_tokens_ * source_->top_k());
                cold_p2_matrix_.reserve(max_cold_batch_tokens_ * source_->top_k());
                cold_slot_by_expert_.assign(source_->experts(), -1);
                cold_p1_by_expert_.assign(source_->experts(), 0);
                is_cold_expert_.assign(source_->experts(), 0);
            }

            if (worker_count_ > 0) {
                workers_.reserve(worker_count_);
                for (std::size_t w = 0; w < worker_count_; ++w) {
                    workers_.emplace_back([this, w]() { worker_loop(w); });
                }
            }

            seen_gen_.assign(source_->experts(), 0);
            batch_hits_scratch_.assign(source_->experts(), 0);
            batch_last_tok_scratch_.assign(source_->experts(), 0);
            batch_nonverify_first_seq_.assign(source_->experts(), -1);
            batch_nonverify_multi_seq_.assign(source_->experts(), 0);
            unique_experts_.reserve(source_->experts());
            miss_plans_.reserve(source_->experts());
            demand_miss_indices_.reserve(source_->experts());

            // v0.6.2 Step 1: Load optional hotspot expert ID profile BEFORE hs_warmer starts
            // so hs_warmer prioritizes historical hot experts across all paged layers!
            load_hotspot_profile_if_configured();

            // Direction 2: Launch P2 background low-priority sequential Host HS warmer
            // AFTER Host HS + pinned registration + worker pool are ready.
            start_hs_warmer(paged_expert_bytes);
        } else {
            worker_count_ = 0;
            staging_slots_ = 0;
            demand_slots_ = 0;
            env_class_ = all_strong_uma_ ? EnvClass::type_b : EnvClass::type_a;
            env_host_hs_usable_ = false;
            env_policy_reason_ = all_strong_uma_
                ? "type_b_strong_uma_all_resident"
                : "type_a_all_resident";
            for (auto & ds : devices_) {
                ds.cold_cpu_active = false;
                ds.dev_stats.cold_cpu_active = false;
            }
        }

        stats_.gpu_count = n_devices;
        stats_.vram_budget_bytes = agg_vram_budget;
        stats_.vram_allocated_bytes = agg_vram_alloc;
        if (host_budget_broker_) {
            host_budget_broker_->settle_expert_hs(
                stats_.host_hs_bytes,
                all_strong_uma_ ? agg_vram_alloc : 0ULL);
        }
        stats_.resident_vram_bytes = agg_resident_vram;
        stats_.paged_vram_bytes = agg_paged_vram;
        stats_.resident_layers = agg_resident_layers;
        stats_.paged_layers = agg_paged_layers;
        stats_.safe_ubatch_limit = (safe_ubatch_limit_ == kMissing) ? 0 : safe_ubatch_limit_;
        stats_.vram_chunks = agg_vram_chunks;
        stats_.vram_slots = agg_vram_slots;
        stats_.paged_vram_slots = agg_paged_vram_slots;
        stats_.env_class = env_class_;
        stats_.env_host_hs_usable = env_host_hs_usable_;
        stats_.env_policy_reason = env_policy_reason_;
        stats_.staging_bytes = staging_bytes;
        stats_.staging_slots = staging_slots_;
        stats_.io_threads = std::max<std::size_t>(1, worker_count_);
        recompute_agg_cold_cpu_active();
        stats_.cold_cpu_active = cold_cpu_active_;
        stats_.cold_cpu_threads = cold_executor_ ? cold_executor_->threads() : 0;
        stats_.desktop_guard_active = guard.guard_active;

        total_model_experts_ = 0;
        resident_model_experts_ = 0;
        for (std::size_t pl = 0; pl < n_layers; ++pl) {
            if (!source_->is_moe_layer(pl)) {
                continue;
            }
            const std::uint64_t ne = static_cast<std::uint64_t>(source_->layer_experts(pl));
            total_model_experts_ += ne;
            if (pl < phys_is_resident_.size() && phys_is_resident_[pl]) {
                resident_model_experts_ += ne;
            }
        }
        stats_.capacity_residency_ratio = compute_capacity_residency_ratio();
        stats_.occupied_residency_ratio = compute_occupied_residency_ratio();

        if (async_overlap_mode_ == AsyncOverlapMode::off || agg_paged_layers == 0) {
            async_overlap_level_ = AsyncOverlapLevel::level_0_bypass;
        } else if (all_strong_uma_) {
            async_overlap_level_ = AsyncOverlapLevel::level_2a_uma_storage;
        } else if (stats_.capacity_residency_ratio >= 0.9999) {
            async_overlap_level_ = AsyncOverlapLevel::level_1_h2d_only;
        } else {
            async_overlap_level_ = AsyncOverlapLevel::level_2b_full_pipeline;
        }
        stats_.async_overlap_level = async_overlap_level_;
        stats_.async_h2d_active = async_h2d_active();

        finalized_ = true;
        bind_and_freeze_instance_ops();

        // v0.6.2 Step 4: Configure MoE paging-aware adaptive speculative draft length controller
        if (config_.spec_verify_max_tokens > 1U) {
            SpecAdaptiveDraftConfig scfg{};
            if (spec_adaptive_d_mode_str_ == "off") {
                scfg.mode = SpecAdaptiveDraftMode::off;
            } else if (spec_adaptive_d_mode_str_ == "on") {
                scfg.mode = SpecAdaptiveDraftMode::on;
            } else if (spec_adaptive_d_mode_str_ == "auto") {
                scfg.mode = SpecAdaptiveDraftMode::auto_select;
            } else {
                scfg.mode = parse_spec_adaptive_draft_env();
            }
            ResolvedRuntimeConfig spec_rt{};
            spec_rt.scattered = scattered_overrides_;
            scfg.policy = resolve_spec_adaptive_policy(spec_rt);
            scfg.sleep_mode = resolve_spec_sleep_mode(spec_rt);
            scfg.max_d_cap = resolve_spec_adaptive_cap_d(spec_rt);
            scfg.user_max_d = static_cast<std::uint32_t>(
                std::min<std::size_t>(config_.spec_verify_max_tokens - 1U, 15U));
            scfg.paged_layers = stats_.paged_layers;
            scfg.top_k = source_ ? source_->top_k() : 8U;
            scfg.initial_vram_residency = total_model_experts_ > 0
                ? std::min(1.0, static_cast<double>(stats_.vram_slots) / static_cast<double>(total_model_experts_))
                : 1.0;
            spec_adaptive_draft_.configure(scfg);
            const auto sas = spec_adaptive_draft_.stats();
            std::fprintf(stderr,
                         "[ppr-spec-adaptive] mode=%s policy=%s sleep=%s(enabled=%d) active=%d user_max_d=%u init_d=%u paged_layers=%zu vram_res=%.1f%%\n",
                         spec_adaptive_draft_mode_name(sas.mode),
                         spec_adaptive_draft_policy_name(sas.policy),
                         spec_sleep_mode_name(sas.sleep_mode),
                         sas.sleep_enabled ? 1 : 0,
                         sas.active ? 1 : 0,
                         sas.user_max_d, sas.initial_d, stats_.paged_layers,
                         scfg.initial_vram_residency * 100.0);
        }

        // If Elastic KV is OFF, prefill L1 VRAM directly from loaded hotspot profile now
        // (when Elastic KV is ON, attach_elastic_kv_tail() runs the combined L1+L2 prefill!).
        if (hotspot_profile_loaded_ && config_.elastic_kv.mode == ElasticKvBorrowMode::off) {
            prefill_hotspot_vram_if_configured();
        }

        std::fprintf(stderr,
                     "[ppr-hetero] env_class=%s host_hs_usable=%d reason=%s "
                     "cap_residency=%.1f%% hs_mib=%.1f "
                     "async_overlap=%s async_h2d=%s async_h2d_active=%d gate_level=%s\n",
                     env_class_name(env_class_), env_host_hs_usable_ ? 1 : 0,
                     env_policy_reason_.c_str(), stats_.capacity_residency_ratio * 100.0,
                     static_cast<double>(stats_.host_hs_bytes) / (1024.0 * 1024.0),
                     async_overlap_mode_name(async_overlap_mode_),
                     async_overlap_mode_name(async_h2d_mode_),
                     stats_.async_h2d_active ? 1 : 0,
                     async_overlap_level_name(async_overlap_level_));

        // v0.6.4/v0.6.6 Adreno 735 Layer 1 (core-0diff): Log ubatch guard status here;
        // full-model (non-expert + expert) Adreno quant risk warnings are emitted in llama_context
        // after final device placement via collect_adreno_expert_quant_risks() + format_adreno_quant_risk_warnings().
        if (has_adreno_vulkan_ && adreno_max_ubatch_limit_ > 0U) {
            std::fprintf(stderr,
                         "[ppr-adreno] Adreno Vulkan ubatch guard active: max_ubatch=%zu "
                         "(adreno_q4k_ext=%d; set PPR_ADRENO_MAX_UBATCH=0 to disable)\n",
                         adreno_max_ubatch_limit_,
                         ggml_ext::kCaps.vulkan_adreno_q4k ? 1 : 0);
        }

        for (std::size_t d = 0; d < n_devices; ++d) {
            auto & ds = devices_[d];
            if (ds.gpu_backend) {
                ds.ready_effective_free_bytes = query_effective_live_vram(
                    ggml_backend_get_device(ds.gpu_backend),
                    /*allow_approx_sysfs_fallback=*/(d == 0 && n_devices == 1)).effective_free_bytes;
            }
            std::fprintf(stderr,
                         "[ppr-hetero] init gpu[%zu] %s (%s, topo=%s, regime=%s, floor=%u%%, layers=%zu/%zu [res=%zu paged=%zu]): "
                         "api_free=%.1f MiB sysfs_free=%.1f MiB kv=%.1f MiB comp=%.1f MiB drv=%.1f MiB extra=%.1f MiB "
                         "vram=%.1f MiB (res=%.1f + paged=%.1f, %zu slots, %.1f%% residency, %zu chunks, policy=%s, cold_cpu=%d)\n",
                         d, ds.device_info.backend_name.c_str(), ds.device_info.device_name.c_str(),
                         device_topology_name(ds.device_info.topology),
                         memory_regime_name(ds.dev_stats.memory_regime),
                         ds.dev_stats.effective_paged_floor_pct,
                         ds.owned_layers.size(), n_layers, ds.resident_layers.size(), ds.paged_layers.size(),
                         static_cast<double>(init_vrams[d].api_free_bytes) / (1024.0 * 1024.0),
                         init_vrams[d].sysfs_available
                             ? static_cast<double>(init_vrams[d].sysfs_free_bytes) / (1024.0 * 1024.0)
                             : -1.0,
                         static_cast<double>(ds.dev_stats.kv_and_ssm_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(ds.dev_stats.compute_workspace_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(ds.dev_stats.driver_misc_reserve_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(ds.dev_stats.extra_vram_reserve_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(ds.dev_stats.vram_allocated_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(ds.dev_stats.resident_vram_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(ds.dev_stats.paged_vram_bytes) / (1024.0 * 1024.0),
                         ds.dev_stats.vram_slots, ds.vram_residency_ratio * 100.0,
                         ds.dev_stats.vram_chunks, vram_policy_name(ds.effective_vram_policy),
                         ds.cold_cpu_active ? 1 : 0);
        }
        std::uint64_t log_headroom_bytes = resolved_guard_.safety_headroom_bytes;
        for (const auto & ds : devices_) {
            log_headroom_bytes = std::max(log_headroom_bytes, ds.vram_budget.safety_headroom_bytes);
        }
        std::fprintf(stderr,
                     "[ppr-auto-plan] env=%s over_ram_disk_bound=%d direct_io=%s(auto_active=%d) "
                     "multi_seq_place=%d gui_vram_guard=%s(active=%d, headroom=%.0f MiB, max_pct=%.1f%%)\n",
                     env_class_name(env_class_),
                     over_ram_disk_bound_ ? 1 : 0,
                     io_direct_mode_name(direct_io_mode_),
                     auto_direct_io_active_ ? 1 : 0,
                     multi_seq_place_enabled_ ? 1 : 0,
                     desktop_vram_guard_mode_name(config_.desktop_guard),
                     resolved_guard_.guard_active ? 1 : 0,
                     static_cast<double>(log_headroom_bytes) / (1024.0 * 1024.0),
                     desktop_vram_max_pct_);

        std::fprintf(stderr,
                     "[ppr-hetero] init summary gpus=%zu model=%s shards=%zu layers=%zu (res=%zu paged=%zu, res_load=%.1f ms) E=%zu K=%zu "
                     "desktop_guard=%s(%s, headroom=%.0f MiB) "
                     "total_vram=%.1f MiB (%zu slots, %zu chunks, safe_ubatch=%zu) "
                     "host_hs=%.1f MiB (%zu slots, tiering=%d) "
                     "cold_cpu=%d(threads=%d, max_promo=%zu, hyst=%u, grace=%llu, cool=%llu, prefill_prot=%d) "
                     "staging=%.1f MiB (%zu demand + 2x%zu pf, io_threads=%zu, io_uring=%d, direct_io=%s) ggml_ext=%s\n",
                     n_devices, source_->architecture().c_str(), source_->shard_count(),
                     source_->layers(), agg_resident_layers, agg_paged_layers, stats_.resident_load_ms,
                     source_->experts(), source_->top_k(),
                     desktop_vram_guard_mode_name(guard.requested_mode),
                     probe.reason.c_str(),
                     static_cast<double>(log_headroom_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(agg_vram_alloc) / (1024.0 * 1024.0),
                     agg_vram_slots, agg_vram_chunks, stats_.safe_ubatch_limit,
                     static_cast<double>(stats_.host_hs_bytes) / (1024.0 * 1024.0),
                     stats_.host_hs_slots,
                     (cold_cpu_active_ && config_.hs_cold_warm_tiering) ? 1 : 0,
                     cold_cpu_active_ ? 1 : 0, stats_.cold_cpu_threads, config_.max_promotions_per_layer,
                     static_cast<unsigned>(config_.vram_promo_hysteresis),
                     static_cast<unsigned long long>(config_.vram_promo_grace_steps),
                     static_cast<unsigned long long>(config_.vram_evict_cooldown_steps),
                     prefill_protect_decode_hot_enabled_ ? 1 : 0,
                     static_cast<double>(staging_bytes) / (1024.0 * 1024.0),
                     demand_slots_, static_cast<std::size_t>(0), stats_.io_threads,
#ifdef __linux__
                     hetero_uring_ ? 1 : 0,
#else
                     0,
#endif
                     io_direct_mode_name(direct_io_mode_),
                     ggml_ext::profile_name());
    } catch (...) {
        cleanup();
        throw;
    }
}

HeteroExperts::~HeteroExperts() {
    if (const auto sas = spec_adaptive_draft_.stats(); sas.verify_steps > 0 || sas.sleep_skipped_steps > 0) {
        std::fprintf(stderr,
                     "[ppr-spec-adaptive] summary mode=%s policy=%s sleep=%s active=%d user_max_d=%u init_d=%u final_d=%u "
                     "d_range=[%u,%u] verify=%llu accept=%llu(%llu/%llu) shrinks=%llu grows=%llu "
                     "sleep_entries=%llu sleep_skipped=%llu sleep_probes=%llu sleep_wakes=%llu "
                     "ema_acc=%.2f ema_mpl=%.2f ema_h2d=%.1fMiB ema_nvme=%.2f\n",
                     spec_adaptive_draft_mode_name(sas.mode),
                     spec_adaptive_draft_policy_name(sas.policy),
                     spec_sleep_mode_name(sas.sleep_mode),
                     sas.active ? 1 : 0,
                     sas.user_max_d, sas.initial_d, sas.current_d,
                     sas.min_d_seen, sas.max_d_seen,
                     static_cast<unsigned long long>(sas.verify_steps),
                     static_cast<unsigned long long>(sas.accept_steps),
                     static_cast<unsigned long long>(sas.total_accepted),
                     static_cast<unsigned long long>(sas.total_drafted),
                     static_cast<unsigned long long>(sas.shrinks),
                     static_cast<unsigned long long>(sas.grows),
                     static_cast<unsigned long long>(sas.sleep_entries),
                     static_cast<unsigned long long>(sas.sleep_skipped_steps),
                     static_cast<unsigned long long>(sas.sleep_probes),
                     static_cast<unsigned long long>(sas.sleep_wakes),
                     sas.ema_accepted, sas.ema_miss_per_layer, sas.ema_h2d_mib, sas.ema_nvme_reads);
    }
    pending_dual_.active = false;
    wait_cold_nvme_wave(false);
    cold_lease_.reset();
    write_chrome_trace_if_configured();
    save_hotspot_profile_if_configured();
    if (stats_.requests > 0) {
        if (devices_.size() > 1) {
            for (std::size_t d = 0; d < devices_.size(); ++d) {
                const auto & st = devices_[d].dev_stats;
                const double hit_pct = st.requests > 0
                    ? (100.0 * static_cast<double>(st.vram_hits) / static_cast<double>(st.requests))
                    : 0.0;
                std::fprintf(stderr,
                             "[ppr-hetero] summary gpu[%zu] (%s, layers=%zu) requests=%llu vram_hits=%llu(%.1f%%) "
                             "evictions=%llu promo=%llu cold_cpu=%llu h2d_mib=%.1f copy_ms=%.2f sync_ms=%.2f\n",
                             d, st.device_name.c_str(), st.owned_layers,
                             static_cast<unsigned long long>(st.requests),
                             static_cast<unsigned long long>(st.vram_hits), hit_pct,
                             static_cast<unsigned long long>(st.vram_evictions),
                             static_cast<unsigned long long>(st.vram_promotions),
                             static_cast<unsigned long long>(st.cold_cpu_experts),
                             static_cast<double>(st.h2d_bytes) / (1024.0 * 1024.0),
                             static_cast<double>(st.copy_ns) / 1e6,
                             static_cast<double>(st.sync_wait_ns) / 1e6);
            }
        }
        std::fprintf(stderr,
                     "[ppr-hetero] summary requests=%llu vram_hits=%llu host_hs_hits=%llu "
                     "nvme_reads=%llu vram_evictions=%llu vram_promotions=%llu "
                     "promo_cool_blk=%llu promo_hyst_blk=%llu grace_ovr=%llu "
                     "hs_demote=%llu hs_promote=%llu "
                     "cold_cpu_experts=%llu cold_cpu_ms=%.2f "
                     "h2d_mib=%.1f nvme_mib=%.1f copy_ms=%.2f sync_wait_ms=%.2f "
                     "ggml_ext=%s sched_skip_splits=%llu sched_skip_nodes=%llu\n",
                     static_cast<unsigned long long>(stats_.requests),
                     static_cast<unsigned long long>(stats_.vram_hits),
                     static_cast<unsigned long long>(stats_.host_hs_hits),
                     static_cast<unsigned long long>(stats_.nvme_reads),
                     static_cast<unsigned long long>(stats_.vram_evictions),
                     static_cast<unsigned long long>(stats_.vram_promotions),
                     static_cast<unsigned long long>(stats_.vram_promo_blocked_cooldown),
                     static_cast<unsigned long long>(stats_.vram_promo_blocked_hysteresis),
                     static_cast<unsigned long long>(stats_.vram_grace_overrides),
                     static_cast<unsigned long long>(stats_.hs_demoted_to_cold),
                     static_cast<unsigned long long>(stats_.hs_promoted_to_warm),
                     static_cast<unsigned long long>(stats_.cold_cpu_experts),
                     static_cast<double>(stats_.cold_cpu_ns) / 1e6,
                     static_cast<double>(stats_.h2d_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(stats_.nvme_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(stats_.copy_ns) / 1e6,
                     static_cast<double>(stats_.sync_wait_ns) / 1e6,
                     ggml_ext::profile_name(),
                     static_cast<unsigned long long>(sched_skipped_splits_),
                     static_cast<unsigned long long>(sched_skipped_nodes_));
        if (source_ && source_->has_aos_cache()) {
            std::fprintf(stderr,
                         "[ppr-aos] summary aos_reads=%llu aos_mib=%.1f direct_io_handle=%d direct_io_reads=%llu "
                         "total_preads=%llu coalesced_reads=%llu\n",
                         static_cast<unsigned long long>(source_->aos_reads()),
                         static_cast<double>(source_->aos_bytes()) / (1024.0 * 1024.0),
                         source_->aos_direct_io_active() ? 1 : 0,
                         static_cast<unsigned long long>(source_->aos_direct_reads()),
                         static_cast<unsigned long long>(source_->pread_calls()),
                         static_cast<unsigned long long>(stats_.nvme_coalesced_reads));
        }
        if (l2_device_timing_enabled_ || stats_.elastic_l2_decode_promotes > 0 ||
            stats_.elastic_l2_decode_demotes > 0 || stats_.elastic_l2_pingpong_promotes > 0 ||
            stats_.elastic_l2_demote_skipped_cold > 0 || stats_.l1_cold_recycled > 0) {
            std::fprintf(stderr,
                         "[ppr-l2-d2d] promote_mib=%.1f demote_mib=%.1f decode_promotes=%llu (%.1f MiB, dev_ms=%.2f) "
                         "decode_demotes=%llu (%.1f MiB, dev_ms=%.2f) "
                         "pingpong=%llu demote_skip_cold=%llu l1_cold_recycled=%llu antipingpong=%d\n",
                         static_cast<double>(stats_.elastic_l2_promote_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(stats_.elastic_l2_demote_bytes) / (1024.0 * 1024.0),
                         static_cast<unsigned long long>(stats_.elastic_l2_decode_promotes),
                         static_cast<double>(stats_.elastic_l2_decode_promote_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(stats_.elastic_l2_decode_promote_dev_ns) / 1e6,
                         static_cast<unsigned long long>(stats_.elastic_l2_decode_demotes),
                         static_cast<double>(stats_.elastic_l2_decode_demote_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(stats_.elastic_l2_decode_demote_dev_ns) / 1e6,
                         static_cast<unsigned long long>(stats_.elastic_l2_pingpong_promotes),
                         static_cast<unsigned long long>(stats_.elastic_l2_demote_skipped_cold),
                         static_cast<unsigned long long>(stats_.l1_cold_recycled),
                         l1l2_antipingpong_enabled_ ? 1 : 0);
        }
        if (route_block_trace_enabled_) {
            route_block_trace_.flush_step();
            auto pct = [](std::uint64_t h, std::uint64_t t) -> double {
                return t > 0 ? (100.0 * static_cast<double>(h) / static_cast<double>(t)) : 0.0;
            };
            std::fprintf(stderr,
                         "[ppr-route-block-trace] steps=%llu "
                         "L1_full(N1=%.2f%% %llu/%llu, N2=%.2f%% %llu/%llu, N4=%.2f%% %llu/%llu, N8=%.2f%% %llu/%llu) "
                         "cond_P(L1_{i+1}|L1_i)=%.2f%% (%llu/%llu) "
                         "VRAM_L1L2_full(N1=%.2f%%, N2=%.2f%%, N4=%.2f%%, N8=%.2f%%)\n",
                         static_cast<unsigned long long>(route_block_trace_.steps_flushed),
                         pct(route_block_trace_.l1_block_hits[0], route_block_trace_.l1_block_total[0]),
                         static_cast<unsigned long long>(route_block_trace_.l1_block_hits[0]),
                         static_cast<unsigned long long>(route_block_trace_.l1_block_total[0]),
                         pct(route_block_trace_.l1_block_hits[1], route_block_trace_.l1_block_total[1]),
                         static_cast<unsigned long long>(route_block_trace_.l1_block_hits[1]),
                         static_cast<unsigned long long>(route_block_trace_.l1_block_total[1]),
                         pct(route_block_trace_.l1_block_hits[2], route_block_trace_.l1_block_total[2]),
                         static_cast<unsigned long long>(route_block_trace_.l1_block_hits[2]),
                         static_cast<unsigned long long>(route_block_trace_.l1_block_total[2]),
                         pct(route_block_trace_.l1_block_hits[3], route_block_trace_.l1_block_total[3]),
                         static_cast<unsigned long long>(route_block_trace_.l1_block_hits[3]),
                         static_cast<unsigned long long>(route_block_trace_.l1_block_total[3]),
                         pct(route_block_trace_.cond_l1_both_hit, route_block_trace_.cond_l1_prev_hit),
                         static_cast<unsigned long long>(route_block_trace_.cond_l1_both_hit),
                         static_cast<unsigned long long>(route_block_trace_.cond_l1_prev_hit),
                         pct(route_block_trace_.vram_block_hits[0], route_block_trace_.vram_block_total[0]),
                         pct(route_block_trace_.vram_block_hits[1], route_block_trace_.vram_block_total[1]),
                         pct(route_block_trace_.vram_block_hits[2], route_block_trace_.vram_block_total[2]),
                         pct(route_block_trace_.vram_block_hits[3], route_block_trace_.vram_block_total[3]));
        }
    }
    cleanup();
    if (roctx_dl_handle_) {
        dlclose(roctx_dl_handle_);
        roctx_dl_handle_ = nullptr;
    }
}

void HeteroExperts::set_batch_tokens(const HeteroBatchTokenInfo * tokens, std::size_t n_tokens) {
    batch_seq_ids_.clear();
    batch_positions_.clear();
    batch_token_ids_.clear();
    if (!tokens || n_tokens == 0) {
        return;
    }
    batch_seq_ids_.reserve(n_tokens);
    batch_positions_.reserve(n_tokens);
    batch_token_ids_.reserve(n_tokens);
    for (std::size_t i = 0; i < n_tokens; ++i) {
        batch_seq_ids_.push_back(tokens[i].seq_id);
        batch_positions_.push_back(tokens[i].pos);
        batch_token_ids_.push_back(tokens[i].token_id);
    }
    batch_first_pos_ = tokens[0].pos;
    batch_first_token_ = tokens[0].token_id;
}

void HeteroExperts::audit_post_warmup_vram_once(const char * trigger) noexcept {
    if (!finalized_ || post_warmup_vram_audited_) {
        return;
    }
    post_warmup_vram_audited_ = true;
    const char * tag = (trigger && trigger[0] != '\0') ? trigger : "post_warmup";
    for (std::size_t d = 0; d < devices_.size(); ++d) {
        const auto & ds = devices_[d];
        if (!ds.gpu_backend || ds.ready_effective_free_bytes == 0) {
            continue;
        }
        const LiveVramReading now = query_effective_live_vram(
            ggml_backend_get_device(ds.gpu_backend),
            /*allow_approx_sysfs_fallback=*/(d == 0 && devices_.size() == 1));
        if (now.total_bytes == 0) {
            continue;
        }
        const std::uint64_t planned_res = capacity_add(
            capacity_add(ds.dev_stats.compute_workspace_bytes, ds.dev_stats.driver_misc_reserve_bytes),
            ds.dev_stats.extra_vram_reserve_bytes);
        const std::uint64_t dev_hard_floor = ds.resolved_device_guard.min_free_vram_guard_bytes;
        const PostWarmupVramAuditResult aud = evaluate_post_warmup_vram_audit(
            ds.ready_effective_free_bytes,
            now.effective_free_bytes,
            planned_res,
            ds.vram_budget.safety_headroom_bytes,
            dev_hard_floor);
        if (dev_hard_floor > 0ULL && now.effective_free_bytes < dev_hard_floor) {
            default_pool_reservation_ledger().pause_pool(
                ds.mem_pool_id, "runtime_vram_watermark_below_floor");
            std::fprintf(stderr,
                         "[ppr-vram-audit] WARNING: gpu[%zu] pool=%u live_free=%.1f MiB < floor=%.1f MiB; "
                         "new reservations paused on pool %u\n",
                         d, ds.mem_pool_id,
                         static_cast<double>(now.effective_free_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(dev_hard_floor) / (1024.0 * 1024.0),
                         ds.mem_pool_id);
        }
        const std::uint64_t ready_used =
            (now.total_bytes > ds.ready_effective_free_bytes)
                ? (now.total_bytes - ds.ready_effective_free_bytes)
                : 0ULL;
        const std::uint64_t now_used =
            (now.total_bytes > now.effective_free_bytes)
                ? (now.total_bytes - now.effective_free_bytes)
                : 0ULL;
        std::fprintf(stderr,
                     "[ppr-vram-audit] gpu[%zu] trigger=%s ready_used=%.1f MiB now_used=%.1f MiB "
                     "post_ready_growth=%.1f MiB planned_res=%.1f MiB (comp=%.1f drv=%.1f extra=%.1f) "
                     "guard=%.1f MiB now_free=%.1f MiB status=%s advice_next_extra=%.1f MiB\n",
                     d, tag,
                     static_cast<double>(ready_used) / (1024.0 * 1024.0),
                     static_cast<double>(now_used) / (1024.0 * 1024.0),
                     static_cast<double>(aud.post_ready_growth_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(aud.planned_runtime_reserve_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(ds.dev_stats.compute_workspace_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(ds.dev_stats.driver_misc_reserve_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(ds.dev_stats.extra_vram_reserve_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(aud.safety_headroom_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(aud.now_free_bytes) / (1024.0 * 1024.0),
                     aud.status,
                     static_cast<double>(aud.advice_next_extra_reserve_bytes) / (1024.0 * 1024.0));
    }
}

void HeteroExperts::set_batch_phase(HeteroBatchPhase phase) noexcept {
    batch_phase_ = phase;
    if (!post_warmup_vram_audited_ && finalized_ && phase == HeteroBatchPhase::decode) {
        if (++post_warmup_decode_steps_ >= 2U) {
            audit_post_warmup_vram_once("decode_step2");
        }
    }
    if (stage_trace_enabled_) {
        phase_start_ns_ = steady_now_ns();
        cb_seen_in_step_ = false;
    }
    if (roctx_enabled_ && roctx_mark_fn_) {
        if (phase == HeteroBatchPhase::decode) {
            roctx_mark_fn_("ppr:step_decode");
        } else if (phase == HeteroBatchPhase::prefill || phase == HeteroBatchPhase::prefill_final) {
            roctx_mark_fn_("ppr:step_prefill");
        }
    }
}

void HeteroExperts::abort_pending_waves() noexcept {
    pending_dual_.active = false;
    wait_cold_nvme_wave(false);
    // Per-device synchronization before releasing pinned Host HS leases during live abort/cancel.
    // Every live GPU backend that holds pinned_hs_leases is synchronized directly on its own stream.
    for (auto & ds : devices_) {
        if (!ds.pinned_hs_leases.empty()) {
            if (ds.gpu_backend) {
                ggml_backend_synchronize(ds.gpu_backend);
            } else {
                (void) sync_all_pinned_devices();
            }
            ds.pinned_hs_leases.clear();
        }
    }
    cold_lease_.reset();
    cold_pending_layer_ = kMissing;
    cold_pending_count_ = 0;
    cold_pending_n_tokens_ = 0;
    cold_pending_top_k_ = 0;
    cold_p1_slots_.clear();
    cold_p1_ranks_.clear();
    cold_p2_slots_.clear();
    cold_p2_ranks_.clear();
    cold_p1_matrix_.clear();
    cold_p2_matrix_.clear();
    cold_p1_active_count_ = 0;
    cold_p2_active_count_ = 0;
}

void HeteroExperts::notify_p0_idle_all() noexcept {
    if (hs_warmer_active_) {
        last_p0_activity_ns_.store(steady_now_ns(), std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(hs_warmer_mutex_);
        }
        hs_warmer_cv_.notify_all();
    }
}


void HeteroExperts::stop_workers() noexcept {
    pending_dual_.active = false;
    wait_cold_nvme_wave(false);
    if (!workers_.empty()) {
        {
            std::lock_guard<std::mutex> lock(wave_mutex_);
            workers_stop_ = true;
            ++wave_gen_;
        }
        wave_cv_.notify_all();
        for (auto & t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
        workers_.clear();
    }
}

void HeteroExperts::cleanup() noexcept {
    detach_elastic_kv_tail();
    stop_hs_warmer();
    stop_workers();
    free_probe_tensors();
#ifdef __linux__
    hetero_uring_.reset();
#endif
    // Synchronize all GPU devices before releasing pinned Host HS leases and unregistering pages.
    // Never dereference ds.gpu_backend here because ~llama_context() frees backends before
    // destroying HeteroExperts.
    {
        bool any_pinned_leases = false;
        for (const auto & ds : devices_) {
            if (!ds.pinned_hs_leases.empty()) {
                any_pinned_leases = true;
                break;
            }
        }
        if (any_pinned_leases) {
            (void) sync_all_pinned_devices();
        }
    }
    for (auto & ds : devices_) {
        ds.pinned_hs_leases.clear();
    }
    cold_lease_.reset();
    cold_executor_.reset();
    wave_retain_leases_.clear();
    unregister_pinned_hs();
    host_hs_pool_.reset();
    host_hs_ledger_.reset();
    for (auto & ds : devices_) {
        for (auto & rs : ds.resident_storage) {
            for (auto & buf : rs.buffers) {
                if (buf) {
                    ggml_backend_buffer_free(buf);
                    buf = nullptr;
                }
            }
            for (auto & role_sbufs : rs.scale_buffers) {
                for (auto & sbuf : role_sbufs) {
                    if (sbuf) {
                        ggml_backend_buffer_free(sbuf);
                        sbuf = nullptr;
                    }
                }
            }
        }
        ds.resident_storage.clear();
        if (ds.resident_ctx) {
            ggml_free(ds.resident_ctx);
            ds.resident_ctx = nullptr;
        }
        for (auto & cs : ds.classes) {
            for (auto & buf : cs.buffers) {
                if (buf) {
                    ggml_backend_buffer_free(buf);
                    buf = nullptr;
                }
            }
            for (auto & role_sbufs : cs.scale_buffers) {
                for (auto & sbuf : role_sbufs) {
                    if (sbuf) {
                        ggml_backend_buffer_free(sbuf);
                        sbuf = nullptr;
                    }
                }
            }
        }
        if (ds.paged_scalar_buf) {
            ggml_backend_buffer_free(ds.paged_scalar_buf);
            ds.paged_scalar_buf = nullptr;
        }
        ds.paged_scalar_scales.clear();
        if (ds.bank_ctx) {
            ggml_free(ds.bank_ctx);
            ds.bank_ctx = nullptr;
        }
    }
    if (pinned_ctrl_buf_) {
        ggml_backend_buffer_free(pinned_ctrl_buf_);
        pinned_ctrl_buf_ = nullptr;
        pinned_ids_ptr_ = nullptr;
        pinned_ids_cap_ = 0;
        pinned_slotmap_ptrs_.clear();
    }
    if (staging_buf_) {
        ggml_backend_buffer_free(staging_buf_);
        staging_buf_ = nullptr;
        staging_base_ = nullptr;
    }
    if (slot_map_buf_) {
        ggml_backend_buffer_free(slot_map_buf_);
        slot_map_buf_ = nullptr;
    }
    if (host_ctx_) {
        ggml_free(host_ctx_);
        host_ctx_ = nullptr;
    }
}

bool HeteroExperts::supports_layer(std::size_t layer) const noexcept {
    const std::size_t phys = resolve_phys_layer(layer);
    return phys < layer_owner_.size() && source_->is_moe_layer(phys) && layer_owner_[phys] < devices_.size();
}

bool HeteroExperts::is_layer_resident(std::size_t layer) const noexcept {
    const std::size_t phys = resolve_phys_layer(layer);
    if (phys >= phys_is_resident_.size() || !source_->is_moe_layer(phys)) {
        return false;
    }
    if (!finalized_) {
        return probe_mode_ == HeteroProbeMode::resident_all;
    }
    return phys_is_resident_[phys];
}

ggml_tensor * HeteroExperts::resident_tensor(std::size_t layer, Role role) const {
    const std::size_t phys = resolve_phys_layer(layer);
    if (phys >= layer_owner_.size() || !source_->is_moe_layer(phys) || layer_owner_[phys] >= devices_.size()) {
        throw Error(Failure::out_of_range, "HeteroExperts::resident_tensor layer out of range");
    }
    const auto & ds = devices_[layer_owner_[phys]];
    if (!finalized_) {
        if (phys >= ds.probe_tensors.size()) {
            return nullptr;
        }
        return ds.probe_tensors[phys][static_cast<std::size_t>(role)];
    }
    if (!phys_is_resident_[phys] || phys >= ds.resident_storage.size()) {
        return nullptr;
    }
    return ds.resident_storage[phys].tensors[static_cast<std::size_t>(role)];
}

ggml_tensor * HeteroExperts::resident_gate_up(std::size_t layer) const {
    if (layer_layout(layer) != ExpertLayout::fused_gate_up_2role) {
        return nullptr;
    }
    return resident_tensor(layer, Role::gate);
}

ggml_tensor * HeteroExperts::resident_scale(std::size_t layer, Role role, ScaleKind kind) const {
    const std::size_t phys = resolve_phys_layer(layer);
    if (phys >= layer_owner_.size() || !source_->is_moe_layer(phys) || layer_owner_[phys] >= devices_.size()) {
        throw Error(Failure::out_of_range, "HeteroExperts::resident_scale layer out of range");
    }
    const auto & ds = devices_[layer_owner_[phys]];
    const auto r = static_cast<std::size_t>(role);
    const auto k = static_cast<std::size_t>(kind);
    if (!finalized_) {
        if (phys >= ds.probe_scales.size()) {
            return nullptr;
        }
        return ds.probe_scales[phys][r][k];
    }
    if (!phys_is_resident_[phys] || phys >= ds.resident_storage.size()) {
        return nullptr;
    }
    return ds.resident_storage[phys].scale_tensors[r][k];
}

ggml_tensor * HeteroExperts::resident_gate_up_scale(std::size_t layer, ScaleKind kind) const {
    if (layer_layout(layer) != ExpertLayout::fused_gate_up_2role) {
        return nullptr;
    }
    return resident_scale(layer, Role::gate, kind);
}

bool HeteroExperts::wants_resident_route_observation() const noexcept {
    return finalized_ && config_.route_observer != nullptr && config_.resident_route_observation;
}

void HeteroExperts::notify_route_observer_non_verify(std::size_t virt_layer,
                                                     std::size_t n_tokens,
                                                     std::size_t top_k,
                                                     const std::int32_t * ids) noexcept {
    if (!config_.route_observer || !ids || n_tokens == 0 || top_k == 0) {
        return;
    }
    const std::size_t non_verify = count_non_verify_rows(n_tokens);
    if (non_verify == 0) {
        return;
    }
    if (non_verify == n_tokens) {
        config_.route_observer(batch_first_pos_, n_tokens, virt_layer, top_k,
                               ids, nullptr, config_.route_observer_data);
        return;
    }
    observer_non_verify_ids_scratch_.clear();
    observer_non_verify_ids_scratch_.reserve(non_verify * top_k);
    std::uint64_t first_pos = batch_first_pos_;
    bool have_first_pos = false;
    for (std::size_t i = 0; i < n_tokens; ++i) {
        if (row_is_spec_verify(i)) {
            continue;
        }
        if (!have_first_pos) {
            first_pos = (i < batch_positions_.size()) ? batch_positions_[i] : (batch_first_pos_ + i);
            have_first_pos = true;
        }
        const std::int32_t * row_src = ids + i * top_k;
        observer_non_verify_ids_scratch_.insert(observer_non_verify_ids_scratch_.end(), row_src, row_src + top_k);
    }
    config_.route_observer(first_pos, non_verify, virt_layer, top_k,
                           observer_non_verify_ids_scratch_.data(), nullptr, config_.route_observer_data);
}

void HeteroExperts::observe_resident_route(std::size_t virt_layer, const ggml_tensor * ids_tensor) {
    if (!wants_resident_route_observation() || !ids_tensor) {
        return;
    }
    const std::size_t phys = resolve_phys_layer(virt_layer);
    if (phys >= source_->layers() || !source_->is_moe_layer(phys)) {
        return;
    }
    const std::size_t n_elems = static_cast<std::size_t>(ggml_nelements(ids_tensor));
    if (n_elems == 0) {
        return;
    }
    const std::size_t top_k = static_cast<std::size_t>(ids_tensor->ne[0]);
    const std::size_t n_tokens = top_k > 0 ? (n_elems / top_k) : 1;
    if (count_non_verify_rows(n_tokens) == 0) {
        return;
    }
    resident_obs_buf_.resize(n_elems);
    ggml_backend_tensor_get(ids_tensor, resident_obs_buf_.data(), 0, n_elems * sizeof(std::int32_t));
    notify_route_observer_non_verify(virt_layer, n_tokens, top_k, resident_obs_buf_.data());
}

ggml_backend_t HeteroExperts::gpu_backend_for_layer(std::size_t layer) const {
    const std::size_t phys = resolve_phys_layer(layer);
    if (phys >= layer_owner_.size() || layer_owner_[phys] >= devices_.size()) {
        throw Error(Failure::out_of_range, "HeteroExperts::gpu_backend_for_layer layer out of range");
    }
    return devices_[layer_owner_[phys]].gpu_backend;
}

std::size_t HeteroExperts::owner_device_for_layer(std::size_t layer) const {
    const std::size_t phys = resolve_phys_layer(layer);
    if (phys >= layer_owner_.size() || layer_owner_[phys] >= devices_.size()) {
        throw Error(Failure::out_of_range, "HeteroExperts::owner_device_for_layer layer out of range");
    }
    return layer_owner_[phys];
}

bool HeteroExperts::cold_cpu_enabled_for_layer(std::size_t layer) const noexcept {
    if (is_layer_resident(layer)) {
        return false;
    }
    if (!finalized_) {
        return cold_cpu_enabled();
    }
    const std::size_t phys = resolve_phys_layer(layer);
    if (phys >= layer_owner_.size() || layer_owner_[phys] >= devices_.size()) {
        return false;
    }
    return devices_[layer_owner_[phys]].cold_cpu_active;
}


ggml_tensor * HeteroExperts::slot_map(std::size_t layer) const {
    if (layer >= slot_maps_.size() || !slot_maps_[layer]) {
        throw Error(Failure::out_of_range, "HeteroExperts::slot_map layer out of range");
    }
    return slot_maps_[layer];
}

ggml_tensor * HeteroExperts::miss_slot_map(std::size_t layer) const {
    if (layer >= miss_slot_maps_.size() || !miss_slot_maps_[layer]) {
        throw Error(Failure::out_of_range, "HeteroExperts::miss_slot_map layer out of range");
    }
    return miss_slot_maps_[layer];
}

bool HeteroExperts::async_h2d_active() const noexcept {
    if constexpr (!ggml_ext::TransferBridge::has_dual_stream_async_h2d()) {
        return false;
    } else {
        if (async_overlap_mode_ == AsyncOverlapMode::off || async_h2d_mode_ == AsyncOverlapMode::off) {
            return false;
        }
        if (async_overlap_level_ != AsyncOverlapLevel::level_1_h2d_only &&
            async_overlap_level_ != AsyncOverlapLevel::level_2b_full_pipeline) {
            return false;
        }
        if (devices_.empty()) {
            return false;
        }
        for (const auto & dev : devices_) {
            if (!ggml_ext::TransferBridge::backend_supports_async_h2d(dev.gpu_backend)) {
                return false;
            }
        }
        return true;
    }
}

bool HeteroExperts::async_h2d_dual_branch_enabled() const noexcept {
    if constexpr (!ggml_ext::TransferBridge::has_dual_stream_async_h2d()) {
        return false;
    } else {
        if (async_overlap_mode_ == AsyncOverlapMode::off || async_h2d_mode_ == AsyncOverlapMode::off ||
            async_dual_branch_mode_ == AsyncOverlapMode::off) {
            return false;
        }
        if (!finalized_) {
            if (probe_mode_ != HeteroProbeMode::paged_all || all_strong_uma_) {
                return false;
            }
            for (const auto & dev : devices_) {
                if (!ggml_ext::TransferBridge::backend_supports_async_h2d(dev.gpu_backend)) {
                    return false;
                }
            }
            return !devices_.empty();
        }
        if (async_dual_branch_mode_ == AsyncOverlapMode::auto_select &&
            async_h2d_mode_ == AsyncOverlapMode::auto_select &&
            async_overlap_level_ == AsyncOverlapLevel::level_1_h2d_only) {
            // Upload-bound host-RAM expert transfers are short enough that dual-branch split/merge
            // adds net launch overhead; reserve auto dual-branch for disk-bound full pipeline unless
            // explicitly forced via async_dual_branch or async_h2d override.
            return false;
        }
        return async_h2d_active();
    }
}

bool HeteroExperts::async_h2d_dual_branch_enabled_for_layer(std::size_t layer) const noexcept {
    if (!async_h2d_dual_branch_enabled() || is_layer_resident(layer)) {
        return false;
    }
    return layer < miss_slot_maps_.size() && miss_slot_maps_[layer] != nullptr;
}

bool HeteroExperts::bind_test_device_evict_ops(std::size_t dev_idx, const MoeEvictOps & ops) noexcept {
    if (dispatch_ops_frozen_ || dev_idx >= devices_.size() || devices_[dev_idx].evict_ops_frozen) {
        return false;
    }
    devices_[dev_idx].evict_ops = ops;
    return true;
}

BoundInstanceDispatchReceipt HeteroExperts::bound_dispatch_receipt() const {
    BoundInstanceDispatchReceipt r{};
    r.populated           = finalized_;
    r.frozen              = dispatch_ops_frozen_;
    r.context_instance_id = context_instance_id_;
    r.moe_transfer_bound  = transfer_ops_.strategy_id ? transfer_ops_.strategy_id : "sync_ordinary";
    std::string primary_evict = "none";
    for (const auto & ds : devices_) {
        const std::string dev_ops_id =
            ds.evict_ops.strategy_id ? std::string(ds.evict_ops.strategy_id) : std::string("none");
        r.per_device_evict_bound.emplace_back(ds.device_index, dev_ops_id);
        if (primary_evict == "none" && dev_ops_id != "none") {
            primary_evict = dev_ops_id;
        }
    }
    r.moe_evict_bound = primary_evict;
    r.aos_receipt = aos_sidecar_receipt_;
    return r;
}

ggml_tensor * HeteroExperts::merge_miss_branch(ggml_context * ctx,
                                               ggml_tensor * hot_experts,
                                               ggml_tensor * miss_experts) const {
#if PPR_GGML_EXT_COMMON_SCHED
    // In-place merge preserves hot_experts->data when the miss branch is dynamically skipped.
    return ggml_add_inplace(ctx, hot_experts, miss_experts);
#else
    return ggml_add(ctx, hot_experts, miss_experts);
#endif
}

ggml_tensor * HeteroExperts::bank_tensor(std::size_t layer, Role role) const {
    const std::size_t phys = resolve_phys_layer(layer);
    if (phys >= layer_owner_.size() || !source_->is_moe_layer(phys) || layer_owner_[phys] >= devices_.size()) {
        throw Error(Failure::out_of_range, "HeteroExperts::bank_tensor layer out of range");
    }
    const auto & ds = devices_[layer_owner_[phys]];
    if (!finalized_) {
        if (phys >= ds.probe_tensors.size()) {
            return nullptr;
        }
        return ds.probe_tensors[phys][static_cast<std::size_t>(role)];
    }
    if (phys_is_resident_[phys]) {
        return ds.resident_storage[phys].tensors[static_cast<std::size_t>(role)];
    }
    const std::size_t cid = ds.pool_plan.layers[phys].class_id;
    return ds.classes[cid].banks[static_cast<std::size_t>(role)];
}

ExpertLayout HeteroExperts::layer_layout(std::size_t layer) const {
    const std::size_t phys = resolve_phys_layer(layer);
    if (phys >= source_->layers()) {
        return ExpertLayout::none;
    }
    return source_->layer_layout(phys);
}

ggml_tensor * HeteroExperts::bank_gate_up(std::size_t layer) const {
    if (layer_layout(layer) != ExpertLayout::fused_gate_up_2role) {
        return nullptr;
    }
    return bank_tensor(layer, Role::gate);
}

ggml_tensor * HeteroExperts::bank_scale(std::size_t layer, Role role, ScaleKind kind) const {
    const std::size_t phys = resolve_phys_layer(layer);
    if (phys >= layer_owner_.size() || !source_->is_moe_layer(phys) || layer_owner_[phys] >= devices_.size()) {
        throw Error(Failure::out_of_range, "HeteroExperts::bank_scale layer out of range");
    }
    const auto & ds = devices_[layer_owner_[phys]];
    const auto r = static_cast<std::size_t>(role);
    const auto k = static_cast<std::size_t>(kind);
    if (!finalized_) {
        if (phys >= ds.probe_scales.size()) {
            return nullptr;
        }
        return ds.probe_scales[phys][r][k];
    }
    if (phys_is_resident_[phys]) {
        return ds.resident_storage[phys].scale_tensors[r][k];
    }
    if (phys < ds.paged_scalar_scales.size() && ds.paged_scalar_scales[phys][r][k] != nullptr) {
        return ds.paged_scalar_scales[phys][r][k];
    }
    const std::size_t cid = ds.pool_plan.layers[phys].class_id;
    return ds.classes[cid].scale_banks[r][k];
}

ggml_tensor * HeteroExperts::bank_gate_up_scale(std::size_t layer, ScaleKind kind) const {
    if (layer_layout(layer) != ExpertLayout::fused_gate_up_2role) {
        return nullptr;
    }
    return bank_scale(layer, Role::gate, kind);
}


} // namespace ppr
