// HeteroExperts Host HS, pinned HS registration, HS warmer and Wave I/O workers.
#include "llama_hetero_internal.hpp"

namespace ppr {
using namespace hetero_detail;

bool HeteroExperts::sync_all_pinned_devices() noexcept {
    if (!pinned_hs_sync_fn_ || !pinned_hs_get_dev_fn_ ||
        !pinned_hs_set_dev_fn_ || !pinned_hs_get_dev_count_fn_) {
        return false;
    }
    int orig_dev = -1;
    const bool have_orig = (pinned_hs_get_dev_fn_(&orig_dev) == 0 && orig_dev >= 0);
    int dev_count = 0;
    if (pinned_hs_get_dev_count_fn_(&dev_count) != 0 || dev_count <= 0) {
        return pinned_hs_sync_fn_() == 0;
    }
    bool all_ok = true;
    for (int d = 0; d < dev_count; ++d) {
        if (pinned_hs_set_dev_fn_(d) != 0) {
            all_ok = false;
            continue;
        }
        if (pinned_hs_sync_fn_() != 0) {
            all_ok = false;
        }
    }
    if (have_orig) {
        (void) pinned_hs_set_dev_fn_(orig_dev);
    }
    if (!all_ok && pinned_hs_get_last_err_fn_) {
        (void) pinned_hs_get_last_err_fn_();
    }
    return all_ok;
}

void HeteroExperts::register_pinned_hs(std::optional<std::uint64_t> mem_avail_opt) noexcept {
    try {
        pinned_hs_spans_.clear();
        pinned_hs_class_ranges_.clear();
        stats_.pinned_hs_bytes = 0;
        stats_.pinned_hs_register_ms = 0.0;
        if (!host_hs_pool_ || devices_.empty() || stats_.host_hs_bytes == 0) {
            return;
        }
        if (pinned_hs_cap_bytes_.has_value() && *pinned_hs_cap_bytes_ == 0) {
            return;
        }
        // Auto pinned Host HS registration is strictly restricted to Type C discrete GPUs;
        // Type A, Type B, and strong UMA never auto-pin.
        if (!pinned_hs_explicit_ && (all_strong_uma_ || env_class_ != EnvClass::type_c)) {
            return;
        }
        if (!pinned_hs_cap_bytes_.has_value() && (all_strong_uma_ || env_class_ != EnvClass::type_c)) {
            return;
        }

        const std::string & bname = devices_[0].device_info.backend_name;
        const bool is_hip = ascii_contains_icase(bname, "rocm") || ascii_contains_icase(bname, "hip");
        const bool is_cuda = !is_hip && ascii_contains_icase(bname, "cuda");
        if (!is_hip && !is_cuda) {
            return;
        }

        auto try_resolve = [&](const char * const * libs, std::size_t n_libs,
                               const char * reg_sym, const char * unreg_sym,
                               const char * sync_sym, const char * get_dev_sym,
                               const char * set_dev_sym, const char * get_cnt_sym,
                               const char * get_err_sym) -> bool {
            auto load_from = [&](void * handle) -> bool {
                void * rfn = dlsym(handle, reg_sym);
                void * ufn = dlsym(handle, unreg_sym);
                void * sfn = dlsym(handle, sync_sym);
                void * gdfn = dlsym(handle, get_dev_sym);
                void * sdfn = dlsym(handle, set_dev_sym);
                void * gcfn = dlsym(handle, get_cnt_sym);
                void * efn = dlsym(handle, get_err_sym);
                // Require complete multi-GPU synchronization & error-clearing symbols (fail-closed).
                if (rfn && ufn && sfn && gdfn && sdfn && gcfn && efn) {
                    pinned_hs_reg_fn_ = reinterpret_cast<int (*)(void *, std::size_t, unsigned int)>(rfn);
                    pinned_hs_unreg_fn_ = reinterpret_cast<int (*)(void *)>(ufn);
                    pinned_hs_sync_fn_ = reinterpret_cast<int (*)()>(sfn);
                    pinned_hs_get_dev_fn_ = reinterpret_cast<int (*)(int *)>(gdfn);
                    pinned_hs_set_dev_fn_ = reinterpret_cast<int (*)(int)>(sdfn);
                    pinned_hs_get_dev_count_fn_ = reinterpret_cast<int (*)(int *)>(gcfn);
                    pinned_hs_get_last_err_fn_ = reinterpret_cast<int (*)()>(efn);
                    return true;
                }
                return false;
            };
            if (load_from(RTLD_DEFAULT)) {
                return true;
            }
            for (std::size_t i = 0; i < n_libs; ++i) {
                void * h = dlopen(libs[i], RTLD_NOLOAD | RTLD_LAZY);
                if (!h) {
                    continue;
                }
                if (load_from(h)) {
                    pinned_hs_dl_handle_ = h;
                    return true;
                }
                dlclose(h);
            }
            return false;
        };

        static constexpr const char * kHipLibs[] = {
            "libamdhip64.so", "libamdhip64.so.6", "libamdhip64.so.7", "libamdhip64.so.5",
        };
        static constexpr const char * kCudaLibs[] = {
            "libcudart.so", "libcudart.so.12", "libcudart.so.13", "libcudart.so.11.0",
        };
        const bool resolved = is_hip
            ? try_resolve(kHipLibs, sizeof(kHipLibs) / sizeof(kHipLibs[0]),
                          "hipHostRegister", "hipHostUnregister", "hipDeviceSynchronize",
                          "hipGetDevice", "hipSetDevice", "hipGetDeviceCount", "hipGetLastError")
            : try_resolve(kCudaLibs, sizeof(kCudaLibs) / sizeof(kCudaLibs[0]),
                          "cudaHostRegister", "cudaHostUnregister", "cudaDeviceSynchronize",
                          "cudaGetDevice", "cudaSetDevice", "cudaGetDeviceCount", "cudaGetLastError");
        if (!resolved || !pinned_hs_reg_fn_ || !pinned_hs_unreg_fn_ || !pinned_hs_sync_fn_) {
            return;
        }

        // Preserve optional semantics: unknown host memory disables auto pinning conservatively;
        // known 0-byte available memory clamps pinned cap strictly to 0.
        if (!mem_avail_opt.has_value() && !pinned_hs_cap_bytes_.has_value()) {
            return;
        }
        const std::uint64_t floor_bytes = resolved_guard_.guard_active
            ? (12ULL << 30)
            : (4ULL << 30);
        const std::uint64_t avail_above_floor =
            (mem_avail_opt.has_value() && *mem_avail_opt > floor_bytes)
                ? (*mem_avail_opt - floor_bytes)
                : 0ULL;
        std::uint64_t target_cap = 0;
        if (pinned_hs_cap_bytes_.has_value()) {
            target_cap = std::min<std::uint64_t>(*pinned_hs_cap_bytes_, stats_.host_hs_bytes);
            if (mem_avail_opt.has_value()) {
                target_cap = std::min<std::uint64_t>(target_cap, avail_above_floor);
            }
        } else {
            target_cap = std::min<std::uint64_t>(
                stats_.host_hs_bytes,
                std::min<std::uint64_t>((avail_above_floor * 2ULL) / 3ULL, 44ULL << 30));
        }
        if (target_cap == 0) {
            return;
        }

        const std::size_t host_page = runtime_host_page_size();
        const std::uint64_t t0_ns = steady_now_ns();
        const auto spans = host_hs_pool_->storage_spans();
        const auto & hs_plan = host_hs_pool_->plan();
        pinned_hs_class_ranges_.assign(hs_plan.classes.size(), {});
        const unsigned int reg_flags = (devices_.size() > 1) ? 1U : 0U;

        std::uint64_t remaining = target_cap;
        std::uint64_t registered_bytes = 0;
        std::size_t bands_ok = 0;
        bool stopped_on_err = false;

        for (const auto & sp : spans) {
            if (stopped_on_err || sp.class_id >= hs_plan.classes.size()) {
                break;
            }
            const auto & cp = hs_plan.classes[sp.class_id];
            if (cp.slots == 0 || cp.stride == 0 || remaining < cp.stride) {
                continue;
            }
            auto * base = static_cast<unsigned char *>(sp.data);
            if (!base) {
                continue;
            }
            const std::size_t max_slots = std::min<std::size_t>(
                cp.slots, static_cast<std::size_t>(remaining / cp.stride));
            if (max_slots == 0) {
                continue;
            }
            std::size_t band_slots = std::max<std::size_t>(1, (256ULL << 20) / cp.stride);
            // Align band_slots to LCM of per-role host-page slot steps so every normal band
            // boundary lands on both an exact slot boundary AND an exact host_page boundary,
            // preventing any expert tensor from straddling two hipHostRegister/cudaHostRegister bands.
            std::size_t align_slots = 1;
            bool align_ok = true;
            for (std::size_t r = 0; r < 3; ++r) {
                const std::size_t rb = cp.key.role_bytes[r];
                if (rb == 0) continue;
                const std::size_t g = std::gcd(rb, host_page);
                const std::size_t step = host_page / (g > 0 ? g : 1);
                const std::size_t g_al = std::gcd(align_slots, step);
                const std::size_t mul = step / (g_al > 0 ? g_al : 1);
                if (mul > band_slots / align_slots) {
                    align_ok = false;
                    break;
                }
                align_slots *= mul;
            }
            if (align_ok && align_slots > 1 && align_slots <= band_slots) {
                band_slots = (band_slots / align_slots) * align_slots;
            }

            std::array<std::size_t, 3> role_cursor{};
            std::array<std::size_t, 3> role_end_limit{};
            // Pre-reserve pinned_hs_spans_ and per-role band vectors so push_back after
            // successful driver registration cannot throw.
            const std::size_t est_bands = (max_slots + band_slots - 1) / band_slots;
            for (std::size_t r = 0; r < 3; ++r) {
                if (cp.key.role_bytes[r] == 0) continue;
                role_cursor[r] = cp.role_offsets[r];
                role_end_limit[r] = std::min<std::size_t>(
                    sp.bytes,
                    cp.role_offsets[r] + align_up_sz(cp.slots * cp.key.role_bytes[r], host_page));
                pinned_hs_class_ranges_[sp.class_id][r].clear();
                pinned_hs_class_ranges_[sp.class_id][r].reserve(est_bands);
            }
            pinned_hs_spans_.reserve(pinned_hs_spans_.size() + est_bands * 3);

            for (std::size_t s0 = 0; s0 < max_slots && !stopped_on_err; s0 += band_slots) {
                std::size_t s1 = std::min<std::size_t>(max_slots, s0 + band_slots);
                // Account for page-rounded 3-role total BEFORE registering so registered_bytes <= target_cap strictly.
                auto compute_rounded_band = [&](std::size_t end_slot,
                                                std::array<std::size_t, 3> & out_next) -> std::uint64_t {
                    out_next = role_cursor;
                    std::uint64_t total = 0;
                    for (std::size_t r = 0; r < 3; ++r) {
                        if (cp.key.role_bytes[r] == 0) continue;
                        const std::size_t want_end = cp.role_offsets[r] + end_slot * cp.key.role_bytes[r];
                        const std::size_t reg_end = std::min<std::size_t>(
                            role_end_limit[r], align_up_sz(want_end, host_page));
                        if (reg_end > role_cursor[r]) {
                            total += static_cast<std::uint64_t>(reg_end - role_cursor[r]);
                            out_next[r] = reg_end;
                        }
                    }
                    return total;
                };
                std::array<std::size_t, 3> planned_next{};
                std::uint64_t planned_bytes = compute_rounded_band(s1, planned_next);
                while (planned_bytes > remaining && s1 > s0) {
                    --s1;
                    planned_bytes = compute_rounded_band(s1, planned_next);
                }
                if (s1 <= s0 || planned_bytes == 0 || planned_bytes > remaining) {
                    break;
                }

                std::array<PinnedHsSpan, 3> band_spans{};
                std::array<std::pair<std::size_t, PinnedHsRoleRange>, 3> band_role_ranges{};
                std::size_t band_span_cnt = 0;
                bool band_ok = true;

                // Clear any stale runtime error only if needed; check after reg failure so CUDA
                // thread-local last error is never left dirty for subsequent ggml-cuda ops.
                for (std::size_t r = 0; r < 3; ++r) {
                    if (cp.key.role_bytes[r] == 0) continue;
                    const std::size_t reg_end = planned_next[r];
                    if (reg_end <= role_cursor[r]) {
                        continue;
                    }
                    const std::size_t chunk_len = reg_end - role_cursor[r];
                    void * chunk_ptr = base + role_cursor[r];
                    const int rc = pinned_hs_reg_fn_(chunk_ptr, chunk_len, reg_flags);
                    if (rc != 0) {
                        if (pinned_hs_get_last_err_fn_) {
                            (void) pinned_hs_get_last_err_fn_();
                        }
                        band_ok = false;
                        break;
                    }
                    const auto * cbeg = static_cast<const unsigned char *>(chunk_ptr);
                    band_role_ranges[band_span_cnt] = {r, PinnedHsRoleRange{cbeg, cbeg + chunk_len}};
                    band_spans[band_span_cnt++] = PinnedHsSpan{chunk_ptr, chunk_len};
                }

                if (!band_ok) {
                    for (std::size_t bi = band_span_cnt; bi > 0; --bi) {
                        const int urc = pinned_hs_unreg_fn_(band_spans[bi - 1].ptr);
                        if (urc != 0 && pinned_hs_get_last_err_fn_) {
                            (void) pinned_hs_get_last_err_fn_();
                        }
                    }
                    stopped_on_err = true;
                    break;
                }
                for (std::size_t bi = 0; bi < band_span_cnt; ++bi) {
                    pinned_hs_spans_.push_back(band_spans[bi]);
                    const std::size_t r = band_role_ranges[bi].first;
                    pinned_hs_class_ranges_[sp.class_id][r].push_back(band_role_ranges[bi].second);
                }
                role_cursor = planned_next;
                registered_bytes += planned_bytes;
                remaining = remaining > planned_bytes ? (remaining - planned_bytes) : 0ULL;
                ++bands_ok;
            }
        }

        const std::uint64_t t1_ns = steady_now_ns();
        stats_.pinned_hs_bytes = registered_bytes;
        stats_.pinned_hs_register_ms =
            (t1_ns >= t0_ns) ? (static_cast<double>(t1_ns - t0_ns) / 1.0e6) : 0.0;
        if (registered_bytes > 0) {
            std::fprintf(stderr,
                         "[ppr-hetero] pinned_hs registered=%.1f MiB / %.1f MiB (%.1f ms, bands=%zu%s)\n",
                         static_cast<double>(registered_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(stats_.host_hs_bytes) / (1024.0 * 1024.0),
                         stats_.pinned_hs_register_ms,
                         bands_ok,
                         stopped_on_err ? ", capped_by_driver" : "");
        }
    } catch (...) {
        unregister_pinned_hs();
        stats_.pinned_hs_bytes = 0;
        stats_.pinned_hs_register_ms = 0.0;
    }
}

void HeteroExperts::unregister_pinned_hs() noexcept {
    if (!pinned_hs_spans_.empty()) {
        (void) sync_all_pinned_devices();
    }
    if (pinned_hs_unreg_fn_) {
        for (auto it = pinned_hs_spans_.rbegin(); it != pinned_hs_spans_.rend(); ++it) {
            if (it->ptr) {
                const int urc = pinned_hs_unreg_fn_(it->ptr);
                if (urc != 0) {
                    std::fprintf(stderr, "[ppr-hetero] warning: HostUnregister(%p) returned %d\n",
                                 it->ptr, urc);
                    if (pinned_hs_get_last_err_fn_) {
                        (void) pinned_hs_get_last_err_fn_();
                    }
                }
            }
        }
    }
    pinned_hs_spans_.clear();
    pinned_hs_class_ranges_.clear();
    pinned_hs_reg_fn_ = nullptr;
    pinned_hs_unreg_fn_ = nullptr;
    pinned_hs_sync_fn_ = nullptr;
    pinned_hs_get_dev_fn_ = nullptr;
    pinned_hs_set_dev_fn_ = nullptr;
    pinned_hs_get_dev_count_fn_ = nullptr;
    pinned_hs_get_last_err_fn_ = nullptr;
    if (pinned_hs_dl_handle_) {
        dlclose(pinned_hs_dl_handle_);
        pinned_hs_dl_handle_ = nullptr;
    }
}

void HeteroExperts::start_hs_warmer(std::uint64_t paged_expert_bytes) {
    if (hs_warmer_mode_ == HeteroHsWarmerMode::off || !host_hs_pool_ || all_strong_uma_) {
        return;
    }
    std::size_t paged_layers_cnt = 0;
    for (std::size_t il = 0; il < source_->layers(); ++il) {
        if (source_->is_moe_layer(il) && !phys_is_resident_[il] && host_hs_pool_->supports_layer(il)) {
            ++paged_layers_cnt;
        }
    }
    if (paged_layers_cnt == 0) {
        return;
    }
    if (hs_warmer_mode_ == HeteroHsWarmerMode::auto_select) {
        if (env_class_ != EnvClass::type_c) {
            return;
        }
        // Auto-enable only when Host HS can hold at least ~50% of paged experts
        // (avoids unnecessary background I/O under severely constrained host RAM).
        if (paged_expert_bytes > 0 && stats_.host_hs_bytes < (paged_expert_bytes / 2ULL)) {
            return;
        }
    }

    hs_warmer_stop_.store(false, std::memory_order_release);
    hs_warmer_completed_.store(false, std::memory_order_release);
    hs_warmer_experts_.store(0, std::memory_order_relaxed);
    hs_warmer_bytes_.store(0, std::memory_order_relaxed);
    hs_warmer_yields_.store(0, std::memory_order_relaxed);
    hs_warmer_ns_.store(0, std::memory_order_relaxed);
    hs_warmer_active_ = true;
    stats_.hs_warmer_active = true;

    const char * mode_str =
        hs_warmer_mode_ == HeteroHsWarmerMode::sync ? "sync"
        : (hs_warmer_mode_ == HeteroHsWarmerMode::on ? "on" : "auto");
    std::fprintf(stderr,
                 "[ppr-hetero] hs_warmer mode=%s active=1 paged_layers=%zu hs=%.1f MiB paged=%.1f MiB\n",
                 mode_str,
                 paged_layers_cnt,
                 static_cast<double>(stats_.host_hs_bytes) / (1024.0 * 1024.0),
                 static_cast<double>(paged_expert_bytes) / (1024.0 * 1024.0));

    // Always run warmer on a dedicated thread so IOPRIO_CLASS_IDLE never mutates the caller thread;
    // in sync mode join immediately before returning.
    hs_warmer_thread_ = std::thread([this]() { hs_warmer_loop(); });
    if (hs_warmer_mode_ == HeteroHsWarmerMode::sync) {
        hs_warmer_thread_.join();
    }
}

void HeteroExperts::hs_warmer_loop() noexcept {
    const std::uint64_t t0_ns = steady_now_ns();
    try {
#ifdef __linux__
#if defined(SYS_ioprio_set)
        // Best-effort OS IOPRIO_CLASS_IDLE (class 3, level 0) on this dedicated warmer thread.
        (void) ::syscall(SYS_ioprio_set, 1 /* IOPRIO_WHO_PROCESS */, 0 /* current thread */,
                         (3 << 13) | 0);
#endif
#endif
        const bool use_direct = use_direct_io_for_phase(HeteroBatchPhase::prefill);
        const bool shared_policy = (host_hs_pool_->plan().policy == CsPolicy::shared);
        const bool idle_gated = (hs_warmer_mode_ != HeteroHsWarmerMode::sync);
        constexpr std::uint64_t kIdleQuietNs = 250ULL * 1000ULL * 1000ULL; // 250 ms true-idle window
        std::vector<bool> class_exhausted(host_hs_pool_->plan().classes.size(), false);
        std::vector<unsigned char> scratch;
        std::vector<SlotPool::PrefetchLease> leases;

        auto wait_until_idle = [&]() -> bool {
            if (!idle_gated) {
                return !hs_warmer_stop_.load(std::memory_order_acquire);
            }
            bool counted_yield = false;
            while (!hs_warmer_stop_.load(std::memory_order_acquire)) {
                const bool p0_busy = p0_active_io_.load(std::memory_order_acquire) > 0;
                const std::uint64_t last_act = last_p0_activity_ns_.load(std::memory_order_acquire);
                const std::uint64_t now = steady_now_ns();
                const bool recently_active = (last_act > 0 && now >= last_act && (now - last_act) < kIdleQuietNs);
                if (!p0_busy && !recently_active) {
                    return true;
                }
                if (!counted_yield) {
                    hs_warmer_yields_.fetch_add(1, std::memory_order_relaxed);
                    counted_yield = true;
                }
                std::unique_lock<std::mutex> lk(hs_warmer_mutex_);
                hs_warmer_cv_.wait_for(lk, std::chrono::milliseconds(50), [this]() {
                    return hs_warmer_stop_.load(std::memory_order_acquire);
                });
            }
            return false;
        };
        const std::size_t n_layers = source_->layers();
        const auto & hs_layers = host_hs_pool_->plan().layers;

        // v0.6.2 Step 1: Pass A — If a valid hotspot profile was loaded, warm top-ranked
        // hotspot experts across ALL paged layers in round-robin waves (4 experts/layer/wave)
        // BEFORE sequential fill so even early-starting requests hit hot experts in Host HS!
        if (hotspot_profile_loaded_ && !hotspot_profile_.layers.empty()) {
            std::vector<std::size_t> layer_pos(n_layers, 0U);
            constexpr std::size_t kWavePerLayer = 4U;
            bool any_progress = true;
            while (any_progress && !hs_warmer_stop_.load(std::memory_order_acquire)) {
                any_progress = false;
                for (std::size_t il = 0; il < n_layers; ++il) {
                    if (hs_warmer_stop_.load(std::memory_order_acquire)) {
                        break;
                    }
                    if (!source_->is_moe_layer(il) || phys_is_resident_[il] ||
                        !host_hs_pool_->supports_layer(il) ||
                        il >= hotspot_profile_.layers.size()) {
                        continue;
                    }
                    const auto & hvec = hotspot_profile_.layers[il];
                    if (layer_pos[il] >= hvec.size()) {
                        continue;
                    }
                    const std::size_t cid = (il < hs_layers.size()) ? hs_layers[il].class_id : SIZE_MAX;
                    if (shared_policy && cid < class_exhausted.size() && class_exhausted[cid]) {
                        layer_pos[il] = hvec.size();
                        continue;
                    }
                    if (!host_hs_pool_->has_free_slot_for_layer(il)) {
                        if (shared_policy && cid < class_exhausted.size()) {
                            class_exhausted[cid] = true;
                        }
                        layer_pos[il] = hvec.size();
                        continue;
                    }
                    if (!wait_until_idle()) {
                        break;
                    }
                    std::size_t layer_stride = 0;
                    for (const auto role : roles) {
                        if (!source_->has_role(il, role)) continue;
                        layer_stride += source_->block(il, 0, role).bytes;
                    }
                    if (layer_stride == 0) {
                        layer_pos[il] = hvec.size();
                        continue;
                    }
                    const std::size_t take_end = std::min(hvec.size(), layer_pos[il] + kWavePerLayer);
                    std::size_t done_cnt = 0;
                    for (; layer_pos[il] < take_end; ++layer_pos[il]) {
                        if (hs_warmer_stop_.load(std::memory_order_acquire)) {
                            break;
                        }
                        const std::size_t e = static_cast<std::size_t>(hvec[layer_pos[il]].expert_id);
                        auto lease = host_hs_pool_->acquire_free_warm_slot(il, e);
                        if (!lease.valid()) {
                            if (!host_hs_pool_->has_free_slot_for_layer(il)) {
                                if (shared_policy && cid < class_exhausted.size()) {
                                    class_exhausted[cid] = true;
                                }
                                layer_pos[il] = hvec.size();
                                break;
                            }
                            continue;
                        }
                        bool aborted = false;
                        if (source_->has_aos_expert(il, e)) {
                            if (hs_warmer_stop_.load(std::memory_order_acquire)) {
                                aborted = true;
                            } else {
                                std::uint64_t aos_bytes_read = 0;
                                const auto & dptrs = lease.dest_ptrs();
                                (void) source_->read_aos_expert(
                                    il, e, dptrs[0], dptrs[1], dptrs[2],
                                    /*use_direct=*/use_direct, aos_bytes_read);
                            }
                        } else {
                            for (std::size_t r = 0; r < 3; ++r) {
                                if (!source_->has_role(il, roles[r])) continue;
                                if (hs_warmer_stop_.load(std::memory_order_acquire)) {
                                    aborted = true;
                                    break;
                                }
                                const std::size_t rbytes = source_->block(il, e, roles[r]).bytes;
                                (void) source_->read_contiguous(
                                    il, e, 1, roles[r], lease.dest_ptrs()[r], rbytes,
                                    /*verify_block_identity=*/true, /*use_direct=*/use_direct);
                            }
                        }
                        if (aborted) {
                            lease.rollback();
                            break;
                        }
                        lease.commit(0);
                        ++done_cnt;
                        any_progress = true;
                    }
                    if (done_cnt > 0) {
                        hs_warmer_experts_.fetch_add(done_cnt, std::memory_order_relaxed);
                        hs_warmer_bytes_.fetch_add(done_cnt * layer_stride, std::memory_order_relaxed);
                    }
                }
            }
        }

        // Pass B: Normal sequential remainder warming for any remaining free Host HS slots.
        for (std::size_t il = 0; il < n_layers; ++il) {
            if (hs_warmer_stop_.load(std::memory_order_acquire)) {
                break;
            }
            if (!source_->is_moe_layer(il) || phys_is_resident_[il] || !host_hs_pool_->supports_layer(il)) {
                continue;
            }
            const std::size_t cid = (il < hs_layers.size()) ? hs_layers[il].class_id : SIZE_MAX;
            if (shared_policy && cid < class_exhausted.size() && class_exhausted[cid]) {
                continue;
            }
            if (!host_hs_pool_->has_free_slot_for_layer(il)) {
                if (shared_policy && cid < class_exhausted.size()) {
                    class_exhausted[cid] = true;
                }
                continue;
            }

            std::size_t max_role_bytes = 0;
            std::size_t layer_stride = 0;
            for (const auto role : roles) {
                if (!source_->has_role(il, role)) continue;
                const std::size_t rb = source_->block(il, 0, role).bytes;
                max_role_bytes = std::max(max_role_bytes, rb);
                layer_stride += rb;
            }
            if (max_role_bytes == 0 || layer_stride == 0) {
                continue;
            }
            const std::size_t n_experts = source_->layer_experts(il);
            const std::size_t chunk_exps = std::clamp<std::size_t>(
                (2ULL << 20) / max_role_bytes, 1u, 16u);

            for (std::size_t e0 = 0; e0 < n_experts; e0 += chunk_exps) {
                if (!wait_until_idle()) {
                    break;
                }

                const std::size_t e_end = std::min<std::size_t>(n_experts, e0 + chunk_exps);
                leases.clear();
                leases.reserve(e_end - e0);
                bool layer_class_full = false;
                for (std::size_t e = e0; e < e_end; ++e) {
                    auto lease = host_hs_pool_->acquire_free_warm_slot(il, e);
                    if (lease.valid()) {
                        leases.push_back(std::move(lease));
                    } else if (!host_hs_pool_->has_free_slot_for_layer(il)) {
                        if (shared_policy && cid < class_exhausted.size()) {
                            class_exhausted[cid] = true;
                        }
                        layer_class_full = true;
                        break;
                    }
                }
                if (leases.empty()) {
                    if (layer_class_full) {
                        break;
                    }
                    continue;
                }

                const std::size_t min_e = leases.front().expert();
                const std::size_t max_e = leases.back().expert();
                const std::size_t span = max_e - min_e + 1;
                bool aborted = false;

                bool all_aos = !leases.empty();
                for (const auto & ls : leases) {
                    if (!source_->has_aos_expert(il, ls.expert())) {
                        all_aos = false;
                        break;
                    }
                }
                if (all_aos) {
                    for (auto & ls : leases) {
                        if (hs_warmer_stop_.load(std::memory_order_acquire)) {
                            aborted = true;
                            break;
                        }
                        std::uint64_t aos_bytes_read = 0;
                        const auto & dptrs = ls.dest_ptrs();
                        (void) source_->read_aos_expert(
                            il, ls.expert(), dptrs[0], dptrs[1], dptrs[2],
                            /*use_direct=*/use_direct, aos_bytes_read);
                    }
                } else {
                    for (std::size_t r = 0; r < 3; ++r) {
                        if (!source_->has_role(il, roles[r])) continue;
                        if (hs_warmer_stop_.load(std::memory_order_acquire)) {
                            aborted = true;
                            break;
                        }
                        const std::size_t rbytes = source_->block(il, min_e, roles[r]).bytes;
                        if (span == 1 && leases.size() == 1) {
                            (void) source_->read_contiguous(
                                il, min_e, 1, roles[r], leases[0].dest_ptrs()[r], rbytes,
                                /*verify_block_identity=*/true, /*use_direct=*/use_direct);
                        } else {
                            const std::size_t need = span * rbytes;
                            if (scratch.size() < need) {
                                scratch.resize(need);
                            }
                            (void) source_->read_contiguous(
                                il, min_e, span, roles[r], scratch.data(), need,
                                /*verify_block_identity=*/true, /*use_direct=*/use_direct);
                            for (auto & ls : leases) {
                                const std::size_t rel = ls.expert() - min_e;
                                std::memcpy(ls.dest_ptrs()[r], scratch.data() + rel * rbytes, rbytes);
                            }
                        }
                    }
                }

                if (aborted) {
                    for (auto & ls : leases) {
                        ls.rollback();
                    }
                    leases.clear();
                    break;
                }
                const std::size_t done_cnt = leases.size();
                for (auto & ls : leases) {
                    ls.commit(0);
                }
                leases.clear();
                hs_warmer_experts_.fetch_add(done_cnt, std::memory_order_relaxed);
                hs_warmer_bytes_.fetch_add(done_cnt * layer_stride, std::memory_order_relaxed);
            }
        }
        if (!hs_warmer_stop_.load(std::memory_order_acquire)) {
            hs_warmer_completed_.store(true, std::memory_order_release);
        }
    } catch (...) {
        // Best-effort P2 background warmer: any active leases are rolled back by RAII on unwind
        // without poisoning P0 inference state.
    }
    const std::uint64_t t1_ns = steady_now_ns();
    hs_warmer_ns_.store((t1_ns >= t0_ns) ? (t1_ns - t0_ns) : 0ULL, std::memory_order_release);
}

void HeteroExperts::stop_hs_warmer() noexcept {
    hs_warmer_stop_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(hs_warmer_mutex_);
    }
    hs_warmer_cv_.notify_all();
    if (hs_warmer_thread_.joinable()) {
        hs_warmer_thread_.join();
    }
}


bool HeteroExperts::use_direct_io_for_phase(HeteroBatchPhase phase) const noexcept {
    if (!source_->has_direct_io() && !source_->aos_direct_io_active()) {
        return false;
    }
    switch (direct_io_mode_) {
        case IoDirectMode::off:
            return false;
        case IoDirectMode::all:
            return true;
        case IoDirectMode::auto_select:
            return auto_direct_io_active_;
        case IoDirectMode::prefill_only:
            return phase == HeteroBatchPhase::prefill ||
                   phase == HeteroBatchPhase::prefill_final;
    }
    return false;
}

void HeteroExperts::record_phase_io(HeteroBatchPhase phase, bool is_direct,
                                    std::uint64_t reqs, std::uint64_t bytes) const noexcept {
    if (phase == HeteroBatchPhase::prefill || phase == HeteroBatchPhase::prefill_final) {
        if (is_direct) {
            prefill_direct_reads_.fetch_add(reqs, std::memory_order_relaxed);
            prefill_direct_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        } else {
            prefill_buffered_reads_.fetch_add(reqs, std::memory_order_relaxed);
            prefill_buffered_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        }
    } else if (phase == HeteroBatchPhase::decode) {
        if (is_direct) {
            decode_direct_reads_.fetch_add(reqs, std::memory_order_relaxed);
            decode_direct_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        } else {
            decode_buffered_reads_.fetch_add(reqs, std::memory_order_relaxed);
            decode_buffered_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        }
    } else {
        if (is_direct) {
            other_direct_reads_.fetch_add(reqs, std::memory_order_relaxed);
            other_direct_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        } else {
            other_buffered_reads_.fetch_add(reqs, std::memory_order_relaxed);
            other_buffered_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        }
    }
}

void HeteroExperts::read_role_from_source(std::size_t layer, std::size_t expert, std::size_t role_idx,
                                          unsigned char * dst_staging, unsigned char * dst_hs,
                                          std::size_t bytes, std::size_t worker_idx,
                                          bool use_direct, HeteroBatchPhase phase) const {
    const auto role = roles[role_idx];
    if (use_direct && !worker_bounces_.empty() && source_->has_direct_io()) {
        const auto & wb = worker_bounces_[worker_idx < worker_bounces_.size() ? worker_idx : 0];
        const auto page = static_cast<std::size_t>(source_->page_size());
        const auto page_mask = static_cast<std::uint64_t>(page - 1);
        const auto blk = source_->block(layer, expert, role);
        const std::uint64_t aligned_off = blk.offset & ~page_mask;
        const std::size_t head = static_cast<std::size_t>(blk.offset - aligned_off);
        const std::size_t need_end = capacity_add(head, blk.bytes);
        const std::size_t aligned_len = align_up_sz(need_end, page);
        if (aligned_len > wb.usable) {
            throw Error(Failure::insufficient_budget, "HeteroExperts O_DIRECT bounce too small");
        }
        source_->record_read_request(1);
        const int dfd = source_->shard_direct_fd(blk.shard);
        std::size_t done = 0;
        int sys_err = 0;
        while (done < aligned_len) {
            const ssize_t n = ::pread(dfd, wb.aligned + done, aligned_len - done,
                                      static_cast<off_t>(aligned_off + done));
            if (n > 0) {
                done += static_cast<std::size_t>(n);
                if (done >= need_end && done < aligned_len) {
                    break;
                }
            } else if (n == 0) {
                break;
            } else if (errno != EINTR) {
                sys_err = errno;
                break;
            }
        }
        if (sys_err != 0 || done < need_end) {
            throw Error(sys_err ? Failure::io : Failure::short_read,
                        "HeteroExperts O_DIRECT read failed", done > head ? done - head : 0,
                        sys_err, blk.offset);
        }
        record_phase_io(phase, /*is_direct=*/true, 1, aligned_len);
        const unsigned char * src_hot = wb.aligned + head;
        if (dst_staging) {
            std::memcpy(dst_staging, src_hot, blk.bytes);
        }
        if (dst_hs) {
            std::memcpy(dst_hs, src_hot, blk.bytes);
        }
        source_->validate_and_advise_extent(layer, expert, 1, role, src_hot, blk.bytes,
                                            /*verify_block_identity=*/false,
                                            /*apply_fadv_dontneed=*/false);
        return;
    }

    const bool fallback_direct = use_direct && source_->has_direct_io();
    if (dst_hs) {
        const std::size_t got = source_->read_contiguous(
            layer, expert, 1, role, dst_hs, bytes, /*verify_block_identity=*/false, fallback_direct);
        if (got != bytes) {
            throw Error(Failure::short_read, "HeteroExperts short expert read");
        }
        record_phase_io(phase, fallback_direct, 1, bytes);
        if (dst_staging) {
            std::memcpy(dst_staging, dst_hs, bytes);
        }
        return;
    }

    const std::size_t got = source_->read_contiguous(
        layer, expert, 1, role, dst_staging, bytes, /*verify_block_identity=*/false, fallback_direct);
    if (got != bytes) {
        throw Error(Failure::short_read, "HeteroExperts short expert read");
    }
    record_phase_io(phase, fallback_direct, 1, bytes);
}

void HeteroExperts::read_expert_from_source(std::size_t layer, std::size_t expert,
                                            const std::array<unsigned char *, 3> & dst_staging,
                                            const std::array<unsigned char *, 3> & dst_hs,
                                            const std::array<std::size_t, 3> & role_bytes,
                                            std::size_t worker_idx,
                                            bool use_direct, HeteroBatchPhase phase) const {
    if (source_->has_aos_expert(layer, expert)) {
        std::array<unsigned char *, 3> primary{nullptr, nullptr, nullptr};
        for (std::size_t r = 0; r < 3; ++r) {
            if (role_bytes[r] == 0) continue;
            primary[r] = dst_staging[r] ? dst_staging[r] : dst_hs[r];
        }
        void * wb_ptr = nullptr;
        std::size_t wb_cap = 0;
        if (!worker_bounces_.empty()) {
            const auto & wb = worker_bounces_[worker_idx < worker_bounces_.size() ? worker_idx : 0];
            wb_ptr = wb.aligned;
            wb_cap = wb.usable;
        }
        const bool aos_direct = use_direct && source_->aos_direct_io_active();
        std::uint64_t bytes_read = 0;
        (void) source_->read_aos_expert(
            layer, expert, primary[0], primary[1], primary[2],
            aos_direct, bytes_read, wb_ptr, wb_cap, /*verify_block_identity=*/false);
        record_phase_io(phase, aos_direct, 1, bytes_read);
        for (std::size_t r = 0; r < 3; ++r) {
            if (role_bytes[r] == 0) continue;
            if (dst_staging[r] && dst_hs[r]) {
                std::memcpy(dst_hs[r], dst_staging[r], role_bytes[r]);
            }
        }
        return;
    }
    for (std::size_t r = 0; r < 3; ++r) {
        if (role_bytes[r] == 0) continue;
        read_role_from_source(layer, expert, r, dst_staging[r], dst_hs[r],
                              role_bytes[r], worker_idx, use_direct, phase);
    }
}

void HeteroExperts::launch_cold_nvme_into_lease(std::size_t il, std::size_t dev_idx, std::size_t cid,
                                                const std::vector<std::int32_t> & cold_ids,
                                                const SlotPool::DecodeLease & lease,
                                                const std::vector<std::uint8_t> & pre_ready,
                                                bool async) {
    const auto & cls = devices_[dev_idx].classes[cid];
    std::vector<std::uint8_t> ready_mask(cold_ids.size(), 0);
    std::size_t nvme_count = 0;
    for (std::size_t s = 0; s < cold_ids.size(); ++s) {
        const bool already = lease.already_ready()[s] || (s < pre_ready.size() && pre_ready[s] != 0);
        if (already) {
            ready_mask[s] = 1;
            ++stats_.host_hs_hits;
            continue;
        }
        ++nvme_count;
    }
    if (nvme_count == 0) {
        return;
    }

    const std::size_t active_roles = source_->active_role_count(il);
    source_->verify_identity();
    const bool use_direct = use_direct_io_for_phase(batch_phase_);
    const bool can_async_uring =
#ifdef __linux__
        (hetero_uring_ != nullptr);
#else
        false;
#endif
    bool workers_fallback_no_pool = false;
    if (cold_nvme_async_path_ == ColdNvmeAsyncPath::workers && worker_count_ == 0) {
        workers_fallback_no_pool = true;
        if (!warned_cold_workers_zero_) {
            warned_cold_workers_zero_ = true;
            std::fprintf(stderr,
                "[ppr-io] warning: PPR_COLD_NVME_ASYNC_PATH=workers requested with io_threads=1 "
                "(0 background workers); falling back to %s\n",
                can_async_uring ? "io_uring_async" : "synchronous read");
        }
    }
    const bool use_uring_for_cold_plan =
#ifdef __linux__
        can_async_uring &&
        (cold_nvme_async_path_ == ColdNvmeAsyncPath::uring_async ||
         cold_nvme_async_path_ == ColdNvmeAsyncPath::uring_legacy ||
         workers_fallback_no_pool ||
         (cold_nvme_async_path_ == ColdNvmeAsyncPath::auto_select &&
          (use_direct || !async || worker_count_ == 0)));
#else
        false;
    (void) workers_fallback_no_pool;
#endif
    // Structural invariant: NEVER enter the async wave path unless either io_uring is selected
    // OR worker_count_ > 0 is guaranteed to drain wave_remaining_.
    if (worker_count_ > 0 || use_uring_for_cold_plan) {
        std::vector<WaveTask> raw_cold;
        raw_cold.reserve(nvme_count * 3);
        for (std::size_t s = 0; s < cold_ids.size(); ++s) {
            if (ready_mask[s]) {
                continue;
            }
            const auto e = static_cast<std::size_t>(cold_ids[s]);
            const auto & dsts = lease.dest_ptrs()[s];
            for (std::size_t r = 0; r < 3; ++r) {
                if (cls.role_bytes[r] == 0) continue;
                raw_cold.push_back(WaveTask{0, 0, e, 0, static_cast<std::uint8_t>(r), dsts[r], kMissing});
            }
        }
        build_coalesced_groups(il, raw_cold, wave_coalesced_groups_);
        stats_.nvme_coalesced_reads += wave_coalesced_groups_.size();
        for (const auto & cg : wave_coalesced_groups_) {
            if (cg.items.size() > 1) {
                stats_.nvme_coalesced_blocks += cg.items.size();
            }
        }

        wave_phase_ = batch_phase_;
        wave_use_direct_ = use_direct;
        wave_layer_ = il;
        wave_device_id_ = dev_idx;
        wave_class_id_ = cid;
        wave_item_count_ = 0;
        wave_error_ = nullptr;

        cold_wave_in_flight_ = true;
        cold_wave_layer_ = il;
        cold_wave_nvme_count_ = nvme_count;
        cold_wave_stride_ = cls.stride;
        cold_wave_active_roles_ = active_roles;
        cold_wave_launch_ns_ = stage_trace_enabled_ ? steady_now_ns() : 0;
        cold_wave_p0_active_ = true;
        cold_wave_p0_released_.store(false, std::memory_order_release);
        cold_wave_io_done_ns_.store(0, std::memory_order_release);
        cold_wave_p0_start_ns_ = steady_now_ns();
        p0_active_io_.fetch_add(1, std::memory_order_acq_rel);

#ifdef __linux__
        // v0.6.3 Track C1 (proven by Track A1): Linux io_uring buffered IORING_OP_READ without
        // IOSQE_ASYNC runs inline page-cache copy_to_user synchronously inside io_uring_enter(0)
        // on the main thread (+500..+800 us/miss), stalling both GPU hot MUL_MAT_ID and CPU Phase-1.
        // In auto mode, route buffered async cold waves through the persistent I/O worker pool
        // when available (<5 us main-thread handoff), or use IOSQE_ASYNC when on io_uring.
        const bool use_uring_for_cold =
            use_uring_for_cold_plan && !wave_coalesced_groups_.empty();
        const bool uring_force_async =
            async && !use_direct &&
            (cold_nvme_async_path_ == ColdNvmeAsyncPath::uring_async ||
             cold_nvme_async_path_ == ColdNvmeAsyncPath::auto_select ||
             workers_fallback_no_pool);
        if (use_uring_for_cold) {
            const std::size_t n_groups = wave_coalesced_groups_.size();
            const std::size_t qd = std::min<std::size_t>(uring_qd_, n_groups);
            const auto page = static_cast<std::size_t>(source_->page_size());
            const auto page_mask = static_cast<std::uint64_t>(page - 1);

            if (uring_bounces_.size() < qd) {
                uring_bounces_.resize(qd);
            }
            cold_uring_slots_.assign(qd, ColdUringSlot{});
            cold_uring_free_slots_.clear();
            cold_uring_free_slots_.reserve(qd);
            for (std::size_t s = 0; s < qd; ++s) {
                cold_uring_free_slots_.push_back(s);
            }
            cold_wave_uring_active_ = true;
            cold_wave_uring_use_direct_ = use_direct;
            cold_wave_uring_force_async_ = uring_force_async;
            cold_wave_uring_next_g_ = 0;
            cold_wave_uring_in_flight_ = 0;

            std::uint32_t queued_now = 0;
            while (cold_wave_uring_next_g_ < n_groups && !cold_uring_free_slots_.empty()) {
                const std::size_t slot = cold_uring_free_slots_.back();
                const auto & grp = wave_coalesced_groups_[cold_wave_uring_next_g_];
                const bool grp_direct = grp.from_aos
                    ? (use_direct && source_->aos_direct_io_active())
                    : (use_direct && source_->has_direct_io());
                const int fd = grp.from_aos
                    ? (grp_direct ? source_->aos_direct_fd() : source_->aos_fd())
                    : (grp_direct ? source_->shard_direct_fd(grp.shard) : source_->shard_fd(grp.shard));
                const std::uint64_t aligned_off = grp_direct ? (grp.offset & ~page_mask) : grp.offset;
                const std::size_t head = grp_direct ? static_cast<std::size_t>(grp.offset - aligned_off) : 0;
                const std::size_t need_end = capacity_add(head, grp.span_bytes);
                const std::size_t read_len = grp_direct ? align_up_sz(need_end, page) : need_end;

                unsigned char * buf_ptr = nullptr;
                bool direct_into_dst = false;
                if (grp.items.size() == 1 && grp.items[0].direct_dst != nullptr &&
                    head == 0 && read_len == grp.items[0].bytes &&
                    (!grp_direct || (reinterpret_cast<std::uintptr_t>(grp.items[0].direct_dst) & page_mask) == 0)) {
                    buf_ptr = grp.items[0].direct_dst;
                    direct_into_dst = true;
                } else {
                    const std::size_t alloc_need = capacity_add(read_len, page);
                    if (uring_bounces_[slot].size() < alloc_need) {
                        uring_bounces_[slot].resize(alloc_need);
                    }
                    const auto raw_p = reinterpret_cast<std::uintptr_t>(uring_bounces_[slot].data());
                    const auto aligned_p = (raw_p + static_cast<std::uintptr_t>(page - 1)) &
                                           ~static_cast<std::uintptr_t>(page - 1);
                    buf_ptr = reinterpret_cast<unsigned char *>(aligned_p);
                }

                if (!hetero_uring_->try_queue_read(fd, static_cast<std::uint64_t>(slot),
                                                   aligned_off, buf_ptr, read_len,
                                                   nullptr, 0, uring_force_async)) {
                    break;
                }
                cold_uring_free_slots_.pop_back();
                cold_uring_slots_[slot] = ColdUringSlot{
                    cold_wave_uring_next_g_, head, need_end, read_len, buf_ptr, direct_into_dst, grp_direct};
                source_->record_read_request(1);
                ++cold_wave_uring_next_g_;
                ++cold_wave_uring_in_flight_;
                ++queued_now;
            }
            if (queued_now > 0) {
                hetero_uring_->submit_and_wait(0U);
                ++stats_.nvme_uring_submits;
                stats_.nvme_uring_reqs += queued_now;
                source_->record_uring_submit(1, queued_now);
            }
            if (!async) {
                wait_cold_nvme_wave(/*rethrow=*/true);
            }
            return;
        }
#endif

        if (worker_count_ > 0) {
            wave_tasks_.clear();
            for (std::size_t g = 0; g < wave_coalesced_groups_.size(); ++g) {
                WaveTask wt{};
                wt.coalesced_group_idx = g;
                wave_tasks_.push_back(wt);
            }
            wave_next_task_.store(0, std::memory_order_relaxed);

            {
                std::lock_guard<std::mutex> lock(wave_mutex_);
                wave_remaining_ = worker_count_;
                ++wave_gen_;
            }
            wave_cv_.notify_all();
            if (!async) {
                wait_cold_nvme_wave(/*rethrow=*/true);
            }
            return;
        }

        // Defensive rollback if wave_coalesced_groups_ was unexpectedly empty with worker_count_ == 0.
        cold_wave_in_flight_ = false;
        cold_wave_layer_ = kMissing;
        cold_wave_nvme_count_ = 0;
        cold_wave_stride_ = 0;
        cold_wave_active_roles_ = 0;
        cold_wave_launch_ns_ = 0;
        if (cold_wave_p0_active_) {
            if (!cold_wave_p0_released_.exchange(true, std::memory_order_acq_rel)) {
                if (p0_active_io_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    notify_p0_idle_all();
                }
            }
            cold_wave_p0_active_ = false;
        }
    }

    const std::uint64_t sync_p0_t0 = steady_now_ns();
    p0_active_io_.fetch_add(1, std::memory_order_acq_rel);
    struct SyncP0Guard {
        HeteroExperts * self;
        std::atomic<std::uint32_t> & active;
        ~SyncP0Guard() noexcept {
            if (active.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                self->notify_p0_idle_all();
            }
        }
    } sync_p0_guard{this, p0_active_io_};
    for (std::size_t s = 0; s < cold_ids.size(); ++s) {
        if (ready_mask[s]) {
            continue;
        }
        const auto e = static_cast<std::size_t>(cold_ids[s]);
        const auto & dsts = lease.dest_ptrs()[s];
        read_expert_from_source(il, e, {nullptr, nullptr, nullptr}, dsts,
                                cls.role_bytes, 0, use_direct, batch_phase_);
    }
    const std::uint64_t sync_p0_t1 = steady_now_ns();
    if (sync_p0_t1 >= sync_p0_t0) {
        record_p0_io_sample(sync_p0_t1 - sync_p0_t0, nvme_count);
    }
    source_->verify_identity();
    stats_.nvme_reads += nvme_count;
    stats_.nvme_blocks_read += nvme_count * active_roles;
    stats_.nvme_bytes += nvme_count * cls.stride;
}

void HeteroExperts::wait_cold_nvme_wave(bool rethrow) {
    if (!cold_wave_in_flight_) {
        return;
    }
    const std::uint64_t t_w0 = steady_now_ns();
    RoctxScope roctx_cpw(roctx_range_push_fn_, roctx_range_pop_fn_,
                         (rethrow && roctx_enabled_) ? "ppr:cold_prep_decode" : nullptr);

    const std::size_t il = cold_wave_layer_;
    const std::size_t nvme_count = cold_wave_nvme_count_;
    const std::size_t stride = cold_wave_stride_;
    const std::size_t active_roles = cold_wave_active_roles_;
    const std::uint64_t launch_ns = cold_wave_launch_ns_;
    std::exception_ptr err;

#ifdef __linux__
    if (cold_wave_uring_active_) {
        const std::size_t n_groups = wave_coalesced_groups_.size();
        const auto page = static_cast<std::size_t>(source_->page_size());
        const auto page_mask = static_cast<std::uint64_t>(page - 1);
        const bool use_direct = cold_wave_uring_use_direct_;

        while ((cold_wave_uring_in_flight_ > 0 || cold_wave_uring_next_g_ < n_groups) && !err) {
            std::uint32_t queued_now = 0;
            while (cold_wave_uring_next_g_ < n_groups && !cold_uring_free_slots_.empty()) {
                const std::size_t slot = cold_uring_free_slots_.back();
                const auto & grp = wave_coalesced_groups_[cold_wave_uring_next_g_];
                const bool grp_direct = grp.from_aos
                    ? (use_direct && source_->aos_direct_io_active())
                    : (use_direct && source_->has_direct_io());
                const int fd = grp.from_aos
                    ? (grp_direct ? source_->aos_direct_fd() : source_->aos_fd())
                    : (grp_direct ? source_->shard_direct_fd(grp.shard) : source_->shard_fd(grp.shard));
                const std::uint64_t aligned_off = grp_direct ? (grp.offset & ~page_mask) : grp.offset;
                const std::size_t head = grp_direct ? static_cast<std::size_t>(grp.offset - aligned_off) : 0;
                const std::size_t need_end = capacity_add(head, grp.span_bytes);
                const std::size_t read_len = grp_direct ? align_up_sz(need_end, page) : need_end;

                unsigned char * buf_ptr = nullptr;
                bool direct_into_dst = false;
                if (grp.items.size() == 1 && grp.items[0].direct_dst != nullptr &&
                    head == 0 && read_len == grp.items[0].bytes &&
                    (!grp_direct || (reinterpret_cast<std::uintptr_t>(grp.items[0].direct_dst) & page_mask) == 0)) {
                    buf_ptr = grp.items[0].direct_dst;
                    direct_into_dst = true;
                } else {
                    const std::size_t alloc_need = capacity_add(read_len, page);
                    if (uring_bounces_[slot].size() < alloc_need) {
                        uring_bounces_[slot].resize(alloc_need);
                    }
                    const auto raw_p = reinterpret_cast<std::uintptr_t>(uring_bounces_[slot].data());
                    const auto aligned_p = (raw_p + static_cast<std::uintptr_t>(page - 1)) &
                                           ~static_cast<std::uintptr_t>(page - 1);
                    buf_ptr = reinterpret_cast<unsigned char *>(aligned_p);
                }

                if (!hetero_uring_->try_queue_read(fd, static_cast<std::uint64_t>(slot),
                                                   aligned_off, buf_ptr, read_len,
                                                   nullptr, 0, cold_wave_uring_force_async_)) {
                    break;
                }
                cold_uring_free_slots_.pop_back();
                cold_uring_slots_[slot] = ColdUringSlot{
                    cold_wave_uring_next_g_, head, need_end, read_len, buf_ptr, direct_into_dst, grp_direct};
                source_->record_read_request(1);
                ++cold_wave_uring_next_g_;
                ++cold_wave_uring_in_flight_;
                ++queued_now;
            }
            if (queued_now > 0) {
                ++stats_.nvme_uring_submits;
                stats_.nvme_uring_reqs += queued_now;
                source_->record_uring_submit(1, queued_now);
            }
            try {
                hetero_uring_->submit_and_wait(1U);
            } catch (...) {
                err = std::current_exception();
                break;
            }
            IoUringCompletion cqe{};
            while (hetero_uring_->pop_cqe(cqe)) {
                const std::size_t slot = static_cast<std::size_t>(cqe.user_data);
                --cold_wave_uring_in_flight_;
                cold_uring_free_slots_.push_back(slot);
                const auto & inf = cold_uring_slots_[slot];
                const auto & grp = wave_coalesced_groups_[inf.group_idx];
                if (err) {
                    continue;
                }
                if (cqe.res < 0) {
                    err = std::make_exception_ptr(
                        Error(Failure::io, "HeteroExperts cold io_uring read failed",
                              0, -cqe.res, grp.offset));
                    continue;
                }
                if (static_cast<std::size_t>(cqe.res) < inf.need_end) {
                    const std::size_t got = static_cast<std::size_t>(cqe.res) > inf.head
                        ? (static_cast<std::size_t>(cqe.res) - inf.head) : 0;
                    err = std::make_exception_ptr(
                        Error(Failure::short_read, "HeteroExperts cold io_uring short read",
                              got, 0, grp.offset));
                    continue;
                }
                const std::size_t actual_bytes = static_cast<std::size_t>(cqe.res);
                record_phase_io(wave_phase_, inf.is_direct, 1, actual_bytes);
                if (grp.from_aos) {
                    source_->record_aos_read(1, actual_bytes, inf.is_direct);
                }
                const unsigned char * base_hot = inf.buf_ptr + inf.head;
                try {
                    bool aos_ok = true;
                    if (grp.from_aos) {
                        for (const auto & it : grp.items) {
                            const unsigned char * src_hot = base_hot + it.rel_offset;
                            if (!source_->verify_aos_role_payload(il, it.expert, it.role_idx, src_hot, it.bytes)) {
                                aos_ok = false;
                                break;
                            }
                        }
                    }
                    if (!aos_ok) {
                        source_->disable_aos_runtime("cold io_uring AoS payload checksum mismatch");
                        for (const auto & it : grp.items) {
                            if (it.direct_dst != nullptr) {
                                (void) source_->read_contiguous(
                                    il, it.expert, 1, roles[it.role_idx],
                                    it.direct_dst, it.bytes,
                                    /*verify_block_identity=*/true, /*use_direct=*/false);
                            }
                        }
                    } else {
                        for (const auto & it : grp.items) {
                            const unsigned char * src_hot = base_hot + it.rel_offset;
                            if (!inf.direct_into_dst && it.direct_dst != nullptr) {
                                std::memcpy(it.direct_dst, src_hot, it.bytes);
                            }
                            source_->validate_and_advise_extent(
                                il, it.expert, 1, roles[it.role_idx],
                                src_hot, it.bytes, false, false);
                        }
                    }
                } catch (...) {
                    if (!err) {
                        err = std::current_exception();
                    }
                }
            }
        }
        // Drain any remaining in-flight CQEs if an error occurred mid-wave.
        while (cold_wave_uring_in_flight_ > 0) {
            try {
                hetero_uring_->submit_and_wait(1U);
                IoUringCompletion cqe{};
                while (hetero_uring_->pop_cqe(cqe)) {
                    --cold_wave_uring_in_flight_;
                }
            } catch (...) {
                break;
            }
        }
        cold_wave_uring_active_ = false;
        cold_wave_uring_force_async_ = false;
        cold_wave_uring_in_flight_ = 0;
        cold_wave_uring_next_g_ = 0;
    } else
#endif
    {
        {
            std::unique_lock<std::mutex> lock(wave_mutex_);
            wave_done_cv_.wait(lock, [&]() { return wave_remaining_ == 0; });
        }
        err = wave_error_;
        wave_error_ = nullptr;
    }

    cold_wave_in_flight_ = false;
    cold_wave_layer_ = kMissing;
    cold_wave_nvme_count_ = 0;
    cold_wave_stride_ = 0;
    cold_wave_active_roles_ = 0;
    cold_wave_launch_ns_ = 0;
    if (cold_wave_p0_active_) {
        const std::uint64_t t_end = steady_now_ns();
        if (!cold_wave_p0_released_.exchange(true, std::memory_order_acq_rel)) {
            if (p0_active_io_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                notify_p0_idle_all();
            }
        }
        const std::uint64_t wait_dt = (t_end >= t_w0) ? (t_end - t_w0) : 0;
        const std::uint64_t worker_done_ns = cold_wave_io_done_ns_.load(std::memory_order_acquire);
        // True device I/O service time:
        // - For worker-pool async waves, worker_done_ns - start_ns excludes main-thread reap delay.
        // - For io_uring async waves, use wait_dt when blocking (or wall span when small) so
        //   overlapped Phase-1 CPU GEMV never inflates critical-path exec_ms or p0_io_ms.
        std::uint64_t service_dt = wait_dt;
        if (worker_done_ns > 0 && cold_wave_p0_start_ns_ > 0 && worker_done_ns >= cold_wave_p0_start_ns_) {
            service_dt = worker_done_ns - cold_wave_p0_start_ns_;
        } else if (cold_wave_p0_start_ns_ > 0 && t_end >= cold_wave_p0_start_ns_) {
            const std::uint64_t span_dt = t_end - cold_wave_p0_start_ns_;
            // If wait_dt is nearly the whole span (no Phase-1 overlap), span_dt == true I/O time;
            // if Phase-1 overlapped heavily, use wait_dt (critical-path stall) when > 50us, else span_dt.
            service_dt = (wait_dt >= 50000ULL) ? std::min(span_dt, wait_dt) : span_dt;
        }
        if (rethrow) {
            record_p0_io_sample(service_dt, nvme_count);
        }
        cold_wave_p0_active_ = false;
        cold_wave_p0_start_ns_ = 0;
        cold_wave_io_done_ns_.store(0, std::memory_order_release);
    }

    if (stage_trace_enabled_) {
        const std::uint64_t t_w1 = steady_now_ns();
        const std::uint64_t wait_dt = (t_w1 >= t_w0) ? (t_w1 - t_w0) : 0;
        const std::uint64_t async_dt = (launch_ns > 0 && t_w1 >= launch_ns) ? (t_w1 - launch_ns) : wait_dt;
        stats_.stage_decode.cold_prep_ns += wait_dt;
        stats_.stage_decode.cold_prep_async_ns += async_dt;
        record_trace_event("cold_prep_wait", t_w0, t_w1, il, nvme_count, true);
    }

    if (err) {
        if (rethrow) {
            std::rethrow_exception(err);
        }
        return;
    }
    if (rethrow) {
        source_->verify_identity();
    }
    stats_.nvme_reads += nvme_count;
    stats_.nvme_blocks_read += nvme_count * active_roles;
    stats_.nvme_bytes += nvme_count * stride;
    if (il < layer_decode_stats_.size()) {
        layer_decode_stats_[il].nvme_reads += nvme_count;
    }
}

void HeteroExperts::build_coalesced_groups(std::size_t layer,
                                           const std::vector<WaveTask> & nvme_tasks,
                                           std::vector<CoalescedReadGroup> & out_groups) const {
    out_groups.clear();
    if (nvme_tasks.empty()) {
        return;
    }
    struct RawSpan {
        std::uint32_t shard;
        std::uint64_t offset;
        std::size_t bytes;
        WaveTask task;
    };
    std::vector<RawSpan> raw_aos;
    std::vector<RawSpan> raw_gguf;
    raw_gguf.reserve(nvme_tasks.size());
    const bool has_aos = source_->has_aos_cache();
    if (has_aos) {
        raw_aos.reserve(nvme_tasks.size());
    }
    for (const auto & t : nvme_tasks) {
        if (has_aos) {
            const auto * ae = source_->aos_entry_ptr(layer, t.expert);
            if (ae && ae->packed() && ae->role_size[t.role_idx] > 0) {
                raw_aos.push_back(RawSpan{
                    0U, ae->file_offset + ae->role_off[t.role_idx], ae->role_size[t.role_idx], t});
                continue;
            }
        }
        const auto blk = source_->block(layer, t.expert, roles[t.role_idx]);
        raw_gguf.push_back(RawSpan{blk.shard, blk.offset, blk.bytes, t});
    }

    constexpr std::uint64_t kMaxGapBytes = 65536ULL;      // 64 KiB bounded gap
    constexpr std::size_t kMaxSpanBytes = 4ULL << 20;     // 4 MiB max coalesced span

    auto emit_coalesced = [&](std::vector<RawSpan> & raw, bool is_aos) {
        if (raw.empty()) {
            return;
        }
        std::sort(raw.begin(), raw.end(), [](const RawSpan & a, const RawSpan & b) {
            if (a.shard != b.shard) return a.shard < b.shard;
            return a.offset < b.offset;
        });
        for (const auto & r : raw) {
            if (!out_groups.empty() && out_groups.back().from_aos == is_aos) {
                auto & g = out_groups.back();
                const std::uint64_t g_end = g.offset + g.span_bytes;
                if (g.shard == r.shard && r.offset >= g_end) {
                    const std::uint64_t gap = r.offset - g_end;
                    const std::uint64_t new_span = (r.offset + r.bytes) - g.offset;
                    // For AoS, always keep all roles of a single expert in one contiguous read,
                    // while preventing multi-expert AoS groups from overshooting kMaxSpanBytes (P2-2).
                    const bool same_aos_expert_only =
                        is_aos && !g.items.empty() &&
                        g.items.front().expert == r.task.expert &&
                        g.items.back().expert == r.task.expert;
                    bool can_merge_new = (gap <= kMaxGapBytes && new_span <= kMaxSpanBytes);
                    if (can_merge_new && is_aos && !g.items.empty() && g.items.back().expert != r.task.expert) {
                        if (const auto * ae = source_->aos_entry_ptr(layer, r.task.expert)) {
                            const std::uint64_t full_exp_end =
                                ae->file_offset + static_cast<std::uint64_t>(ae->total_aligned_bytes);
                            if (full_exp_end < g.offset || (full_exp_end - g.offset) > kMaxSpanBytes) {
                                can_merge_new = false;
                            }
                        }
                    }
                    if (same_aos_expert_only || can_merge_new) {
                        g.items.push_back(CoalescedSubItem{
                            r.task.staging_slot, r.task.item_idx, r.task.expert, r.task.role_idx,
                            r.offset - g.offset, r.bytes, r.task.direct_dst});
                        g.span_bytes = static_cast<std::size_t>(new_span);
                        continue;
                    }
                }
            }
            CoalescedReadGroup grp;
            grp.shard = r.shard;
            grp.offset = r.offset;
            grp.span_bytes = r.bytes;
            grp.from_aos = is_aos;
            grp.items.push_back(CoalescedSubItem{
                r.task.staging_slot, r.task.item_idx, r.task.expert, r.task.role_idx,
                0, r.bytes, r.task.direct_dst});
            out_groups.push_back(std::move(grp));
        }
    };

    emit_coalesced(raw_aos, /*is_aos=*/true);
    emit_coalesced(raw_gguf, /*is_aos=*/false);
}

void HeteroExperts::execute_coalesced_group(std::size_t worker_idx, const CoalescedReadGroup & grp) {
    const auto & cls = devices_[wave_device_id_].classes[wave_class_id_];
    if (grp.items.size() == 1 && !grp.from_aos) {
        const auto & it = grp.items[0];
        if (it.direct_dst != nullptr) {
            read_role_from_source(wave_layer_, it.expert, it.role_idx,
                                  nullptr, it.direct_dst, it.bytes, worker_idx,
                                  wave_use_direct_, wave_phase_);
            return;
        }
        unsigned char * st_ptr = staging_base_ + it.staging_slot * staging_slot_stride_;
        const std::array<unsigned char *, 3> role_ptrs =
            (wave_use_metal_direct_ &&
             it.item_idx < wave_metal_dst_ptrs_.size() &&
             wave_metal_dst_ptrs_[it.item_idx][it.role_idx] != nullptr)
                ? wave_metal_dst_ptrs_[it.item_idx]
                : std::array<unsigned char *, 3>{
                      st_ptr,
                      st_ptr + cls.role_bytes[0],
                      st_ptr + cls.role_bytes[0] + cls.role_bytes[1],
                  };
        const auto & lease = wave_retain_leases_[it.item_idx];
        unsigned char * hs_dst = lease.valid() ? lease.dest_ptrs()[it.role_idx] : nullptr;
        read_role_from_source(wave_layer_, it.expert, it.role_idx,
                              role_ptrs[it.role_idx], hs_dst, it.bytes, worker_idx,
                              wave_use_direct_, wave_phase_);
        wave_role_ready_mask_[it.item_idx].fetch_or(1U << it.role_idx, std::memory_order_release);
        if (wave_roles_left_[it.item_idx].fetch_sub(1, std::memory_order_acq_rel) == 1) {
            wave_from_hs_[it.item_idx].store(0, std::memory_order_relaxed);
            wave_ready_[it.item_idx].store(1, std::memory_order_release);
        }
        return;
    }

    const auto & wb = worker_bounces_[worker_idx < worker_bounces_.size() ? worker_idx : 0];
    const bool use_direct = grp.from_aos
        ? (wave_use_direct_ && source_->aos_direct_io_active())
        : (wave_use_direct_ && source_->has_direct_io());
#if defined(__APPLE__) && defined(F_NOCACHE)
    const std::size_t io_align = (grp.from_aos && use_direct)
        ? std::max<std::size_t>(kAosDefaultAlign, static_cast<std::size_t>(source_->aos_align_bytes()))
        : static_cast<std::size_t>(source_->page_size());
#else
    const std::size_t io_align = static_cast<std::size_t>(source_->page_size());
#endif
    const auto align_mask = static_cast<std::uint64_t>(io_align - 1);
    const std::uint64_t read_off = use_direct ? (grp.offset & ~align_mask) : grp.offset;
    const std::size_t head = static_cast<std::size_t>(grp.offset - read_off);
    const std::size_t need_end = capacity_add(head, grp.span_bytes);
    const std::size_t read_len = use_direct ? align_up_sz(need_end, io_align) : grp.span_bytes;

    // Buffered AoS 0-bounce fast path: read all contiguous roles directly into staging_slot.
    unsigned char * direct_staging_dst = nullptr;
    if (grp.from_aos && !use_direct && !wave_use_metal_direct_ && head == 0 &&
        !grp.items.empty() && grp.items[0].direct_dst == nullptr &&
        read_len <= staging_slot_stride_) {
        const std::size_t slot0 = grp.items[0].staging_slot;
        const std::size_t item0 = grp.items[0].item_idx;
        unsigned char * st0 = staging_base_ + slot0 * staging_slot_stride_;
        const std::array<std::size_t, 3> st_role_off = {
            0, cls.role_bytes[0], cls.role_bytes[0] + cls.role_bytes[1]};
        bool all_match = true;
        for (const auto & it : grp.items) {
            if (it.direct_dst != nullptr || it.staging_slot != slot0 || it.item_idx != item0 ||
                it.rel_offset != st_role_off[it.role_idx]) {
                all_match = false;
                break;
            }
        }
        if (all_match) {
            direct_staging_dst = st0;
        }
    }

    if (direct_staging_dst == nullptr && read_len > wb.usable) {
        if (grp.items.size() > 1) {
            // Fallback: execute items individually if span exceeds bounce capacity.
            for (const auto & it : grp.items) {
                CoalescedReadGroup single;
                single.shard = grp.shard;
                single.offset = grp.offset + it.rel_offset;
                single.span_bytes = it.bytes;
                single.from_aos = grp.from_aos;
                single.items.push_back(it);
                single.items[0].rel_offset = 0;
                execute_coalesced_group(worker_idx, single);
            }
            return;
        }
        // Base case (P2-1): single item still exceeds worker bounce buffer — fall back directly
        // to per-role GGUF source read instead of infinitely recursing on itself.
        if (grp.items.size() == 1) {
            const auto & it = grp.items[0];
            if (it.direct_dst != nullptr) {
                read_role_from_source(wave_layer_, it.expert, it.role_idx,
                                      nullptr, it.direct_dst, it.bytes, worker_idx,
                                      wave_use_direct_, wave_phase_);
                return;
            }
            unsigned char * st_ptr = staging_base_ + it.staging_slot * staging_slot_stride_;
            const std::array<unsigned char *, 3> role_ptrs =
                (wave_use_metal_direct_ &&
                 it.item_idx < wave_metal_dst_ptrs_.size() &&
                 wave_metal_dst_ptrs_[it.item_idx][it.role_idx] != nullptr)
                    ? wave_metal_dst_ptrs_[it.item_idx]
                    : std::array<unsigned char *, 3>{
                          st_ptr,
                          st_ptr + cls.role_bytes[0],
                          st_ptr + cls.role_bytes[0] + cls.role_bytes[1],
                      };
            const auto & lease = wave_retain_leases_[it.item_idx];
            unsigned char * hs_dst = lease.valid() ? lease.dest_ptrs()[it.role_idx] : nullptr;
            read_role_from_source(wave_layer_, it.expert, it.role_idx,
                                  role_ptrs[it.role_idx], hs_dst, it.bytes, worker_idx,
                                  wave_use_direct_, wave_phase_);
            wave_role_ready_mask_[it.item_idx].fetch_or(1U << it.role_idx, std::memory_order_release);
            if (wave_roles_left_[it.item_idx].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                wave_from_hs_[it.item_idx].store(0, std::memory_order_relaxed);
                wave_ready_[it.item_idx].store(1, std::memory_order_release);
            }
            return;
        }
    }

    source_->record_read_request(1);
    const int fd = grp.from_aos
        ? (use_direct ? source_->aos_direct_fd() : source_->aos_fd())
        : (use_direct ? source_->shard_direct_fd(grp.shard) : source_->shard_fd(grp.shard));
    unsigned char * io_dst = direct_staging_dst ? direct_staging_dst : wb.aligned;
    std::size_t done = 0;
    int sys_err = 0;
    while (done < read_len) {
        const ssize_t n = ::pread(fd, io_dst + done, read_len - done,
                                  static_cast<off_t>(read_off + done));
        if (n > 0) {
            done += static_cast<std::size_t>(n);
            if (done >= need_end && done < read_len) {
                break;
            }
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            sys_err = errno;
            break;
        }
    }
    if (sys_err != 0 || done < need_end) {
        throw Error(sys_err ? Failure::io : Failure::short_read,
                    grp.from_aos ? "HeteroExperts AoS read failed" : "HeteroExperts coalesced read failed",
                    done > head ? done - head : 0, sys_err, grp.offset);
    }
    record_phase_io(wave_phase_, use_direct, 1, done);
    if (grp.from_aos) {
        source_->record_aos_read(1, done, use_direct);
    }

    const unsigned char * base_hot = io_dst + head;
    if (grp.from_aos) {
        bool aos_ok = true;
        for (const auto & it : grp.items) {
            const unsigned char * src_hot = base_hot + it.rel_offset;
            if (!source_->verify_aos_role_payload(wave_layer_, it.expert, it.role_idx, src_hot, it.bytes)) {
                aos_ok = false;
                break;
            }
        }
        if (!aos_ok) {
            // P1-1: Discard all corrupted AoS bytes for this group, disable AoS,
            // and transparently re-read every item from intact read-only GGUF shards
            // BEFORE copying to Host HS or publishing wave_ready_ / wave_role_ready_mask_.
            source_->disable_aos_runtime("coalesced AoS payload checksum mismatch");
            for (const auto & it : grp.items) {
                if (it.direct_dst != nullptr) {
                    read_role_from_source(wave_layer_, it.expert, it.role_idx,
                                          nullptr, it.direct_dst, it.bytes, worker_idx,
                                          wave_use_direct_, wave_phase_);
                    continue;
                }
                unsigned char * st_ptr = staging_base_ + it.staging_slot * staging_slot_stride_;
                const std::array<unsigned char *, 3> role_ptrs =
                    (wave_use_metal_direct_ &&
                     it.item_idx < wave_metal_dst_ptrs_.size() &&
                     wave_metal_dst_ptrs_[it.item_idx][it.role_idx] != nullptr)
                        ? wave_metal_dst_ptrs_[it.item_idx]
                        : std::array<unsigned char *, 3>{
                              st_ptr,
                              st_ptr + cls.role_bytes[0],
                              st_ptr + cls.role_bytes[0] + cls.role_bytes[1],
                          };
                const auto & lease = wave_retain_leases_[it.item_idx];
                unsigned char * hs_dst = lease.valid() ? lease.dest_ptrs()[it.role_idx] : nullptr;
                read_role_from_source(wave_layer_, it.expert, it.role_idx,
                                      role_ptrs[it.role_idx], hs_dst, it.bytes, worker_idx,
                                      wave_use_direct_, wave_phase_);
                if (wave_role_ready_mask_) {
                    wave_role_ready_mask_[it.item_idx].fetch_or(
                        static_cast<std::uint8_t>(1U << it.role_idx), std::memory_order_release);
                }
                if (wave_roles_left_[it.item_idx].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    wave_from_hs_[it.item_idx].store(0, std::memory_order_relaxed);
                    wave_ready_[it.item_idx].store(1, std::memory_order_release);
                }
            }
            return;
        }
    }
    for (const auto & it : grp.items) {
        const unsigned char * src_hot = base_hot + it.rel_offset;
        if (it.direct_dst != nullptr) {
            std::memcpy(it.direct_dst, src_hot, it.bytes);
            source_->validate_and_advise_extent(wave_layer_, it.expert, 1, roles[it.role_idx],
                                                src_hot, it.bytes, false, false);
            continue;
        }
        unsigned char * st_ptr = staging_base_ + it.staging_slot * staging_slot_stride_;
        const std::array<unsigned char *, 3> role_ptrs =
            (wave_use_metal_direct_ &&
             it.item_idx < wave_metal_dst_ptrs_.size() &&
             wave_metal_dst_ptrs_[it.item_idx][it.role_idx] != nullptr)
                ? wave_metal_dst_ptrs_[it.item_idx]
                : std::array<unsigned char *, 3>{
                      st_ptr,
                      st_ptr + cls.role_bytes[0],
                      st_ptr + cls.role_bytes[0] + cls.role_bytes[1],
                  };
        if (direct_staging_dst == nullptr) {
            std::memcpy(role_ptrs[it.role_idx], src_hot, it.bytes);
        }
        const auto & lease = wave_retain_leases_[it.item_idx];
        if (lease.valid() && lease.dest_ptrs()[it.role_idx] != nullptr) {
            std::memcpy(lease.dest_ptrs()[it.role_idx], src_hot, it.bytes);
        }
        source_->validate_and_advise_extent(wave_layer_, it.expert, 1, roles[it.role_idx],
                                            src_hot, it.bytes, false, false);
        if (wave_role_ready_mask_) {
            wave_role_ready_mask_[it.item_idx].fetch_or(
                static_cast<std::uint8_t>(1U << it.role_idx), std::memory_order_release);
        }
        if (wave_roles_left_[it.item_idx].fetch_sub(1, std::memory_order_acq_rel) == 1) {
            wave_from_hs_[it.item_idx].store(0, std::memory_order_relaxed);
            wave_ready_[it.item_idx].store(1, std::memory_order_release);
        }
    }
}

void HeteroExperts::execute_wave_task(std::size_t worker_idx, const WaveTask & task) {
    if (task.coalesced_group_idx != kMissing) {
        execute_coalesced_group(worker_idx, wave_coalesced_groups_[task.coalesced_group_idx]);
        return;
    }
    const auto & cls = devices_[wave_device_id_].classes[wave_class_id_];
    if (task.direct_dst != nullptr) {
        // Direct NVMe -> Host HS read for Cold-CPU (zero staging copy, zero PCIe H2D!).
        read_role_from_source(wave_layer_, task.expert, task.role_idx,
                              nullptr, task.direct_dst,
                              cls.role_bytes[task.role_idx], worker_idx,
                              wave_use_direct_, wave_phase_);
        return;
    }

    unsigned char * st_ptr = staging_base_ + task.staging_slot * staging_slot_stride_;
    std::array<unsigned char *, 3> role_ptrs =
        (wave_use_metal_direct_ &&
         task.item_idx < wave_metal_dst_ptrs_.size() &&
         (task.role_idx < 3 ? wave_metal_dst_ptrs_[task.item_idx][task.role_idx] != nullptr
                            : wave_metal_dst_ptrs_[task.item_idx][0] != nullptr))
            ? wave_metal_dst_ptrs_[task.item_idx]
            : std::array<unsigned char *, 3>{
                  st_ptr,
                  st_ptr + cls.role_bytes[0],
                  st_ptr + cls.role_bytes[0] + cls.role_bytes[1],
              };

    if (task.is_hs_hit) {
        if (task.role_idx < 3) {
            // Fine-grained per-role parallel Host HS -> pinned staging copy for large experts.
            const std::size_t r = task.role_idx;
            bool copied = host_hs_pool_ && host_hs_pool_->supports_layer(wave_layer_) &&
                          host_hs_pool_->copy(wave_layer_, task.expert, roles[r],
                                              role_ptrs[r], cls.role_bytes[r]);
            if (!copied) {
                read_role_from_source(wave_layer_, task.expert, r, role_ptrs[r], nullptr,
                                      cls.role_bytes[r], worker_idx,
                                      wave_use_direct_, wave_phase_);
                wave_from_hs_[task.item_idx].store(0, std::memory_order_relaxed);
            }
            if (wave_role_ready_mask_) {
                wave_role_ready_mask_[task.item_idx].fetch_or(
                    static_cast<std::uint8_t>(1U << r), std::memory_order_release);
            }
            if (wave_roles_left_[task.item_idx].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                wave_ready_[task.item_idx].store(1, std::memory_order_release);
            }
            return;
        }
        bool copied = true;
        if (host_hs_pool_ && host_hs_pool_->supports_layer(wave_layer_)) {
            for (std::size_t r = 0; r < 3; ++r) {
                if (cls.role_bytes[r] == 0) continue;
                if (!host_hs_pool_->copy(wave_layer_, task.expert, roles[r],
                                         role_ptrs[r], cls.role_bytes[r])) {
                    copied = false;
                    break;
                }
            }
        } else {
            copied = false;
        }
        if (copied) {
            if (wave_role_ready_mask_) {
                wave_role_ready_mask_[task.item_idx].fetch_or(0x07U, std::memory_order_release);
            }
            wave_from_hs_[task.item_idx].store(1, std::memory_order_relaxed);
            wave_ready_[task.item_idx].store(1, std::memory_order_release);
            return;
        }
        if (source_->has_aos_expert(wave_layer_, task.expert)) {
            read_expert_from_source(wave_layer_, task.expert, role_ptrs, {nullptr, nullptr, nullptr},
                                    cls.role_bytes, worker_idx, wave_use_direct_, wave_phase_);
            if (wave_role_ready_mask_) {
                wave_role_ready_mask_[task.item_idx].fetch_or(0x07U, std::memory_order_release);
            }
        } else {
            for (std::size_t r = 0; r < 3; ++r) {
                if (cls.role_bytes[r] == 0) continue;
                read_role_from_source(wave_layer_, task.expert, r, role_ptrs[r], nullptr,
                                      cls.role_bytes[r], worker_idx,
                                      wave_use_direct_, wave_phase_);
                if (wave_role_ready_mask_) {
                    wave_role_ready_mask_[task.item_idx].fetch_or(
                        static_cast<std::uint8_t>(1U << r), std::memory_order_release);
                }
            }
        }
        wave_from_hs_[task.item_idx].store(0, std::memory_order_relaxed);
        wave_ready_[task.item_idx].store(1, std::memory_order_release);
        return;
    }

    const auto & lease = wave_retain_leases_[task.item_idx];
    unsigned char * hs_dst = lease.valid() ? lease.dest_ptrs()[task.role_idx] : nullptr;
    read_role_from_source(wave_layer_, task.expert, task.role_idx,
                          role_ptrs[task.role_idx], hs_dst,
                          cls.role_bytes[task.role_idx], worker_idx,
                          wave_use_direct_, wave_phase_);
    if (wave_role_ready_mask_) {
        wave_role_ready_mask_[task.item_idx].fetch_or(
            static_cast<std::uint8_t>(1U << task.role_idx), std::memory_order_release);
    }
    if (wave_roles_left_[task.item_idx].fetch_sub(1, std::memory_order_acq_rel) == 1) {
        wave_from_hs_[task.item_idx].store(0, std::memory_order_relaxed);
        wave_ready_[task.item_idx].store(1, std::memory_order_release);
    }
}

void HeteroExperts::worker_loop(std::size_t worker_idx) noexcept {
    std::uint64_t seen_gen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(wave_mutex_);
            wave_cv_.wait(lock, [&]() { return workers_stop_ || wave_gen_ != seen_gen; });
            if (workers_stop_) {
                return;
            }
            seen_gen = wave_gen_;
        }

        const std::size_t n_tasks = wave_tasks_.size();
        for (;;) {
            const std::size_t tid = wave_next_task_.fetch_add(1, std::memory_order_relaxed);
            if (tid >= n_tasks) {
                break;
            }
            const auto & task = wave_tasks_[tid];
            try {
                execute_wave_task(worker_idx, task);
            } catch (...) {
                {
                    std::lock_guard<std::mutex> elock(wave_err_mutex_);
                    if (!wave_error_) {
                        wave_error_ = std::current_exception();
                    }
                }
                if (task.direct_dst == nullptr && task.item_idx < staging_slots_) {
                    wave_ready_[task.item_idx].store(2, std::memory_order_release);
                }
            }
        }

        {
            std::lock_guard<std::mutex> lock(wave_mutex_);
            if (--wave_remaining_ == 0) {
                if (!cold_wave_p0_released_.exchange(true, std::memory_order_acq_rel)) {
                    cold_wave_io_done_ns_.store(steady_now_ns(), std::memory_order_release);
                    if (p0_active_io_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        notify_p0_idle_all();
                    }
                }
                wave_done_cv_.notify_one();
            }
        }
    }
}


} // namespace ppr
