#pragma once

#include "ppr/runtime_config.hpp"
#include "ppr/startup_capacity.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace ppr {

// Fail-closed compile-time capability check for KvOffloadMode.
// Throws ppr::Error if the requested mode is not compiled/enabled in this build.
void validate_kv_offload_mode_supported(KvOffloadMode mode);

// Input parameters for the universal, model-size-aware + RAM-size-aware
// 4-tier priority waterfall host RAM planner.
struct HostBudgetPlanInput {
    std::optional<std::uint64_t> initial_avail_host_bytes; // Single pre-init sample (nullopt = unavailable)
    bool desktop_active = false;
    std::uint64_t fixed_overhead_bytes = 0;      // Staging + expert scale tables + misc fixed overhead
    std::uint64_t uma_shared_vram_bytes = 0;     // On Type B UMA: GPU CS allocated from shared physical RAM

    bool ppr_active = false;
    bool has_prompt_cache = true;                // false for llama-cli / decision model
    KvOffloadMode kv_mode = KvOffloadMode::tier_a;

    std::int32_t requested_cache_ram_mib = 8192; // llama-server --cache-ram (-1 = unlimited, 0 = off)
    bool cache_ram_explicit = false;
    std::optional<std::uint64_t> kv_ram_budget_override; // From ResolvedRuntimeConfig::kv_ram_budget
    std::uint64_t default_kv_cap_bytes = 8ULL << 30;
    std::uint64_t kv_active_req_bytes = 0;       // Tier 0 hard requirement (0 in Tier-A; >0 for B1/B2)

    bool expert_hs_enabled = false;              // false for Type B UMA or explicit --hs-budget 0
    std::uint64_t expert_hs_overflow_bytes = 0;  // Model-aware paged overflow expert payload
    std::uint64_t expert_hs_floor_bytes = 0;     // 0 = auto floor when expert_hs_enabled
    std::optional<std::uint64_t> expert_hs_explicit_bytes; // Explicit --hs-budget / PPR_HS_BUDGET
    std::optional<std::uint64_t> settled_expert_hs_bytes;  // Actual settled HS bytes after finalize_allocation
    // Co-admitted lookup-table working set & per-sequence conv/ngram history sharing the same host pool as Host HS.
    std::uint64_t ple_table_working_set_bytes = 0;
    std::uint64_t ple_seq_history_bytes       = 0;
};

struct HostBudgetPlan {
    bool feasible = true;
    std::string error;

    std::uint64_t initial_avail_host_bytes = 0;
    std::uint64_t os_safety_reserve_bytes = 0;
    std::uint64_t total_usable_bytes = 0;
    std::uint64_t uma_shared_vram_bytes = 0;

    std::uint64_t expert_hs_budget_bytes = 0;
    std::uint64_t kv_active_req_bytes = 0;
    std::uint64_t kv_cold_pool_bytes = 0;
    std::uint64_t kv_pool_total_bytes = 0;       // kv_active_req_bytes + kv_cold_pool_bytes
    std::uint64_t kv_staging_cap_bytes = 0;      // Internal sub-cap of kv_cold_pool_bytes (never added on top)
    std::int32_t effective_cache_ram_mib = 0;
    std::uint64_t ple_host_reserved_bytes = 0;   // Co-admitted PLE table + sequence conv/ngram history on host
    bool          ple_preempted_hs = false;      // True when PLE working set reduced or preempted Host HS quota

    bool clamped_by_ppr = false;
    bool overridden_by_env = false;
    std::string reason;
};

// Pure deterministic 4-tier waterfall host RAM allocator (immune to pretouch=false unfaulted pages).
HostBudgetPlan plan_host_budgets(const HostBudgetPlanInput & in);

struct HostBudgetBrokerConfig {
    std::optional<std::uint64_t> initial_avail_host_bytes; // nullopt -> sample inspect_host_memory() ONCE
    bool desktop_active = false;
    bool ppr_active = false;
    bool has_prompt_cache = true;
    KvOffloadMode kv_mode = KvOffloadMode::tier_a;
    std::int32_t requested_cache_ram_mib = 8192;
    bool cache_ram_explicit = false;
    std::optional<std::uint64_t> kv_ram_budget_override;
    std::uint64_t default_kv_cap_bytes = 8ULL << 30;
    std::uint64_t kv_active_req_bytes = 0;
};

struct ExpertHsLeaseRequest {
    bool allow_hs = false;
    bool desktop_active = false;
    std::uint64_t paged_expert_bytes = 0;
    std::uint64_t fixed_overhead_bytes = 0;
    std::uint64_t expert_hs_floor_bytes = 0;
    std::optional<std::uint64_t> explicit_hs_bytes;
    EnvClass env_class = EnvClass::cpu_fallback;
    bool env_host_hs_usable = true;
    std::uint64_t min_top_k_bytes = 0;
};

// Shared pre-init authoritative host RAM budget broker for A/B unified foundation.
// Created BEFORE llama_init_from_model(); samples host memory ONCE; coordinates
// Expert Host HS reservation/settlement and KV pool finalization without double-counting
// or being misled by SlotPool pretouch=false delayed page faulting.
class PprHostBudgetBroker {
public:
    explicit PprHostBudgetBroker(HostBudgetBrokerConfig cfg);

    // Called by Milestone 1 B1 pre-KV planner BEFORE allocating CPU KV buffers.
    // Registers Tier 0 active Host KV bytes and returns feasibility plan.
    HostBudgetPlan reserve_active_kv(std::uint64_t active_kv_bytes);
    void release_active_kv(std::uint64_t active_kv_bytes) noexcept;

    // Co-admits PLE/lookup-table working set and sequence conv/ngram history on the same host RAM pool
    // as Host HS expert cache (preempting/shrinking remaining HS headroom deterministically).
    HostBudgetPlan reserve_ple_working_set(std::uint64_t table_bytes, std::uint64_t seq_history_bytes);
    void release_ple_working_set(std::uint64_t table_bytes, std::uint64_t seq_history_bytes) noexcept;
    std::uint64_t reserved_ple_bytes() const noexcept;
    std::uint64_t reserved_ple_table_bytes() const noexcept;
    std::uint64_t reserved_ple_history_bytes() const noexcept;

    // Called by HeteroExperts::finalize_allocation() BEFORE allocating SlotPool.
    // Returns authoritative 16 MiB-aligned Host HS byte ceiling.
    std::uint64_t reserve_expert_hs(const ExpertHsLeaseRequest & req);

    // Called by HeteroExperts::finalize_allocation() AFTER allocating SlotPool / VRAM CS.
    // Settles actual Host HS bytes (returning unused slack/Type-A cap) and optional UMA VRAM share.
    void settle_expert_hs(std::uint64_t actual_hs_bytes, std::uint64_t uma_shared_vram_bytes = 0);

    // Called by llama-server AFTER llama_init_from_model() to obtain final KV pool quota
    // calculated from the SAME pre-init available RAM sample minus settled Host HS.
    HostBudgetPlan finalize_kv_pool();

    // Runtime dynamic slot-sharing accounting hooks (Expert HS <-> KV HS, Tier 3).
    std::uint64_t borrow_unused_kv_to_hs(std::uint64_t requested_bytes) noexcept;
    void release_borrowed_hs_bytes(std::uint64_t bytes) noexcept;
    std::uint64_t borrowed_kv_to_hs_bytes() const noexcept;

    // Releases all reservations cleanly (init failure / sleep / reload / destroy).
    void reset() noexcept;

    std::optional<std::uint64_t> initial_avail_host_bytes() const noexcept;
    std::uint64_t reserved_active_kv_bytes() const noexcept;
    std::uint64_t settled_expert_hs_bytes() const noexcept;
    std::uint64_t settled_uma_shared_bytes() const noexcept;

private:
    mutable std::mutex mu_;
    HostBudgetBrokerConfig cfg_;
    std::optional<std::uint64_t> sampled_avail_bytes_;

    bool expert_hs_enabled_ = false;
    bool expert_hs_settled_ = false;
    std::uint64_t fixed_overhead_bytes_ = 0;
    std::uint64_t expert_hs_overflow_bytes_ = 0;
    std::uint64_t expert_hs_floor_bytes_ = 0;
    std::optional<std::uint64_t> explicit_hs_bytes_;
    std::uint64_t reserved_expert_hs_bytes_ = 0;
    std::uint64_t settled_expert_hs_bytes_ = 0;
    std::uint64_t settled_uma_shared_bytes_ = 0;
    std::uint64_t kv_cold_pool_bytes_ = 0;
    std::uint64_t borrowed_kv_to_hs_bytes_ = 0;
    std::uint64_t ple_table_bytes_ = 0;
    std::uint64_t ple_seq_history_bytes_ = 0;
};

// Thread-local RAII binder so llama-server can pass its PprHostBudgetBroker through
// common_init_from_params() -> llama_init_from_model() without modifying common/ headers.
class ScopedHostBudgetBroker {
public:
    explicit ScopedHostBudgetBroker(std::shared_ptr<PprHostBudgetBroker> broker) noexcept;
    ~ScopedHostBudgetBroker() noexcept;
    ScopedHostBudgetBroker(const ScopedHostBudgetBroker &) = delete;
    ScopedHostBudgetBroker & operator=(const ScopedHostBudgetBroker &) = delete;

private:
    std::shared_ptr<PprHostBudgetBroker> previous_;
};

std::shared_ptr<PprHostBudgetBroker> active_host_budget_broker() noexcept;
void set_active_host_budget_broker_tls(std::shared_ptr<PprHostBudgetBroker> broker) noexcept;

// Thread-local RAII binder passing Milestone 1 B1 per-layer CPU KV placement mask
// into model.create_memory() -> llama_kv_cache without altering upstream memory signatures.
class ScopedB1KvLayerMask {
public:
    explicit ScopedB1KvLayerMask(const std::vector<std::uint8_t> * mask) noexcept;
    ~ScopedB1KvLayerMask() noexcept;
    ScopedB1KvLayerMask(const ScopedB1KvLayerMask &) = delete;
    ScopedB1KvLayerMask & operator=(const ScopedB1KvLayerMask &) = delete;

private:
    const std::vector<std::uint8_t> * previous_;
};

bool is_active_b1_cpu_kv_layer(int layer_idx) noexcept;

// ============================================================================
// VramPlacementPlanner: dual-sample-point VRAM estimator & settlement model.
// M0: establishes Sample Point 1 (pre-KV model) and Sample Point 2 (post-KV
//     sched_reserve single-deduction settlement) without changing llama.cpp's
//     model.create_memory() signature.
// M1: consumes plan_pre_kv() layers to bind (kv_storage_dev, attn_exec_dev).
// ============================================================================

struct VramDeviceSamplePoint1 {
    int device_index = 0;
    std::uint64_t live_free_pre_kv_bytes = 0;
    EnvClass env_class = EnvClass::type_c;
    bool guard_active = false;
    std::uint64_t safety_headroom_bytes = 0;      // From DesktopVramGuardResult (respects 512 MiB floor / headless)
    std::uint64_t driver_misc_reserve_bytes = 0;
    std::uint64_t estimated_compute_workspace_bytes = 0;
    std::uint64_t min_expert_cs_floor_bytes = 0;
    std::uint64_t recurrent_ssm_est_bytes = 0;    // Always pinned in VRAM during active inference
    std::vector<std::uint64_t> per_layer_kv_est_bytes;
    bool b1_enabled = false;
    // nullopt = auto offload back layers only when VRAM KV overflows kv_room;
    // 0 = forbid B1 offload; N > 0 = force at least the last N eligible layers to CPU.
    std::optional<std::size_t> forced_b1_cpu_layers;
};

struct LayerKvPlacement {
    int layer_idx = 0;
    int kv_storage_dev = 0;   // >= 0: GPU device index; -1: Host CPU
    int attn_exec_dev = 0;    // Must match kv_storage_dev when offloaded (bidirectional binding)
    bool offloaded_to_cpu = false;
    std::uint64_t est_bytes = 0;
};

struct VramPreKvPlan {
    bool feasible = true;
    std::uint64_t usable_for_kv_bytes = 0;
    std::uint64_t total_vram_kv_est_bytes = 0;
    std::uint64_t total_cpu_kv_est_bytes = 0;
    std::uint64_t shortfall_bytes = 0;
    std::vector<LayerKvPlacement> layers;
    std::string reason;
};

struct MultiGpuPreKvPlan {
    bool feasible = true;
    std::uint64_t total_vram_kv_est_bytes = 0;
    std::uint64_t total_cpu_kv_est_bytes = 0;
    std::uint64_t shortfall_bytes = 0;
    std::vector<VramPreKvPlan> per_gpu;
    std::vector<std::uint8_t> cpu_kv_layer_mask; // Merged across all GPUs (1 = offloaded to Host CPU)
    std::string reason;
    std::string error;
};

struct VramDeviceSamplePoint2 {
    int device_index = 0;
    std::uint64_t live_free_post_kv_bytes = 0;
    std::uint64_t model_non_expert_bytes = 0;
    std::uint64_t actual_kv_and_ssm_bytes = 0;
    std::uint64_t measured_compute_workspace_bytes = 0;
    std::uint64_t driver_misc_reserve_bytes = 0;
    std::uint64_t safety_headroom_bytes = 0;
    // true when live_free_post_kv_bytes was queried AFTER model.create_memory() already
    // allocated KV/SSM tensors (so actual_kv_and_ssm_bytes must NOT be deducted a second time).
    bool kv_already_allocated_in_live_free = true;
    bool model_already_allocated_in_live_free = true;
};

struct VramSettledBudget {
    std::uint64_t net_expert_vram_bytes = 0;
    std::uint64_t kv_deducted_once_bytes = 0;
    std::uint64_t total_reserves_bytes = 0;
    std::string reason;
};

enum class KvAutoRoute : std::uint8_t {
    exact_elastic = 0, // Linear exact KV (F16 or finite auto Q8_0) + Elastic KV tail borrowing
    paged_tiered  = 1, // Paged sparse/tiered KV (B2 / M3-1 Q4_0|Q3_K / M3-2 Q3_PPR|Q2_PPR)
    b1_hybrid     = 2, // Exact per-layer GPU/CPU hybrid offload
    fail_closed   = 3, // Infeasible within safe VRAM + Host RAM constraints
    streaming_kv  = 4, // Native sparse Streaming KV (e.g. Qwen4 QSA CS pool + full raw HS backing)
};

const char * kv_auto_route_name(KvAutoRoute route) noexcept;

enum class KvAutoTier : std::uint8_t {
    l0_tier_a = 0,    // Native full GPU KV + Granularity A
    l1_b2_sparse = 1, // Full-precision B2 paged sparse (long-ctx bandwidth opt)
    l2_m3_1_q4 = 2,   // M3-1 Hot F16/Q8_0 + Cold GPU Q4_0 + Q8_0 summaries (zero splits)
    l3_m3_2_q3 = 3,   // M3-2 Hot F16/Q8_0 + Cold Host 3-bit K/V (0 GPU cold VRAM) + Q8_0 summaries
    l4_m3_2_q2 = 4,   // M3-2 Hot F16/Q8_0 + Cold Host 2-bit K/V (extreme RAM fallback) + Q8_0 summaries
    b1_hybrid = 5,    // Exact per-layer CPU/GPU KV+Attn fallback (multi-seq / no-FA / kv_auto_exact)
    fail_closed = 6,  // Cannot fit safely within VRAM + Host RAM constraints
    l2_m3_1_q3k = 7,  // Route 3: Hot F16/Q8_0 + Cold GPU Q3_K (3.4375 bpe, zero splits, n_embd % 256 == 0)
};

const char * kv_auto_tier_name(KvAutoTier tier) noexcept;

// KvB3WarmDtype, kv_b3_warm_dtype_name(), and parse_kv_b3_warm_dtype() live in runtime_config.hpp.
KvB3WarmDtype resolve_kv_b3_warm_dtype(KvB3WarmDtype requested,
                                       bool quant_ext_supported,
                                       bool q8_0_eligible) noexcept;

struct EffectiveWarmPagesResult {
    std::uint32_t effective_pages = 0;
    std::uint32_t min_lag1_pages = 0;
    bool          lag1_enabled = false;
};

// Shared effective warm-page calculation used by both VramPlacementPlanner and llama_kv_cache
// so planned VRAM/RAM reservations match actual Lag-1 / Stage 2A allocations exactly.
EffectiveWarmPagesResult resolve_effective_warm_pages(
    std::uint32_t requested_pages,
    bool          requested_lag1,
    bool          sparse_enabled,
    std::uint32_t total_pages,
    std::uint32_t topk_pages,
    std::uint32_t sink_pages) noexcept;

struct KvLayerGeometry {
    std::uint32_t n_embd_k_gqa = 0;
    std::uint32_t n_embd_v_gqa = 0;
};

struct GpuDeviceKvBudget {
    int device_index = 0;
    EnvClass env_class = EnvClass::type_c;
    std::uint64_t live_free_pre_kv_bytes = 0;
    std::optional<std::uint64_t> authorized_pool_cap_d_bytes; // Single-source D cap from planner (no double UMA deduction)
    std::uint64_t safety_headroom_bytes = 0; // Per-GPU display headroom (probed per device; 0 on confirmed headless)
    std::uint64_t driver_misc_reserve_bytes = 0;
    std::uint64_t estimated_compute_workspace_bytes = 0;
    std::uint64_t recurrent_ssm_est_bytes = 0; // Recurrent + SWA pinned on this GPU
    std::uint64_t paged_expert_bytes = 0;      // Paged overflow experts assigned to this GPU
    std::uint32_t n_kv_layers = 0;
    std::uint64_t full_kv_bytes = 0;           // Full-attention KV on this GPU
    std::uint64_t f16_equiv_kv_bytes = 0;
    std::uint64_t f16_equiv_k_bytes = 0;
    std::uint64_t q8_0_equiv_kv_bytes = 0;     // Exact Q8_0 K+V bytes on this GPU (0 => derive 34/64 * f16)
    bool q3_k_eligible = false;                // All KV layers on this GPU satisfy n_embd % 256 == 0
    bool warm_quant_ext_supported = false;     // Stage 3B: GPU supports ppr_ext_kv_quant_warm_gather
    bool warm_q8_0_eligible = true;            // Stage 3A: all KV layers on this GPU satisfy n_embd % 32 == 0
    std::vector<KvLayerGeometry> layer_kv_geoms; // Exact per-layer K/V widths on this GPU (optional)
};

struct PerGpuKvPlan {
    int device_index = 0;
    KvAutoTier tier = KvAutoTier::l0_tier_a;
    KvB3ColdDtype cold_dtype = KvB3ColdDtype::off;
    std::uint64_t vram_avail_bytes = 0;
    std::uint64_t kv_comfort_bytes = 0;
    std::uint64_t kv_tight_bytes = 0;
    std::uint64_t est_gpu_kv_bytes = 0;
    std::uint64_t est_host_kv_bytes = 0;
    std::string reason;
};

struct KvAutoPlanInput {
    EnvClass env_class = EnvClass::type_c;
    std::uint64_t live_free_pre_kv_bytes = 0;
    std::optional<std::uint64_t> authorized_pool_cap_d_bytes; // Single-source D cap from planner (no double UMA deduction)
    std::uint64_t safety_headroom_bytes = 0;
    std::uint64_t driver_misc_reserve_bytes = 0;
    std::uint64_t estimated_compute_workspace_bytes = 0;
    std::uint64_t recurrent_ssm_est_bytes = 0;
    std::uint64_t host_avail_bytes = 0;          // Usable host RAM after OS reserve
    std::uint64_t paged_expert_bytes = 0;        // E_paged (0 for dense or full-resident models)

    std::uint32_t n_ctx = 4096;
    std::uint32_t n_batch = 512;
    std::uint32_t n_seq_max = 1;
    std::uint32_t n_gpu_devices = 1;
    std::uint32_t n_kv_layers = 0;

    std::uint64_t full_kv_bytes = 0;             // Exact full-attention KV bytes at requested type_k/type_v
    std::uint64_t f16_equiv_kv_bytes = 0;        // Equivalent F16 KV bytes (for Q4_0 / Q3_PPR / Q2_PPR sizing)
    std::uint64_t f16_equiv_k_bytes = 0;         // Equivalent F16 K-only bytes (for summary tensor sizing)
    std::uint64_t q8_0_equiv_kv_bytes = 0;       // Exact Q8_0 K+V bytes (0 => derive 34/64 * f16_equiv_kv_bytes)
    std::vector<KvLayerGeometry> layer_kv_geoms; // Exact per-layer K/V widths across full-attention layers (optional)

    bool b2_eligible = true;                     // FA on, non-MLA, whitelisted KV dtype
    bool model_kv_malformed = false;             // Fail closed immediately; never fall through to L0
    bool q3_k_eligible = false;                  // True when b2_eligible && n_embd_k_gqa % 256 == 0 && n_embd_v_gqa % 256 == 0
    bool b1_eligible = true;                     // Discrete GPU, non-MLA, CPU backend present
    bool kv_auto_exact = false;                  // Forbid sparse/low-bit approx & auto q8_0; allow F16 L0 -> B1 only
    bool preset_exact = false;                   // True when --ppr-preset exact is active (strict F16 bit_diffs=0)
    bool speculative_enabled = false;            // v0.6.5 Step 4: first-class speculative input (locks Exact Elastic KV)
    bool kv_type_explicit = true;                // Conservative default true for raw C API; false when CLI/server left -ctk/-ctv default
    bool flash_attn_enabled = false;             // True when FlashAttention is enabled (required for Q8_0 V cache)
    bool q8_0_fa_supported = false;              // Hardware Q8_0 FA whitelist (HIP/CUDA/Metal/desktop Vulkan; Adreno Vulkan FALSE)
    bool current_kv_is_fp16_or_bf16 = true;      // True when initial requested K/V dtypes are F16/BF16
    bool disk_spill_enabled = false;             // True if PPR_KV_DISK_DIR is configured
    std::uint64_t disk_spill_ram_cap_bytes = 0;  // Configured cold-page resident RAM cap (PPR_KV_RAM_BUDGET; 0 = auto)
    std::uint64_t disk_spill_budget_bytes = 0;   // Effective cold-page disk arena budget after prompt-cache share (0 = unspecified)
    std::uint64_t disk_spill_staging_bytes = 0;  // Bounded staging RAM overhead for disk spill (0 = default 8 MiB)

    // Direction 5: Multi-GPU Layer-Split per-GPU accounting (empty => single-GPU legacy path)
    bool is_row_split = false;                   // True if split_mode != LLAMA_SPLIT_MODE_LAYER (fail-closed)
    bool allow_hetero_per_gpu_cold = true;       // Phase 5b: allow tight GPU -> q3_ppr while roomy GPU -> q4_0/q3_k
    std::vector<GpuDeviceKvBudget> per_gpu;

    // Optional explicit user overrides (from ResolvedRuntimeConfig::sources != default_value)
    std::optional<std::uint32_t> explicit_page_tokens;
    std::optional<std::uint32_t> explicit_sink_pages;
    std::optional<std::uint32_t> explicit_recent_pages;
    std::optional<std::uint32_t> explicit_topk_pages;
    std::optional<std::size_t>   explicit_bypass_tokens;
    std::optional<bool>          explicit_sparse;
    std::optional<KvB3ColdDtype> explicit_cold_dtype;
    std::optional<std::uint32_t> explicit_hot_pages;
    std::optional<KvB3SummaryDtype> explicit_summary_dtype;
    std::optional<KvB2ExecMode>  explicit_exec_mode;
    std::optional<std::uint32_t> explicit_warm_pages; // Explicit --kv-b3-warm-pages (0 forces Route 2 off)
    std::optional<bool>          explicit_warm_lag1;  // Explicit --kv-b3-warm-lag1
    KvB3WarmDtype                requested_warm_dtype = KvB3WarmDtype::auto_select; // From PPR_KV_B3_WARM_DTYPE
    bool                         warm_quant_ext_supported = false; // Stage 3B GPU op available
    bool                         warm_q8_0_eligible = true;        // Stage 3A Q8_0 alignment ok
};

struct KvAutoPlanResult {
    bool feasible = true;
    KvAutoRoute route = KvAutoRoute::exact_elastic;
    KvAutoTier tier = KvAutoTier::l0_tier_a;
    KvOffloadMode effective_mode = KvOffloadMode::tier_a;
    bool auto_q8_0_selected = false;             // v0.6.5 Step 4: finite startup auto F16 -> Q8_0 upgrade
    std::string q8_0_reason;                     // Telemetry explaining auto q8_0 decision or block reason

    // Resolved B2/B3 parameters (populated when effective_mode == b2_paged)
    KvB2ExecMode exec_mode = KvB2ExecMode::auto_select;
    std::uint32_t page_tokens = 64;
    std::uint32_t sink_pages = 2;
    std::uint32_t recent_pages = 4;
    std::uint32_t topk_pages = 8;
    std::size_t   bypass_tokens = 0;
    bool          sparse_enabled = false;
    KvB3ColdDtype cold_dtype = KvB3ColdDtype::off;
    std::uint32_t hot_pages = 0;
    KvB3SummaryDtype summary_dtype = KvB3SummaryDtype::q8_0;
    std::uint32_t warm_pages = 0;                // Conditional Route 2 L3/L4 GPU Warm Cache (0 = off)
    bool          warm_lag1 = false;             // Route 2 Stage 2B Lag-1 zero-split enable
    KvB3WarmDtype warm_dtype = KvB3WarmDtype::f16; // Resolved GPU warm cache dtype (f16 / q8_0 / quant_ext)
    std::uint64_t est_warm_gpu_bytes = 0;        // Estimated extra GPU VRAM for Route 2 Warm Cache
    std::string   warm_reason;                   // Gate telemetry for Route 2 auto decision

    // Diagnostics & budget accounting
    std::uint64_t vram_avail_bytes = 0;
    std::uint64_t kv_comfort_bytes = 0;
    std::uint64_t kv_tight_bytes = 0;
    std::uint64_t est_gpu_kv_bytes = 0;
    std::uint64_t est_host_kv_bytes = 0;             // Required resident Host RAM (cold RAM cap + staging + host warm)
    std::uint64_t effective_cold_ram_cap_bytes = 0;  // Planned resident cold-page RAM cap (excl. staging/warm; 0 = unclamped)
    std::uint64_t est_disk_staging_bytes = 0;        // Bounded disk-spill staging RAM reserve included in est_host_kv_bytes
    std::uint64_t est_disk_spill_kv_bytes = 0;       // Logical cold KV bytes expected to spill to disk (0 for RAM-only)
    std::uint64_t est_disk_arena_req_bytes = 0;      // 32 KiB slot-aligned disk arena requirement for spilled cold pages
    bool          cold_disk_spill_active = false;    // P2-2: true ONLY when planner requires and budgets M3-2 cold-KV disk spilling
    std::vector<PerGpuKvPlan> per_gpu;               // Populated when multi-GPU Layer-Split planner runs
    std::string reason;
    std::string error;
};

class VramPlacementPlanner {
public:
    static VramPreKvPlan plan_pre_kv(const VramDeviceSamplePoint1 & sp1);
    static MultiGpuPreKvPlan plan_pre_kv_multi_gpu(const std::vector<VramDeviceSamplePoint1> & devices,
                                                   std::uint64_t host_avail_bytes = 0,
                                                   bool is_row_split = false);
    static VramSettledBudget settle_post_kv(const VramDeviceSamplePoint2 & sp2) noexcept;
    static KvAutoPlanResult plan_kv_auto(const KvAutoPlanInput & in);
};

} // namespace ppr
