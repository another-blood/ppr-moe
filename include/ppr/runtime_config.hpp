#pragma once

#include "ppr/batch_io.hpp"
#include "ppr/device_backend.hpp"
#include "ppr/elastic_kv_tail.hpp"
#include "ppr/slot_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ppr {

inline constexpr std::size_t kMaxConfigFileBytes = 16 * 1024;
inline constexpr std::size_t kMaxConfigDirFiles = 64;

enum class PrefillCsRetain : std::uint8_t {
    all = 0,
    skip = 1,
    last_token = 2,
};

enum class AutoOptMode : std::uint8_t {
    off = 0,
    on = 1,
};

enum class EnvClass : std::uint8_t {
    type_a = 0,       // Large compute-domain discrete GPU (V_net / E_total >= 0.80 or no usable Host HS)
    type_b = 1,       // Unified memory (UMA) accelerator (strong_uma_gpu)
    type_c = 2,       // Small-VRAM discrete GPU + ample Host RAM (V_net / E_total < 0.80 with usable Host HS)
    cpu_fallback = 3, // CPU-only fallback / reference path (does not occupy type_b)
};

enum class BackendPreference : std::uint8_t {
    auto_select = 0,
    cpu = 1,
    hip = 2,
    vulkan = 3,
    cuda = 4,
    metal = 5,
};

enum class FlashAttnMode : std::uint8_t {
    auto_select = 0,
    on = 1,
    off = 2,
};

enum class HeteroVramPolicy : std::uint8_t {
    auto_select = 0, // freq_2q when VRAM residency < 50% (or >= 20% in legacy heuristic), else lru
    freq_2q = 1,     // Frequency-protected 2Q/TinyLFU-aging (87.5% hot + 12.5% probation)
    lru = 2,         // Pure global LRU within each BankClass
};

enum class HeteroColdCpuMode : std::uint8_t {
    auto_select = 0, // Enable on discrete_gpu when Host HS present and VRAM residency < 25% (e.g. 235B)
    always_on = 1,   // Force CPU cold compute on decode (when Host HS present)
    off = 2,         // Pure GPU compute (all VRAM misses shipped over PCIe H2D)
};

enum class HeteroHsTieringMode : std::uint8_t {
    auto_select = 0, // Enable Cold/Warm 2Q Host HS tiering whenever Cold-CPU is active
    always_on = 1,   // Force HS Cold/Warm tiering on
    off = 2,         // Disable HS Cold/Warm tiering
};

enum class KvOffloadMode : std::uint8_t {
    off = 0,         // Disable PPR KV offload governance
    tier_a = 1,      // Granularity A: sequence/prefix-level tiered KV offload (default, 0 ggml diff)
    b1_hybrid = 2,   // Granularity B1: per-layer hybrid CPU/GPU KV+Attn keep-alive (Milestone 1)
    b2_paged = 3,    // Granularity B2: paged KV pool & sparse retrieval (Milestone 2, opt-in)
    auto_select = 4, // Auto tier planner: L0(tier_a) -> L2(M3-1 q4_0) -> L3(M3-2 q3_ppr) -> L4(q2_ppr) / B1 fallback (opt-in)
};

enum class KvB2ExecMode : std::uint8_t {
    auto_select = 0,    // Prefer native ggml_flash_attn_ext_rows when device-resident & supported, else scratch_gather
    ext_rows = 1,       // Device-resident zero-copy baseline via b12992 ggml_flash_attn_ext_rows
    scratch_gather = 2, // Per-layer Scratch Gather ("Method 2": ggml_get_rows + cast + ggml_flash_attn_ext)
};

enum class KvB3ColdDtype : std::uint8_t {
    off = 0,    // Unified single-precision paged pool (default, exact M2 behavior)
    q4_0 = 1,   // M3-1: Hot F16/Q8_0 (Sink+Recent+Tail) + Cold GPU Q4_0 rotated sealed middle pages (4.50 bpe, 3.56x)
    q3_ppr = 2, // M3-2: Hot F16/Q8_0 + Cold Host Hadamard 3-bit K / 3-bit V codec (3.50 bpe, 4.57x, 0 GPU cold VRAM)
    q2_ppr = 3, // M3-2: Hot F16/Q8_0 + Cold Host Hadamard 2-bit K / 2-bit V codec (2.50 bpe, 6.40x, 0 GPU cold VRAM)
    q3_k = 4,   // Route 3: Hot F16/Q8_0 + Cold native GPU Q3_K (3.4375 bpe, 4.65x, zero splits; requires n_embd % 256 == 0)
};

enum class KvB3SummaryDtype : std::uint8_t {
    f16 = 0,  // Default GPU-resident F16 [k_mid, k_rad] summaries
    q8_0 = 1, // Compact Q8_0 GPU-resident summaries (-47% summary VRAM, native ggml_mul_mat)
};

enum class KvB3WarmDtype : std::uint8_t {
    auto_select = 0, // quant_ext if GPU op supported, else f16
    f16         = 1, // Stage 2B baseline F16 warm cache (0 ggml/ diff)
    q8_0        = 2, // Stage 3A Q8_0 warm cache (0 ggml/ diff, -47% VRAM)
    quant_ext   = 3, // Stage 3B packed 2/3-bit warm cache (optional ggml-ext, -78%..-81% VRAM, 0 CPU decode)
};

// Empirically calibrated 3-tier management page granularity ladder for native block-sparse
// Streaming KV (Qwen4 QSA, 4-token native block + per-page sub-block bitmap):
//   - low    (G =  4 tokens, default): 1:1 native kpool alignment, q_sub=8, 0-bit Decode parity
//   - medium (G = 16 tokens): 4 native blocks/page, 4x less meta, q_sub=3 at CS=32K
//   - high   (G = 32 tokens): coarse/low-meta (8 native blocks/page, CS>=16K)
enum class KvStreamingGranularity : std::uint8_t {
    low    = 0, // 4 tokens (default)
    medium = 1, // 16 tokens
    high   = 2, // 32 tokens
};

enum class AsyncOverlapMode : std::uint8_t {
    auto_select = 0,
    on = 1,
    off = 2,
};

enum class PprPresetMode : std::uint8_t {
    none = 0,       // Unset (standard v0.6.x defaults)
    exact = 1,      // Bit-exact / lossless safety (no approximate KV, Cold-CPU off, elastic off)
    balanced = 2,   // Recommended production default (controlled Step 3 auto gates, adaptive D)
    throughput = 3, // Max throughput (balanced + aggressive async overlap, slot sched on, pinned sync)
};

enum class ConfigSource : std::uint8_t {
    default_value = 0,
    auto_preset = 1,
    env = 2,
    config_dir = 3,
    file = 4,
    cli = 5,
};

const char * config_source_name(ConfigSource source) noexcept;
const char * io_engine_name(IoEngine engine) noexcept;
const char * io_direct_mode_name(IoDirectMode mode) noexcept;
const char * prefill_cs_retain_name(PrefillCsRetain retain) noexcept;
const char * auto_opt_mode_name(AutoOptMode mode) noexcept;
const char * env_class_name(EnvClass env_class) noexcept;
const char * backend_preference_name(BackendPreference backend) noexcept;
const char * flash_attn_mode_name(FlashAttnMode mode) noexcept;
const char * hetero_vram_policy_name(HeteroVramPolicy policy) noexcept;
const char * hetero_cold_cpu_mode_name(HeteroColdCpuMode mode) noexcept;
const char * hetero_hs_tiering_mode_name(HeteroHsTieringMode mode) noexcept;
const char * kv_offload_mode_name(KvOffloadMode mode) noexcept;
const char * kv_b2_exec_mode_name(KvB2ExecMode mode) noexcept;
const char * kv_b3_cold_dtype_name(KvB3ColdDtype dtype) noexcept;
const char * kv_b3_summary_dtype_name(KvB3SummaryDtype dtype) noexcept;
const char * kv_b3_warm_dtype_name(KvB3WarmDtype dtype) noexcept;
KvB3WarmDtype parse_kv_b3_warm_dtype(const char * value, bool * valid_out = nullptr) noexcept;
const char * kv_streaming_granularity_name(KvStreamingGranularity g) noexcept;
std::uint32_t kv_streaming_granularity_tokens(KvStreamingGranularity g) noexcept;
KvStreamingGranularity parse_kv_streaming_granularity(const char * value, bool * valid_out = nullptr) noexcept;
const char * async_overlap_mode_name(AsyncOverlapMode mode) noexcept;
const char * ppr_preset_mode_name(PprPresetMode mode) noexcept;

// v0.6.4 Option A fail-closed migration guards for retired linear SS->HS predictor
// and router signal capture options / environment variables.
bool is_retired_runtime_option(std::string_view key) noexcept;
void reject_retired_runtime_option(std::string_view key);
void reject_retired_runtime_cli_args(int argc, const char * const * argv);
void reject_retired_runtime_env();

// Normalizes alias CLI/config keys to their canonical leading-"--" form
// (e.g. "--io-uring-direct" -> "--direct-io", "-fa" -> "--flash-attn",
// "--ngl" -> "--n-gpu-layers", "--capacity-config" -> "--config").
std::string_view canonical_config_key(std::string_view key) noexcept;

// Strict fail-closed parsers shared by CLI, config file, and environment variables.
// Rejects CFG01 placeholders ("TBD", "TODO", "null", "N/A", "<...>"), empty values,
// out-of-range integers, and unknown enum tokens.
void reject_config_placeholder(std::string_view key, std::string_view value);
bool parse_config_bool(std::string_view key, std::string_view value);
std::uint64_t parse_config_u64(std::string_view key, std::string_view value,
                               std::uint64_t min_val, std::uint64_t max_val);
std::uint64_t parse_config_byte_size(std::string_view key, std::string_view value,
                                     std::uint64_t min_val, std::uint64_t max_val);
double parse_config_double(std::string_view key, std::string_view value,
                           double min_val, double max_val);
IoEngine parse_config_io_engine(std::string_view key, std::string_view value);
IoDirectMode parse_config_io_direct_mode(std::string_view key, std::string_view value);
PrefillCsRetain parse_config_prefill_cs_retain(std::string_view key, std::string_view value);
PprPresetMode parse_config_ppr_preset(std::string_view key, std::string_view value);
AutoOptMode parse_config_auto_opt(std::string_view key, std::string_view value);
EnvClass parse_config_env_class(std::string_view key, std::string_view value);
BackendPreference parse_config_backend_preference(std::string_view key, std::string_view value,
                                                  bool allow_auto = true);
FlashAttnMode parse_config_flash_attn_mode(std::string_view key, std::string_view value);
std::vector<int> parse_config_device_list(std::string_view key, std::string_view value);
std::string format_config_device_list(const std::vector<int> & devices);
std::vector<float> parse_config_tensor_split(std::string_view key, std::string_view value);
HeteroVramPolicy parse_config_hetero_vram_policy(std::string_view key, std::string_view value);
HeteroColdCpuMode parse_config_hetero_cold_cpu(std::string_view key, std::string_view value);
HeteroHsTieringMode parse_config_hetero_hs_tiering(std::string_view key, std::string_view value);
KvOffloadMode parse_config_kv_offload_mode(std::string_view key, std::string_view value);
KvB2ExecMode parse_config_kv_b2_exec_mode(std::string_view key, std::string_view value);
KvB3ColdDtype parse_config_kv_b3_cold_dtype(std::string_view key, std::string_view value);
KvB3SummaryDtype parse_config_kv_b3_summary_dtype(std::string_view key, std::string_view value);
KvB3WarmDtype parse_config_kv_b3_warm_dtype(std::string_view key, std::string_view value);
KvStreamingGranularity parse_config_kv_streaming_granularity(std::string_view key, std::string_view value);
AsyncOverlapMode parse_config_async_overlap_mode(std::string_view key, std::string_view value);

struct MultiGpuCandidate {
    int device_index = 0;
    std::uint64_t usable_vram_bytes = 0;
    double mem_bandwidth_gbps = 0.0; // 0 = unknown (fallback to VRAM share)
    std::uint32_t compute_units = 0;
    DeviceTopologyClass topology = DeviceTopologyClass::discrete_gpu;
};

struct MultiGpuSplitPlan {
    std::vector<float> weights; // normalized to sum == 1.0 across active devices
    std::vector<bool> active;   // false when an extreme weak card is excluded
    std::string reason;
};

// Joint VRAM + effective bandwidth layer-split weight calculator for heterogeneous multi-GPU
// (equal split on homogeneous GPUs; excludes weak_igpu or cards < 20% peak bandwidth).
MultiGpuSplitPlan compute_auto_multi_gpu_split(const std::vector<MultiGpuCandidate> & candidates);

// Resolves a primary environment variable paired with a legacy alias (e.g. PPR_CS_BUDGET
// and PPR_VRAM_CS_BUDGET). If both are set to different valid values, fails closed.
std::optional<std::uint64_t> parse_optional_u64_env_with_alias(const char * primary_env,
                                                               const char * alias_env,
                                                               std::uint64_t min_val,
                                                               std::uint64_t max_val);

struct ProfileMatchSpec {
    std::string source_file;
    std::optional<std::string> arch;
    std::optional<std::size_t> layers;
    std::optional<std::size_t> experts;
    std::optional<std::size_t> top_k;
    std::optional<EnvClass> env_class;
    std::optional<BackendPreference> backend;
    std::optional<DeviceTopologyClass> topology;

    bool empty() const noexcept;
};

struct ProfileValidationContext {
    std::optional<std::string> arch;
    std::optional<std::size_t> layers;
    std::optional<std::size_t> experts;
    std::optional<std::size_t> top_k;
    std::optional<EnvClass> env_class;
    std::optional<BackendPreference> backend;
    std::optional<DeviceTopologyClass> topology;
};

// Parses a profile-match-* key (with leading "--") into spec.
// Returns true if key is a recognized profile-match-* key, false if not a profile-match-* key.
// Throws ppr::Error on unknown profile-match-* keys or invalid values.
bool parse_profile_match_option(ProfileMatchSpec & spec, std::string_view key, std::string_view value);

// Validates every ProfileMatchSpec independently against ctx (never shadowed by later files).
// Fails closed immediately with exact file path, key, expected and actual values on any mismatch.
void validate_profile_matches(const std::vector<ProfileMatchSpec> & matches,
                              const ProfileValidationContext & ctx);

// Lists top-level *.cfg regular files (excluding dotfiles) in strict ASCII lexicographical order.
// Fails closed if dir_path is missing/non-directory/unreadable or exceeds kMaxConfigDirFiles.
std::vector<std::filesystem::path> list_config_dir_files(const std::filesystem::path & dir_path);

// Loads and parses one CFG01-compliant key=value config file (<= kMaxConfigFileBytes).
// Rejects per-file duplicate canonical keys, unknown keys, malformed lines, and placeholders.
void load_config_file(const std::filesystem::path & path,
                      const std::function<bool(std::string_view key, std::string_view value)> & on_option,
                      ProfileMatchSpec * match_out = nullptr);

struct RuntimeOptions {
    // Master Type 2a auto-preset toggle (decoupled from Type 2b safety guards like desktop_vram_guard).
    std::optional<AutoOptMode> auto_opt;

    // Multi-backend & multi-GPU device selection (HIP/Vulkan/CUDA/CPU)
    std::optional<BackendPreference> backend;
    std::optional<std::vector<int>> devices;       // empty = auto, else unique indices 0..63 (e.g. 0 or 0,1)
    std::optional<std::vector<float>> tensor_split; // Type 3 explicit multi-GPU layer split weights
    std::optional<FlashAttnMode> flash_attn;

    // I/O engine & hugepage pretouch (Stage A + unbound O_DIRECT)
    std::optional<IoEngine> io_engine;
    std::optional<std::size_t> io_uring_qd;
    std::optional<IoDirectMode> io_uring_direct;
    std::optional<std::size_t> io_uring_direct_slots;
    std::optional<bool> cs_pretouch;

    // File-cache governance (Direction 1)
    std::optional<bool> expert_fadv_random;
    std::optional<bool> expert_fadv_dontneed;
    std::optional<std::string> nonexpert_pack;
    std::optional<bool> nonexpert_pack_madv_seq;

    // Prefill real-route optimizations (7.1-7.3)
    std::optional<PrefillCsRetain> prefill_cs_retain;
    std::optional<bool> prefill_double_buffer;
    std::optional<bool> prefill_coalesce_read;
    std::optional<bool> group_identity_check;

    // P0 concurrency & D2 scheduling (Direction 2)
    std::optional<std::size_t> p0_io_threads;
    std::optional<std::size_t> p0_max_rounds;
    std::optional<std::uint64_t> p0_coalesce_us;
    std::optional<std::size_t> p0_coalesce_min;
    std::optional<std::uint64_t> p0_tail_wait_us;
    std::optional<bool> sched_d21;
    std::optional<bool> p0_pause_p2;
    std::optional<bool> p2_cancel_roles;
    std::optional<bool> p2_role_ready;

    // Stage B1 BankClass unified SlotPool
    SlotPoolOptions slot_pool;

    // Stage C O_DIRECT prefetch (Type 3 opt-in)
    std::optional<bool> prefetch_direct;

    // Type C heterogeneous desktop VRAM avoidance (Type 2b safety guard: auto/on/off)
    std::optional<DesktopVramGuardMode> desktop_vram_guard;
    std::optional<double> desktop_vram_max_pct; // 0 = unset/default, else [50.0, 99.5]

    // AoS sidecar cache controls (v0.6.8)
    std::optional<std::string> aos_cache;  // "auto" | "off" | <path>
    std::optional<std::string> aos_verify; // "auto" | "full"

    // Type C heterogeneous runtime knobs (consolidated from PPR_HETERO_* env vars)
    std::optional<std::size_t> hetero_io_threads;          // 0 = auto, 1..16
    std::optional<HeteroVramPolicy> hetero_vram_policy;    // auto|freq|lru
    std::optional<HeteroColdCpuMode> hetero_cold_cpu;      // auto|on|off
    std::optional<int> hetero_cold_threads;                // 0 = auto, 1..64
    std::optional<HeteroHsTieringMode> hetero_hs_tiering;  // auto|on|off
    std::optional<bool> hetero_prefetch;                   // Type 3 opt-in (default 0)
    std::optional<std::size_t> hetero_max_promo_per_layer; // 0..64 (default 1)
    std::optional<std::uint16_t> hetero_promo_hysteresis;  // 0..1024 (default 2)
    std::optional<std::uint64_t> hetero_promo_grace;       // 0..100000 (default 2)
    std::optional<std::uint64_t> hetero_evict_cooldown;    // 0..100000 (default 4)
    std::optional<bool> hetero_uma_host_hs;                // Type 3 override (default 0)
    std::optional<bool> hetero_resident_mode;              // Direct resident layer mode: auto(true)|off(false), default true
    std::optional<bool> hetero_resident_routes;            // Route capture on resident layers: on(true)|off(false), default true
    std::optional<bool> hetero_adaptive_ubatch;            // Adaptive safe microbatch clamp: 1|0 (on|off), default true
    std::optional<std::uint64_t> hetero_driver_reserve;    // Per-GPU driver/misc VRAM reserve: 0 = auto, else explicit bytes

    // Tiered KV cache offload & spill configuration (single-source consolidated from PPR_KV_*)
    std::optional<KvOffloadMode> kv_offload_mode;
    std::optional<bool> kv_auto_exact; // Restrict auto planner to exact tiers only (L0 -> B1; no sparse/low-bit)
    std::optional<std::uint64_t> kv_ram_budget;
    std::optional<std::string> kv_disk_dir;
    std::optional<std::uint64_t> kv_disk_budget;
    std::optional<std::size_t> kv_disk_coalesce_mib;
    std::optional<std::size_t> kv_disk_min_tokens;
    std::optional<bool> kv_disk_flush_on_exit;
    std::optional<bool> kv_spill_direct_io;
    std::optional<std::size_t> kv_b1_cpu_layers;
    std::optional<KvB2ExecMode> kv_b2_exec_mode;
    std::optional<std::uint32_t> kv_b2_page_tokens;
    std::optional<std::size_t> kv_b2_bypass_tokens;
    std::optional<bool> kv_b2_sparse;
    std::optional<std::uint32_t> kv_b2_topk_pages;
    std::optional<std::uint32_t> kv_b2_sink_pages;
    std::optional<std::uint32_t> kv_b2_recent_pages;
    std::optional<KvB3ColdDtype> kv_b3_cold_dtype;
    std::optional<std::uint32_t> kv_b3_hot_pages;
    std::optional<KvB3SummaryDtype> kv_b3_summary_dtype;
    std::optional<std::uint32_t> kv_b3_warm_pages;
    std::optional<bool> kv_b3_warm_lag1;
    std::optional<KvB3WarmDtype> kv_b3_warm_dtype;

    // Native block-sparse Streaming KV (v0.6.9..v0.6.12 opt-in)
    std::optional<bool> kv_streaming;
    std::optional<KvStreamingGranularity> kv_streaming_granularity;
    std::optional<std::uint32_t> kv_streaming_cs_tokens;
    std::optional<double> kv_streaming_cs_ratio;
    std::optional<bool> stream_kv_profile;

    // v0.6.0 Elastic KV Tail-Borrowing (Phase 1 Opt-In: percentage config -> startup integer row boundary table)
    std::optional<ElasticKvBorrowMode> kv_elastic_borrow;
    std::optional<std::uint32_t> kv_elastic_floor_pct;
    std::optional<std::uint32_t> kv_elastic_step_pct;
    std::optional<std::uint32_t> kv_elastic_headroom_pct;
    std::optional<std::uint32_t> kv_elastic_reclaim_hyst_pct;
    std::optional<std::uint32_t> kv_elastic_reclaim_hold_ms;

    std::optional<AsyncOverlapMode> async_overlap;
    std::optional<AsyncOverlapMode> async_h2d;
    // v0.6.2 Step 6: High-level one-shot presets (CLI > --config > --config-dir > env > preset > default)
    std::optional<PprPresetMode> ppr_preset;
    std::optional<bool> l1l2_antipingpong;
    std::optional<std::string> spec_adaptive_d;         // "auto" | "on" | "off"
    std::optional<std::string> spec_auto;               // v0.6.6: "off" | "auto" | "on" (startup auto speculative selection/chaining)
    std::optional<std::string> spec_concurrency_gate;   // v0.6.16: "auto" | "on" | "off" (multi-slot MoE speculative gating)
    std::optional<std::string> mixed_batch_prefill_cap; // v0.6.16: "auto" | "off" | "<positive_int>" (decode-priority mixed-batch prefill cap)
    std::optional<std::string> slot_sched_expert_aware; // "auto" | "on" | "off"
    std::optional<bool> pinned_sync;                    // HIP / verified CUDA ABI 3 pinned epoch sync

    // Parses one runtime option key (with leading "--", e.g. "--io-engine").
    // Returns true if key was recognized, false otherwise. Throws ppr::Error on invalid values.
    bool parse_option(std::string_view key, std::string_view value);
};

struct LayeredRuntimeOptions {
    RuntimeOptions options;
    // Canonical key name (without leading "--") -> winning .cfg file path
    std::unordered_map<std::string, std::string> source_files;

    bool parse_option_from_file(std::string_view key, std::string_view value, const std::string & file_path);
};

struct RuntimeConfigLayers {
    RuntimeOptions cli;
    LayeredRuntimeOptions files;      // Layer 5: explicit --config files (later overrides earlier)
    LayeredRuntimeOptions config_dir; // Layer 4: --config-dir files (ASCII lexicographical order)
    std::string config_dir_path;
    std::vector<std::string> loaded_files;
    std::vector<ProfileMatchSpec> profile_matches;
};

struct EnvClassificationInput {
    DeviceTopologyClass topology = DeviceTopologyClass::cpu_only;
    std::uint64_t total_free_vram_bytes = 0;         // Sum of effective free VRAM across selected discrete GPUs
    std::uint64_t non_expert_bytes = 0;              // Model resident non-expert bytes
    std::uint64_t estimated_kv_bytes = 0;            // Estimated KV cache bytes for actual n_ctx / KV quant / n_seq_max
    std::uint64_t compute_workspace_bytes = 0;       // Estimated compute reserve across selected GPUs
    std::uint64_t driver_misc_reserve_bytes = 0;     // Per-GPU driver misc reserve across selected GPUs
    std::uint64_t safety_headroom_bytes = 0;         // Per-GPU safety headroom across selected GPUs
    std::uint64_t model_expert_bytes = 0;            // E_total
    std::uint64_t host_mem_available_bytes = 0;      // Host available RAM
    std::optional<std::uint64_t> explicit_cs_budget_bytes; // Explicit --cs-budget cap if provided
    std::optional<std::uint64_t> explicit_hs_budget_bytes; // Explicit --hs-budget (0 disables Host HS)
};

struct EnvClassificationResult {
    EnvClass env_class = EnvClass::cpu_fallback;
    std::uint64_t net_expert_vram_bytes = 0;         // V_net
    double vram_coverage_ratio = 0.0;                // V_net / E_total
    bool host_hs_usable = false;
};

// Classifies the physical memory-domain environment (Type A / Type B / Type C / CPU):
//   strong_uma_gpu -> type_b
//   discrete_gpu   -> type_a if (V_net / E_total >= 0.80 || !host_hs_usable) else type_c
//   cpu_only/other -> cpu_fallback
EnvClassificationResult classify_runtime_env(const EnvClassificationInput & input) noexcept;

struct AutoPresetContext {
    bool enabled = false;
    EnvClass env_class = EnvClass::cpu_fallback;
    DeviceTopologyClass topology = DeviceTopologyClass::cpu_only;
    BackendPreference backend = BackendPreference::cpu;
    std::uint64_t host_mem_available_bytes = 0; // 0 = unknown
    std::uint64_t model_expert_bytes = 0;       // 0 = unknown
    std::size_t cpu_threads = 2;
    bool slot_pool_applicable = false;
    bool prefill_double_buffer_safe = false;
};

struct ResolvedRuntimeConfig {
    struct Provenance {
        AutoOptMode auto_opt = AutoOptMode::on;
        EnvClass detected_env = EnvClass::cpu_fallback;
        DeviceTopologyClass detected_topology = DeviceTopologyClass::cpu_only;
        BackendPreference detected_backend = BackendPreference::cpu;
        std::string config_dir;
        std::vector<std::string> loaded_files;
    } provenance;

    // Fully resolved runtime option values (CLI > file > config_dir > env > auto_preset > default).
    AutoOptMode auto_opt = AutoOptMode::on;
    BackendPreference backend = BackendPreference::auto_select;
    std::vector<int> devices;       // empty = auto
    std::vector<float> tensor_split; // empty = auto joint VRAM+bandwidth split
    FlashAttnMode flash_attn = FlashAttnMode::auto_select;

    IoEngine io_engine_requested = IoEngine::pread;
    IoEngine io_engine_effective = IoEngine::pread;
    std::size_t io_uring_qd = 32;
    IoDirectMode io_uring_direct = IoDirectMode::off;
    std::size_t io_uring_direct_slots = 0; // 0 when direct == off or auto min(qd, 8)
    bool cs_pretouch = false;

    bool expert_fadv_random = false;
    bool expert_fadv_dontneed = false;
    std::string nonexpert_pack;
    bool nonexpert_pack_madv_seq = false;

    PrefillCsRetain prefill_cs_retain = PrefillCsRetain::all;
    bool prefill_double_buffer = false;
    bool prefill_coalesce_read = false;
    bool group_identity_check = false;

    std::size_t p0_io_threads = 1;
    std::size_t p0_max_rounds = 1;
    std::uint64_t p0_coalesce_us = 0;
    std::size_t p0_coalesce_min = 0;
    std::uint64_t p0_tail_wait_us = 0;
    bool sched_d21 = false;
    bool p0_pause_p2 = false;
    bool p2_cancel_roles = false;
    bool p2_role_ready = false;

    bool slot_pool_enabled = false;
    std::vector<double> slot_class_weights;
    std::string slot_pool_stats_out;

    bool prefetch_direct = false;

    DesktopVramGuardMode desktop_vram_guard = DesktopVramGuardMode::auto_detect;
    double desktop_vram_max_pct = 0.0; // 0.0 = unset, else [50.0, 99.5]
    std::string aos_cache = "auto";
    std::string aos_verify = "auto";

    std::size_t hetero_io_threads = 0; // 0 = auto
    HeteroVramPolicy hetero_vram_policy = HeteroVramPolicy::lru;
    HeteroColdCpuMode hetero_cold_cpu = HeteroColdCpuMode::off;
    int hetero_cold_threads = 0; // 0 = auto
    HeteroHsTieringMode hetero_hs_tiering = HeteroHsTieringMode::off;
    bool hetero_prefetch = false;
    std::size_t hetero_max_promo_per_layer = 1;
    std::uint16_t hetero_promo_hysteresis = 2;
    std::uint64_t hetero_promo_grace = 2;
    std::uint64_t hetero_evict_cooldown = 4;
    bool hetero_uma_host_hs = false;
    bool hetero_resident_mode = true;
    bool hetero_resident_routes = true;
    bool hetero_adaptive_ubatch = true;
    std::uint64_t hetero_driver_reserve = 0;

    KvOffloadMode kv_offload_mode = KvOffloadMode::tier_a;
    bool kv_auto_exact = false; // Restrict --kv-offload-mode auto to exact tiers (L0 -> B1)
    std::optional<std::uint64_t> kv_ram_budget;
    std::string kv_disk_dir;
    std::uint64_t kv_disk_budget = 4ULL << 30;
    bool kv_disk_share_with_prompt_cache = false; // P2-3: set by llama-server when prompt_cache also uses disk arena
    std::size_t kv_disk_coalesce_mib = 64;
    std::size_t kv_disk_min_tokens = 256;
    bool kv_disk_flush_on_exit = false;
    bool kv_spill_direct_io = false;
    std::optional<std::size_t> kv_b1_cpu_layers; // nullopt = auto via VramPlacementPlanner
    KvB2ExecMode kv_b2_exec_mode = KvB2ExecMode::auto_select;
    std::uint32_t kv_b2_page_tokens = 64;
    std::size_t kv_b2_bypass_tokens = 0; // 0 = auto clamp(16384..32768)
    bool kv_b2_sparse = false;           // Opt-in per §1.2.5 (default off = exact all-pages)
    std::uint32_t kv_b2_topk_pages = 32; // Middle sealed pages selected per layer in sparse decode
    std::uint32_t kv_b2_sink_pages = 2;  // Always-kept initial Attention Sink pages
    std::uint32_t kv_b2_recent_pages = 4; // Always-kept recent sealed pages (+ writable tail)
    KvB3ColdDtype kv_b3_cold_dtype = KvB3ColdDtype::off; // Opt-in M3 mixed-precision cold pool
    std::uint32_t kv_b3_hot_pages = 0;   // 0 = auto (sink + recent + ceil(n_batch/page_tokens) + 4)
    KvB3SummaryDtype kv_b3_summary_dtype = KvB3SummaryDtype::f16; // f16 | q8_0 compact GPU summaries
    std::uint32_t kv_b3_warm_pages = 0;  // Route 2 (Opt-in, 0 = off): per-layer M3-2 Warm LRU capacity (recommended 32)
    bool kv_b3_warm_lag1 = false;        // Route 2 Stage 2B (Opt-in, default off): Step-0 sync + Step-1+ zero-split GPU Lag-1 Warm Cache
    KvB3WarmDtype kv_b3_warm_dtype = KvB3WarmDtype::auto_select;

    // Native block-sparse Streaming KV (v0.6.9..v0.6.12 opt-in)
    bool kv_streaming = false;
    KvStreamingGranularity kv_streaming_granularity = KvStreamingGranularity::low;
    std::uint32_t kv_streaming_cs_tokens = 32768;
    double kv_streaming_cs_ratio = 0.0;
    bool stream_kv_profile = false;

    // v0.6.0 Elastic KV Tail-Borrowing (Phase 1 Opt-In, default off)
    ElasticKvBorrowMode kv_elastic_borrow = ElasticKvBorrowMode::off;
    std::uint32_t kv_elastic_floor_pct = 20;
    std::uint32_t kv_elastic_step_pct = 5;
    std::uint32_t kv_elastic_headroom_pct = 5;
    std::uint32_t kv_elastic_reclaim_hyst_pct = 15;
    std::uint32_t kv_elastic_reclaim_hold_ms = 30000;

    AsyncOverlapMode async_overlap = AsyncOverlapMode::auto_select; // Master switch for v0.5.0 async overlap (off forces sync)
    AsyncOverlapMode async_h2d = AsyncOverlapMode::auto_select;     // Level-B deterministic async H2D (requires compile-time ggml-ext)
    PprPresetMode ppr_preset = PprPresetMode::none;                 // One-shot preset: none | exact | balanced | throughput
    bool l1l2_antipingpong = true;                                  // Step 1: L1<->L2 S3-FIFO anti-pingpong
    std::string spec_adaptive_d = "auto";                           // Step 4: auto | on | off
    std::string spec_auto = "off";                                  // v0.6.6: off | auto | on (balanced/throughput -> auto; exact -> off)
    std::string spec_concurrency_gate = "auto";                     // v0.6.16: auto | on | off (sparse MoE multi-slot spec gating)
    std::string mixed_batch_prefill_cap = "auto";                   // v0.6.16: auto | off | <N> (decode-priority mixed-batch prefill cap)
    std::string slot_sched_expert_aware = "off";                    // Step 5c: off | auto | on (default off)
    bool pinned_sync = false;                                       // HIP / CUDA ABI 3 pinned epoch sync

    // Provenance source per logical key (for O09 effective_config audit output).
    struct Sources {
        ConfigSource auto_opt = ConfigSource::default_value;
        ConfigSource backend = ConfigSource::default_value;
        ConfigSource device = ConfigSource::default_value;
        ConfigSource tensor_split = ConfigSource::default_value;
        ConfigSource flash_attn = ConfigSource::default_value;
        ConfigSource io_engine = ConfigSource::default_value;
        ConfigSource io_uring_qd = ConfigSource::default_value;
        ConfigSource io_uring_direct = ConfigSource::default_value;
        ConfigSource io_uring_direct_slots = ConfigSource::default_value;
        ConfigSource cs_pretouch = ConfigSource::default_value;
        ConfigSource expert_fadv_random = ConfigSource::default_value;
        ConfigSource expert_fadv_dontneed = ConfigSource::default_value;
        ConfigSource nonexpert_pack = ConfigSource::default_value;
        ConfigSource nonexpert_pack_madv_seq = ConfigSource::default_value;
        ConfigSource prefill_cs_retain = ConfigSource::default_value;
        ConfigSource prefill_double_buffer = ConfigSource::default_value;
        ConfigSource prefill_coalesce_read = ConfigSource::default_value;
        ConfigSource group_identity_check = ConfigSource::default_value;
        ConfigSource p0_io_threads = ConfigSource::default_value;
        ConfigSource p0_max_rounds = ConfigSource::default_value;
        ConfigSource p0_coalesce_us = ConfigSource::default_value;
        ConfigSource p0_coalesce_min = ConfigSource::default_value;
        ConfigSource p0_tail_wait_us = ConfigSource::default_value;
        ConfigSource sched_d21 = ConfigSource::default_value;
        ConfigSource p0_pause_p2 = ConfigSource::default_value;
        ConfigSource p2_cancel_roles = ConfigSource::default_value;
        ConfigSource p2_role_ready = ConfigSource::default_value;
        ConfigSource slot_pool = ConfigSource::default_value;
        ConfigSource slot_class_weights = ConfigSource::default_value;
        ConfigSource slot_pool_stats_out = ConfigSource::default_value;
        ConfigSource prefetch_direct = ConfigSource::default_value;
        ConfigSource desktop_vram_guard = ConfigSource::default_value;
        ConfigSource desktop_vram_max_pct = ConfigSource::default_value;
        ConfigSource aos_cache = ConfigSource::default_value;
        ConfigSource aos_verify = ConfigSource::default_value;
        ConfigSource hetero_io_threads = ConfigSource::default_value;
        ConfigSource hetero_vram_policy = ConfigSource::default_value;
        ConfigSource hetero_cold_cpu = ConfigSource::default_value;
        ConfigSource hetero_cold_threads = ConfigSource::default_value;
        ConfigSource hetero_hs_tiering = ConfigSource::default_value;
        ConfigSource hetero_prefetch = ConfigSource::default_value;
        ConfigSource hetero_max_promo_per_layer = ConfigSource::default_value;
        ConfigSource hetero_promo_hysteresis = ConfigSource::default_value;
        ConfigSource hetero_promo_grace = ConfigSource::default_value;
        ConfigSource hetero_evict_cooldown = ConfigSource::default_value;
        ConfigSource hetero_uma_host_hs = ConfigSource::default_value;
        ConfigSource hetero_resident_mode = ConfigSource::default_value;
        ConfigSource hetero_resident_routes = ConfigSource::default_value;
        ConfigSource hetero_adaptive_ubatch = ConfigSource::default_value;
        ConfigSource hetero_driver_reserve = ConfigSource::default_value;
        ConfigSource kv_offload_mode = ConfigSource::default_value;
        ConfigSource kv_auto_exact = ConfigSource::default_value;
        ConfigSource kv_ram_budget = ConfigSource::default_value;
        ConfigSource kv_disk_dir = ConfigSource::default_value;
        ConfigSource kv_disk_budget = ConfigSource::default_value;
        ConfigSource kv_disk_coalesce_mib = ConfigSource::default_value;
        ConfigSource kv_disk_min_tokens = ConfigSource::default_value;
        ConfigSource kv_disk_flush_on_exit = ConfigSource::default_value;
        ConfigSource kv_spill_direct_io = ConfigSource::default_value;
        ConfigSource kv_b1_cpu_layers = ConfigSource::default_value;
        ConfigSource kv_b2_exec_mode = ConfigSource::default_value;
        ConfigSource kv_b2_page_tokens = ConfigSource::default_value;
        ConfigSource kv_b2_bypass_tokens = ConfigSource::default_value;
        ConfigSource kv_b2_sparse = ConfigSource::default_value;
        ConfigSource kv_b2_topk_pages = ConfigSource::default_value;
        ConfigSource kv_b2_sink_pages = ConfigSource::default_value;
        ConfigSource kv_b2_recent_pages = ConfigSource::default_value;
        ConfigSource kv_b3_cold_dtype = ConfigSource::default_value;
        ConfigSource kv_b3_hot_pages = ConfigSource::default_value;
        ConfigSource kv_b3_summary_dtype = ConfigSource::default_value;
        ConfigSource kv_b3_warm_pages = ConfigSource::default_value;
        ConfigSource kv_b3_warm_lag1 = ConfigSource::default_value;
        ConfigSource kv_b3_warm_dtype = ConfigSource::default_value;
        ConfigSource kv_streaming = ConfigSource::default_value;
        ConfigSource kv_streaming_granularity = ConfigSource::default_value;
        ConfigSource kv_streaming_cs_tokens = ConfigSource::default_value;
        ConfigSource kv_streaming_cs_ratio = ConfigSource::default_value;
        ConfigSource stream_kv_profile = ConfigSource::default_value;
        ConfigSource kv_elastic_borrow = ConfigSource::default_value;
        ConfigSource kv_elastic_floor_pct = ConfigSource::default_value;
        ConfigSource kv_elastic_step_pct = ConfigSource::default_value;
        ConfigSource kv_elastic_headroom_pct = ConfigSource::default_value;
        ConfigSource kv_elastic_reclaim_hyst_pct = ConfigSource::default_value;
        ConfigSource kv_elastic_reclaim_hold_ms = ConfigSource::default_value;
        ConfigSource async_overlap = ConfigSource::default_value;
        ConfigSource async_h2d = ConfigSource::default_value;
        ConfigSource ppr_preset = ConfigSource::default_value;
        ConfigSource l1l2_antipingpong = ConfigSource::default_value;
        ConfigSource spec_adaptive_d = ConfigSource::default_value;
        ConfigSource spec_auto = ConfigSource::default_value;
        ConfigSource spec_concurrency_gate = ConfigSource::default_value;
        ConfigSource mixed_batch_prefill_cap = ConfigSource::default_value;
        ConfigSource slot_sched_expert_aware = ConfigSource::default_value;
        ConfigSource pinned_sync = ConfigSource::default_value;
    } sources;

    // Optional per-key winning file path (populated when source is config_dir or file).
    std::unordered_map<std::string, std::string> source_files;
    // Optional per-key reason (auto_preset derivation or runtime capability downgrade).
    std::unordered_map<std::string, std::string> reasons;

    // Converts back into a fully-populated RuntimeOptions snapshot (all fields set).
    RuntimeOptions to_options() const;

    // Serializes the top-level provenance section of O09 effective_config JSON.
    void write_provenance_json(std::ostream & out) const;

    // Serializes the runtime section of O09 effective_config JSON (requested/effective/source[/source_file][/reason]).
    void write_json(std::ostream & out) const;
};

// Unified minimum KV disk spill budget across CLI, env, config files, and KvSpillArena factory (P2-6).
inline constexpr std::uint64_t kMinKvDiskBudgetBytes = 16ULL << 20; // 16 MiB

// P2-2: Shared predicate for both plan_kv_auto and M3-2 KvB3ColdPageStore constructor
// so planner never assumes a disk backing that runtime will not create.
inline bool is_kv_b3_cold_disk_spill_active(const ResolvedRuntimeConfig & rt,
                                            std::uint64_t cold_ram_cap_bytes) noexcept {
    return !rt.kv_disk_dir.empty() &&
           cold_ram_cap_bytes > 0ULL &&
           rt.kv_disk_budget >= kMinKvDiskBudgetBytes;
}

// Resolves runtime options with strict 6-layer precedence:
//   CLI > file (--config) > config_dir (--config-dir) > env > auto_preset (--auto-opt) > default
// Validates all cross-field invariants fail-closed, and resolves io_engine=auto.
ResolvedRuntimeConfig resolve_runtime_config(const RuntimeConfigLayers & layers,
                                             const AutoPresetContext & auto_ctx,
                                             bool resolve_io_backend = true);

// Backward-compatible 2-layer resolver (CLI > file > env > default, auto_ctx disabled).
ResolvedRuntimeConfig resolve_runtime_config(const RuntimeOptions & cli_opts,
                                             const RuntimeOptions & file_opts,
                                             bool resolve_io_backend = true);

// Convenience resolver for a single explicit RuntimeOptions layer over env + defaults.
ResolvedRuntimeConfig resolve_runtime_config(const RuntimeOptions & explicit_opts,
                                             bool resolve_io_backend = true);

// P2-3 (Option A): Process-level runtime config layers populated by llama-server / llama-cli
// CLI pre-parser so server-context.cpp and libllama resolve the exact same 6-layer precedence:
//   CLI > --config > --config-dir > env > --ppr-preset > default.
void set_server_runtime_layers(const RuntimeConfigLayers & layers);
void clear_server_runtime_layers();
ResolvedRuntimeConfig resolve_server_runtime_config(bool resolve_io_backend = false);
ResolvedRuntimeConfig resolve_server_runtime_config(const AutoPresetContext & auto_ctx,
                                                    bool resolve_io_backend = true);

// Validates any profile-match-* specs recorded in active server runtime layers against ctx.
// Fails closed with ppr::Error on mismatch; no-op when no profile-match-* specs are loaded.
void validate_server_profile_matches(const ProfileValidationContext & ctx);

// Shared CLI pre-parser for llama-server and llama-cli (extracts PPR CLI flags before
// common_params_parse, respects `--` and upstream separate-value flags, skips config loading
// on `-h`/`--help`, collects profile-match-* specs, and builds router passthrough args).
struct PprCliPreprocessResult {
    std::vector<char *> filtered_argv;
    std::vector<std::string> router_passthrough;
    RuntimeConfigLayers layers;
    ResolvedRuntimeConfig boot_config;
    bool help_requested = false;
    bool has_ppr_cli_or_config = false;
};

PprCliPreprocessResult preprocess_ppr_cli_args(int argc, char ** argv, bool apply_server_layers = true);
const char * ppr_cli_usage_text() noexcept;
std::string format_ppr_boot_summary(const ResolvedRuntimeConfig & rt);

// P2-4 (Option A): Canonicalize PPR_HIP_PINNED_SYNC / PPR_CUDA_PINNED_SYNC to "1" / "0"
// from a resolved config before backend initialization so optional ggml-ext HIP/CUDA
// patches (which latch a process-wide boolean on first call) observe the exact resolved value
// regardless of case/spelling (e.g. TRUE/yes/on) or CLI/config/preset override.
void normalize_pinned_sync_env(const ResolvedRuntimeConfig & rt) noexcept;

// Thread-local scoped runtime options for the current linkage unit (ppr-source).
class ScopedLocalRuntimeOptions {
public:
    explicit ScopedLocalRuntimeOptions(RuntimeOptions options) noexcept;
    ~ScopedLocalRuntimeOptions() noexcept;
    ScopedLocalRuntimeOptions(const ScopedLocalRuntimeOptions &) = delete;
    ScopedLocalRuntimeOptions & operator=(const ScopedLocalRuntimeOptions &) = delete;

private:
    std::optional<RuntimeOptions> previous_;
};

const RuntimeOptions * active_local_runtime_options() noexcept;

// Merges two RuntimeOptions structs (`override_opts` fields win over `base` when set).
RuntimeOptions merge_runtime_options(const RuntimeOptions & base, const RuntimeOptions & override_opts);

// Returns active thread-local ScopedLocalRuntimeOptions if set, else merges ONLY explicitly
// configured options from server_runtime_layers_store() (config_dir < files < cli), keeping
// unset options as std::nullopt so auto-probe / auto-opt / env-only budgets remain intact
// across DSO boundaries (Linux, macOS Mach-O, Windows DLL).
std::optional<RuntimeOptions> active_local_or_server_explicit_options() noexcept;

// OBS03: Safe /proc/self/io (or custom path) reader that returns std::nullopt
// when telemetry is unreadable or fields are missing, so callers emit UNKNOWN/null
// rather than crashing or faking zeros.
struct ProcessIoCounters {
    std::uint64_t rchar = 0;
    std::uint64_t read_bytes = 0;
};

std::optional<ProcessIoCounters> read_process_io(const char * path = "/proc/self/io") noexcept;

} // namespace ppr
