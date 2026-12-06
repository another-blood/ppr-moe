#pragma once

#include "ppr/batch_io.hpp"
#include "ppr/device_backend.hpp"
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

enum class LinearPredictorGateMode : std::uint8_t {
    auto_gate = 0,
    always_on = 1,
    always_off = 2,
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
const char * linear_predictor_gate_name(LinearPredictorGateMode mode) noexcept;
const char * auto_opt_mode_name(AutoOptMode mode) noexcept;
const char * env_class_name(EnvClass env_class) noexcept;
const char * backend_preference_name(BackendPreference backend) noexcept;
const char * flash_attn_mode_name(FlashAttnMode mode) noexcept;
const char * hetero_vram_policy_name(HeteroVramPolicy policy) noexcept;
const char * hetero_cold_cpu_mode_name(HeteroColdCpuMode mode) noexcept;
const char * hetero_hs_tiering_mode_name(HeteroHsTieringMode mode) noexcept;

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
double parse_config_double(std::string_view key, std::string_view value,
                           double min_val, double max_val);
IoEngine parse_config_io_engine(std::string_view key, std::string_view value);
IoDirectMode parse_config_io_direct_mode(std::string_view key, std::string_view value);
PrefillCsRetain parse_config_prefill_cs_retain(std::string_view key, std::string_view value);
LinearPredictorGateMode parse_config_gate_mode(std::string_view key, std::string_view value);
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

    // Stage C O_DIRECT prefetch + F12_g12e_lin linear predictor + dynamic auto-gating (Type 3 opt-in)
    std::optional<bool> prefetch_direct;
    std::optional<std::string> linear_predictor;
    std::optional<double> linear_predictor_tau;
    std::optional<std::size_t> linear_predictor_max_per_layer;
    std::optional<LinearPredictorGateMode> linear_predictor_gate;
    std::optional<std::size_t> linear_predictor_min_ctx;
    std::optional<double> linear_predictor_window_ratio;
    std::optional<double> linear_predictor_min_io_share;
    std::optional<std::size_t> linear_predictor_eval_steps;
    std::optional<double> linear_predictor_min_hit_rate;
    std::optional<std::string> linear_predictor_stats_out;
    // Heterogeneous SS -> HS prefetch bounds (opt-in)
    std::optional<std::size_t> ss_prefetch_max_inflight_mib; // 4..128 (default 24)
    std::optional<std::size_t> ss_prefetch_threads;          // 0=auto(1), 1..4

    // Type C heterogeneous desktop VRAM avoidance (Type 2b safety guard: auto/on/off)
    std::optional<DesktopVramGuardMode> desktop_vram_guard;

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

    // DATA16 optional store recovery budgets & OBS02 capture pool cap
    std::optional<std::uint64_t> store_recovery_ms;
    std::optional<std::size_t> store_recovery_scan_limit;
    std::optional<std::size_t> capture_queue_shards;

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
    std::string linear_predictor;
    double linear_predictor_tau = 0.80;
    std::size_t linear_predictor_max_per_layer = 6;
    LinearPredictorGateMode linear_predictor_gate = LinearPredictorGateMode::auto_gate;
    std::size_t linear_predictor_min_ctx = 1024;
    double linear_predictor_window_ratio = 2.2;
    double linear_predictor_min_io_share = 0.10;
    std::size_t linear_predictor_eval_steps = 64;
    double linear_predictor_min_hit_rate = 0.55;
    std::string linear_predictor_stats_out;
    std::size_t ss_prefetch_max_inflight_mib = 24;
    std::size_t ss_prefetch_threads = 0;

    DesktopVramGuardMode desktop_vram_guard = DesktopVramGuardMode::auto_detect;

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

    std::uint64_t store_recovery_ms = 500;
    std::size_t store_recovery_scan_limit = 4096;
    std::size_t capture_queue_shards = 8;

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
        ConfigSource linear_predictor = ConfigSource::default_value;
        ConfigSource linear_predictor_tau = ConfigSource::default_value;
        ConfigSource linear_predictor_max_per_layer = ConfigSource::default_value;
        ConfigSource linear_predictor_gate = ConfigSource::default_value;
        ConfigSource linear_predictor_min_ctx = ConfigSource::default_value;
        ConfigSource linear_predictor_window_ratio = ConfigSource::default_value;
        ConfigSource linear_predictor_min_io_share = ConfigSource::default_value;
        ConfigSource linear_predictor_eval_steps = ConfigSource::default_value;
        ConfigSource linear_predictor_min_hit_rate = ConfigSource::default_value;
        ConfigSource linear_predictor_stats_out = ConfigSource::default_value;
        ConfigSource ss_prefetch_max_inflight_mib = ConfigSource::default_value;
        ConfigSource ss_prefetch_threads = ConfigSource::default_value;
        ConfigSource desktop_vram_guard = ConfigSource::default_value;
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
        ConfigSource store_recovery_ms = ConfigSource::default_value;
        ConfigSource store_recovery_scan_limit = ConfigSource::default_value;
        ConfigSource capture_queue_shards = ConfigSource::default_value;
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

// OBS03: Safe /proc/self/io (or custom path) reader that returns std::nullopt
// when telemetry is unreadable or fields are missing, so callers emit UNKNOWN/null
// rather than crashing or faking zeros.
struct ProcessIoCounters {
    std::uint64_t rchar = 0;
    std::uint64_t read_bytes = 0;
};

std::optional<ProcessIoCounters> read_process_io(const char * path = "/proc/self/io") noexcept;

} // namespace ppr
