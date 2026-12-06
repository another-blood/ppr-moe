#include "replay_candidates.hpp"
#include "cli.hpp"
#include "ppr/cuda_device_backend.hpp"
#include "ppr/recovery.hpp"
#include "ppr/linear_predictor.hpp"
#include "ppr/route_predictor.hpp"
#include "ppr/expert_residency.hpp"
#include "ppr/runtime_config.hpp"
#include "ppr/startup_capacity.hpp"
#include "ppr/training.hpp"

#include "ggml-backend.h"
#if PPR_ON_DEMAND
#include "ggml-cpu.h"
#include "ppr/llama_ondemand.hpp"
#endif
#include "llama.h"
#if PPR_ON_DEMAND
static_assert(LLAMA_PPR_PARAMS_ABI == 3, "PPR llama adapter ABI mismatch; rebuild llama and ppr-replay in lockstep");
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <dlfcn.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#else
#include <link.h>
#endif
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <unordered_map>

namespace {

#if PPR_ON_DEMAND
bool env_flag_enabled(const char * name) {
    const char * value = std::getenv(name);
    if (!value || *value == '\0' || std::strcmp(value, "0") == 0) {
        return false;
    }
    if (std::strcmp(value, "1") == 0) {
        return true;
    }
    throw std::invalid_argument(std::string("invalid boolean env flag ") + name + " (expected 0 or 1)");
}
#endif

struct Settings {
    std::vector<llama_token> prompt;
    std::vector<llama_token> decode;
    int context = 256;
    int batch = 128;
    int ubatch = 128;
    int chunk = 128;
    int threads = 2;
    int n_gpu_layers = 0;
    llama_flash_attn_type flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    bool routes = true;
    bool logits = true;
    std::optional<bool> all_position_logits;
    llama_load_mode load_mode = LLAMA_LOAD_MODE_MMAP;
#if PPR_ON_DEMAND
    struct CapacitySources {
        ppr::ConfigSource budget = ppr::ConfigSource::default_value;
        ppr::ConfigSource slots = ppr::ConfigSource::default_value;
        ppr::ConfigSource cs_policy = ppr::ConfigSource::default_value;
        ppr::ConfigSource cs_budget = ppr::ConfigSource::default_value;
        ppr::ConfigSource cs_layer_slots = ppr::ConfigSource::default_value;
        ppr::ConfigSource prefetch = ppr::ConfigSource::default_value;
        ppr::ConfigSource prefetch_slots = ppr::ConfigSource::default_value;
        ppr::ConfigSource hs_budget = ppr::ConfigSource::default_value;
        ppr::ConfigSource memory_profile = ppr::ConfigSource::default_value;
        ppr::ConfigSource memory_budget = ppr::ConfigSource::default_value;
        ppr::ConfigSource memory_calibrated_bytes = ppr::ConfigSource::default_value;
        ppr::ConfigSource memory_reserve = ppr::ConfigSource::default_value;
    };

    std::size_t budget = 64 * 1024 * 1024;
    std::size_t slots = 0; // Default to the model's Top-K.
    ppr::ResidencyConfig cs;
    CapacitySources cap_sources;
    std::unordered_map<std::string, std::string> cap_source_files;
    ppr::RuntimeConfigLayers runtime_layers;
    std::vector<ppr::ProfileMatchSpec> profile_matches;
    ppr::ResolvedRuntimeConfig resolved_runtime;
    std::string effective_config_out;
    ppr::RecoveryLimits recovery;
    std::size_t prefetch = 0;
    std::optional<bool> prefetch_enabled;
    llama_ppr_capacity_params capacity{};
    std::string route_model;
    std::string weights, oracle, mlp;
    std::string training_store, stream, family;
    std::string dump_router_signals;
    ppr::TrainingPurpose purpose = ppr::TrainingPurpose::train;
#endif
};

#if PPR_ON_DEMAND
bool capacity_option(Settings & s, std::string_view key, std::string_view value,
                     ppr::ConfigSource source, std::string_view source_file = {}) {
    ppr::reject_config_placeholder(key, value);
    const auto record_cap_file = [&](const char * cap_key) {
        if ((source == ppr::ConfigSource::config_dir || source == ppr::ConfigSource::file) &&
            !source_file.empty()) {
            s.cap_source_files[cap_key] = std::string(source_file);
        } else {
            s.cap_source_files.erase(cap_key);
        }
    };
    if (key == "--budget") {
        s.budget = ppr::parse_integer<std::size_t>(value);
        s.capacity.expert_budget_explicit = true;
        s.cap_sources.budget = source;
        record_cap_file("budget");
    } else if (key == "--slots") {
        s.slots = ppr::parse_integer<std::size_t>(value);
        if (!s.slots) {
            throw std::invalid_argument("explicit Bank slots must be positive");
        }
        s.cap_sources.slots = source;
        record_cap_file("slots");
    } else if (key == "--cs-policy") {
        if (value == "single") {
            s.cs.policy = ppr::CsPolicy::single;
        } else if (value == "shared") {
            s.cs.policy = ppr::CsPolicy::shared;
        } else if (value == "fixed") {
            s.cs.policy = ppr::CsPolicy::fixed;
        } else {
            throw std::invalid_argument("unknown CS policy");
        }
        s.capacity.cs_policy_explicit = true;
        s.cap_sources.cs_policy = source;
        record_cap_file("cs-policy");
    } else if (key == "--cs-budget") {
        s.cs.budget = ppr::parse_integer<std::size_t>(value);
        s.capacity.cs_budget_explicit = true;
        s.cap_sources.cs_budget = source;
        record_cap_file("cs-budget");
    } else if (key == "--cs-layer-slots") {
        s.cs.layer_slots = ppr::parse_integer<std::size_t>(value);
        s.cap_sources.cs_layer_slots = source;
        record_cap_file("cs-layer-slots");
    } else if (key == "--prefetch-slots") {
        s.prefetch = ppr::parse_integer<std::size_t>(value);
        s.capacity.prefetch_slots_explicit = true;
        s.cap_sources.prefetch_slots = source;
        record_cap_file("prefetch-slots");
    } else if (key == "--prefetch" && (value == "0" || value == "1")) {
        s.prefetch_enabled = value == "1";
        s.cap_sources.prefetch = source;
        record_cap_file("prefetch");
    } else if (key == "--hs-budget") {
        s.capacity.hs_budget_bytes = ppr::parse_integer<std::size_t>(value);
        s.capacity.hs_budget_explicit = true;
        s.cap_sources.hs_budget = source;
        record_cap_file("hs-budget");
    } else if (key == "--memory-profile") {
        s.capacity.profile = static_cast<int32_t>(ppr::parse_memory_profile(value));
        s.cap_sources.memory_profile = source;
        record_cap_file("memory-profile");
    } else if (key == "--memory-budget") {
        s.capacity.host_limit_bytes = ppr::parse_integer<std::size_t>(value);
        if (!s.capacity.host_limit_bytes) {
            throw std::invalid_argument("explicit host budget must be positive");
        }
        s.cap_sources.memory_budget = source;
        record_cap_file("memory-budget");
    } else if (key == "--memory-calibrated-bytes") {
        s.capacity.calibrated_bytes = ppr::parse_integer<std::size_t>(value);
        s.cap_sources.memory_calibrated_bytes = source;
        record_cap_file("memory-calibrated-bytes");
    } else if (key == "--memory-reserve") {
        s.capacity.reserve_bytes = ppr::parse_integer<std::size_t>(value);
        s.cap_sources.memory_reserve = source;
        record_cap_file("memory-reserve");
    } else if (key == "--effective-config-out") {
        s.effective_config_out = std::string(value);
    } else {
        if (source == ppr::ConfigSource::config_dir) {
            return s.runtime_layers.config_dir.parse_option_from_file(key, value, std::string(source_file));
        }
        if (source == ppr::ConfigSource::file) {
            return s.runtime_layers.files.parse_option_from_file(key, value, std::string(source_file));
        }
        return s.runtime_layers.cli.parse_option(key, value);
    }
    return true;
}

void load_capacity_config_file(Settings & s, const std::filesystem::path & path, ppr::ConfigSource source) {
    ppr::ProfileMatchSpec match;
    const std::string path_str = path.string();
    ppr::load_config_file(
        path,
        [&](std::string_view key, std::string_view value) {
            return capacity_option(s, key, value, source, path_str);
        },
        &match);
    s.runtime_layers.loaded_files.push_back(path_str);
    if (!match.empty()) {
        s.profile_matches.push_back(std::move(match));
    }
}

class ScopedEnvVar {
public:
    ScopedEnvVar(const char * name, const std::optional<std::string> & value) : name_(name) {
        if (const char * prev = std::getenv(name_)) {
            had_prev_ = true;
            prev_ = prev;
        }
        if (value.has_value()) {
            active_ = true;
            if (value->empty()) {
                ::unsetenv(name_);
            } else {
                ::setenv(name_, value->c_str(), 1);
            }
        }
    }
    ~ScopedEnvVar() noexcept {
        if (!active_) {
            return;
        }
        if (had_prev_) {
            ::setenv(name_, prev_.c_str(), 1);
        } else {
            ::unsetenv(name_);
        }
    }
    ScopedEnvVar(const ScopedEnvVar &) = delete;
    ScopedEnvVar & operator=(const ScopedEnvVar &) = delete;

private:
    const char * name_;
    bool active_ = false;
    bool had_prev_ = false;
    std::string prev_;
};
#endif

std::vector<llama_token> tokens(std::string_view input) {
    std::vector<llama_token> result;
    if (!input.empty()) {
        while (true) {
            const auto comma = input.find(',');
            const auto token = ppr::parse_integer<llama_token>(input.substr(0, comma));
            if (token < 0) {
                throw std::invalid_argument("negative input token ID");
            }
            result.push_back(token);
            if (comma == input.npos) {
                break;
            }
            input.remove_prefix(comma + 1);
        }
    }
    return result;
}

Settings settings(int argc, char ** argv) {
    Settings s;
    s.prompt = tokens(argv[3]);
    s.decode = tokens(argv[4]);
#if PPR_ON_DEMAND
    // Layer 3 (env): unified CS/HS budget env aliases (PPR_CS_BUDGET/PPR_VRAM_CS_BUDGET,
    // PPR_HS_BUDGET/PPR_HOST_HS_BUDGET). Later layers (config_dir, --config, CLI) override.
    if (const auto env_cs = ppr::parse_optional_u64_env_with_alias(
            "PPR_CS_BUDGET", "PPR_VRAM_CS_BUDGET", 0, std::numeric_limits<std::size_t>::max())) {
        s.cs.budget = static_cast<std::size_t>(*env_cs);
        s.capacity.cs_budget_explicit = true;
        s.cap_sources.cs_budget = ppr::ConfigSource::env;
    }
    if (const auto env_hs = ppr::parse_optional_u64_env_with_alias(
            "PPR_HS_BUDGET", "PPR_HOST_HS_BUDGET", 0, std::numeric_limits<std::size_t>::max())) {
        s.capacity.hs_budget_bytes = static_cast<std::size_t>(*env_hs);
        s.capacity.hs_budget_explicit = true;
        s.cap_sources.hs_budget = ppr::ConfigSource::env;
    }

    // Pass 1: collect --config-dir (single) and repeatable --config / --capacity-config (in CLI order).
    const char * config_dir = nullptr;
    std::vector<const char *> config_files;
    for (int i = 5; i < argc; i += 2) {
        if (i + 1 == argc) {
            throw std::invalid_argument("missing value for option: " + std::string(argv[i]));
        }
        const std::string_view flag(argv[i]);
        if (flag == "--config-dir") {
            if (config_dir) {
                throw std::invalid_argument("duplicate --config-dir option (only one conf.d directory is allowed)");
            }
            config_dir = argv[i + 1];
        } else if (flag == "--config" || flag == "--capacity-config") {
            config_files.push_back(argv[i + 1]);
        }
    }
    if (config_dir || !config_files.empty()) {
        // File-backed deployments default to the conservative deployment recipe unless overridden.
        s.capacity.profile = static_cast<int32_t>(ppr::MemoryProfile::conservative);
    }
    // Layer 4: --config-dir (ASCII lexicographical *.cfg order)
    if (config_dir) {
        ppr::reject_config_placeholder("--config-dir", config_dir);
        s.runtime_layers.config_dir_path = config_dir;
        for (const auto & file_path : ppr::list_config_dir_files(config_dir)) {
            load_capacity_config_file(s, file_path, ppr::ConfigSource::config_dir);
        }
    }
    // Layer 5: explicit --config files (left-to-right; later overrides earlier)
    for (const char * cfg_path : config_files) {
        ppr::reject_config_placeholder("--config", cfg_path);
        load_capacity_config_file(s, cfg_path, ppr::ConfigSource::file);
    }
#endif
    std::set<std::string> seen;
    for (int i = 5; i < argc; i += 2) {
        const std::string_view key = argv[i];
        if (i + 1 == argc) {
            throw std::invalid_argument("missing value for option: " + std::string(key));
        }
        const std::string_view value = argv[i + 1];
#if PPR_ON_DEMAND
        const std::string_view canon = ppr::canonical_config_key(key);
        if (canon != "--config" && !seen.insert(std::string(canon)).second) {
            throw std::invalid_argument("duplicate or conflicting option: " + std::string(key));
        }
#else
        if (!seen.insert(std::string(key)).second) {
            throw std::invalid_argument("missing or duplicate option: " + std::string(key));
        }
#endif
        if (key == "--ctx") {
            s.context = ppr::parse_integer<int>(value);
        } else if (key == "--batch") {
            s.batch = ppr::parse_integer<int>(value);
        } else if (key == "--ubatch") {
            s.ubatch = ppr::parse_integer<int>(value);
        } else if (key == "--chunk") {
            s.chunk = ppr::parse_integer<int>(value);
        } else if (key == "--threads") {
            s.threads = ppr::parse_integer<int>(value);
        } else if (key == "--n-gpu-layers" || key == "--ngl") {
            s.n_gpu_layers = ppr::parse_integer<int>(value);
#if !PPR_ON_DEMAND
        } else if (key == "--flash-attn" || key == "-fa") {
            if (value == "auto") {
                s.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
            } else if (value == "on" || value == "1") {
                s.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            } else if (value == "off" || value == "0") {
                s.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            } else {
                throw std::invalid_argument("unknown --flash-attn mode (expected auto, on, or off)");
            }
#endif
        } else if (key == "--routes" && (value == "0" || value == "1")) {
            s.routes = value == "1";
        } else if (key == "--logits" && (value == "0" || value == "1")) {
            s.logits = value == "1";
        } else if (key == "--all-position-logits" && (value == "0" || value == "1")) {
            s.all_position_logits = value == "1";
        } else if (key == "--load-mode") {
            if (value == "mmap") {
                s.load_mode = LLAMA_LOAD_MODE_MMAP;
            } else if (value == "none") {
#if !PPR_ON_DEMAND
                throw std::invalid_argument("--load-mode none is only supported in PPR on-demand build");
#else
                s.load_mode = LLAMA_LOAD_MODE_NONE;
#endif
            } else {
                throw std::invalid_argument("invalid --load-mode (expected mmap or none)");
            }
#if PPR_ON_DEMAND
        } else if (key == "--config" || key == "--capacity-config" || key == "--config-dir" ||
                   capacity_option(s, key, value, ppr::ConfigSource::cli)) {
            continue;
        } else if (key == "--prefetch-oracle") {
            s.oracle = value;
        } else if (key == "--prefetch-mlp") {
            s.mlp = value;
        } else if (key == "--predictor-weights") {
            s.weights = value;
        } else if (key == "--route-model") {
            s.route_model = value;
        } else if (key == "--training-store") {
            s.training_store = value;
        } else if (key == "--dump-router-signals") {
            s.dump_router_signals = value;
        } else if (key == "--route-stream") {
            s.stream = value;
        } else if (key == "--route-family") {
            s.family = value;
        } else if (key == "--route-purpose" && (value == "train" || value == "holdout")) {
            s.purpose = value == "train" ? ppr::TrainingPurpose::train : ppr::TrainingPurpose::holdout;
        } else if (key == "--recovery-attempts") {
            s.recovery.attempts = ppr::parse_integer<std::size_t>(value);
        } else if (key == "--recovery-tokens") {
            s.recovery.tokens = ppr::parse_integer<std::size_t>(value);
        } else if (key == "--recovery-bytes") {
            s.recovery.input_bytes = ppr::parse_integer<std::size_t>(value);
        } else if (key == "--recovery-ms") {
            s.recovery.time = std::chrono::milliseconds(ppr::parse_integer<int>(value));
#endif
        } else {
            throw std::invalid_argument("unknown or invalid option: " + std::string(key));
        }
    }
    if (s.prompt.empty() || s.context < 1 || s.batch < 1 || s.ubatch < 1 || s.chunk < 1 ||
        s.threads < 1 || s.threads > GGML_MAX_N_THREADS || s.batch > s.context || s.chunk > s.batch || s.ubatch > s.batch ||
        s.prompt.size() + s.decode.size() > static_cast<std::size_t>(s.context)) {
        throw std::invalid_argument("invalid context, batch, microbatch, chunk or input token count");
    }
    if (s.logits && s.all_position_logits.has_value() && !*s.all_position_logits) {
        throw std::invalid_argument("--logits 1 requires --all-position-logits 1");
    }
#if PPR_ON_DEMAND
    const bool automatic = s.capacity.profile != static_cast<int32_t>(ppr::MemoryProfile::manual);
    const bool is_gpu_offload = s.n_gpu_layers > 0;
    if ((!is_gpu_offload && s.cs.policy == ppr::CsPolicy::single && s.cs.budget && (!automatic || s.capacity.cs_policy_explicit)) ||
        (s.cs.layer_slots && s.cs.policy != ppr::CsPolicy::fixed) ||
        (!is_gpu_offload && s.cs.policy == ppr::CsPolicy::shared && !s.cs.budget && (!automatic || s.capacity.cs_budget_explicit))) {
        throw std::invalid_argument("shared CS requires --cs-budget; --cs-layer-slots applies to fixed CS");
    }
    // Preliminary CFG01 validation before opening the model; final auto-preset resolution runs
    // in run() once ExpertSource metadata and hardware topology are probed.
    ppr::AutoPresetContext prelim_ctx;
    prelim_ctx.enabled = false;
    s.resolved_runtime = ppr::resolve_runtime_config(s.runtime_layers, prelim_ctx, /*resolve_io_backend=*/true);
    {
        const auto req_be = s.resolved_runtime.backend;
        if (req_be == ppr::BackendPreference::cpu && s.n_gpu_layers > 0) {
            throw std::invalid_argument("--backend cpu cannot be combined with --n-gpu-layers > 0");
        }
        if (req_be != ppr::BackendPreference::auto_select && req_be != ppr::BackendPreference::cpu &&
            s.n_gpu_layers <= 0) {
            throw std::invalid_argument(
                std::string("--backend ") + ppr::backend_preference_name(req_be) +
                " requires --n-gpu-layers > 0");
        }
    }
    s.capacity.prefetch_enabled = s.prefetch_enabled.value_or(s.prefetch != 0);
    if (s.prefetch > 64 || (s.prefetch && !s.capacity.prefetch_enabled) ||
        (s.capacity.prefetch_enabled && !s.prefetch && !automatic && !s.capacity.hs_budget_explicit &&
         !s.resolved_runtime.slot_pool_enabled && s.resolved_runtime.auto_opt != ppr::AutoOptMode::on) ||
        (!s.weights.empty() && (!s.capacity.prefetch_enabled || s.route_model.empty()))) {
        throw std::invalid_argument("predictor weights require prefetch slots and a verified route model ID");
    }
    const bool oracle_next_layer_all = env_flag_enabled("PPR_ORACLE_NEXT_LAYER_ALL");
    const bool valid_oracle_slots = oracle_next_layer_all ? (s.prefetch >= 4 && s.prefetch <= 16) : (s.prefetch == 4);
    if ((!s.oracle.empty() || !s.mlp.empty()) &&
            ((!s.oracle.empty() && !valid_oracle_slots) || (!s.mlp.empty() && s.prefetch != 4) ||
             (!s.oracle.empty() && !s.mlp.empty()) ||
             !s.weights.empty() || !s.training_store.empty() || s.recovery.attempts ||
             (!s.mlp.empty() && s.route_model.empty()))) {
        throw std::invalid_argument("experimental replay requires valid prefetch slots, one candidate source and no recovery or training store");
    }
    const bool has_linear = !s.resolved_runtime.linear_predictor.empty();
    if (has_linear) {
        if (s.n_gpu_layers == 0 && !s.capacity.prefetch_enabled) {
            throw std::invalid_argument("--linear-predictor requires --prefetch 1 or --prefetch-slots > 0");
        }
        if (!s.weights.empty() || !s.oracle.empty() || !s.mlp.empty() || !s.training_store.empty() || s.recovery.attempts) {
            throw std::invalid_argument("--linear-predictor cannot be combined with legacy predictor/oracle/mlp/training/recovery");
        }
    }
    if ((!s.training_store.empty() && s.route_model.empty()) ||
        (s.stream.empty() != s.family.empty()) || (!s.stream.empty() && s.training_store.empty())) {
        throw std::invalid_argument("training storage requires a verified route model ID and paired stream/family for capture");
    }
#endif
    return s;
}

std::ofstream output(const std::filesystem::path & path) {
    std::ofstream result;
    result.exceptions(std::ios::failbit | std::ios::badbit);
    result.open(path, std::ios::out | std::ios::binary);
    return result;
}

template<class Value>
void json_array(std::ostream & out, const std::vector<Value> & values) {
    out << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i) {
            out << ',';
        }
        out << values[i];
    }
    out << ']';
}

using Io = std::optional<ppr::ProcessIoCounters>;

Io process_io() {
    return ppr::read_process_io("/proc/self/io");
}

void write_io(std::ostream & out, const Io & before, const Io & after) {
    if (before.has_value() && after.has_value()) {
        out << "\"process_rchar_delta\":" << after->rchar - before->rchar
            << ",\"process_read_bytes_delta\":" << after->read_bytes - before->read_bytes;
    } else {
        out << "\"process_rchar_delta\":null,\"process_read_bytes_delta\":null,\"process_io_status\":\"UNKNOWN\"";
    }
}

struct LayerRoute {
    std::vector<std::int32_t> ids;
    std::vector<float> weights;
    std::size_t id_tokens = 0;
    std::size_t weight_tokens = 0;
    std::size_t top_k = 0;
    bool expected_moe = false;
};

class RouteCapture {
public:
    RouteCapture(std::size_t layers, std::size_t experts, std::size_t top_k, bool weights,
                 std::vector<bool> moe_mask = {})
        : layers_(layers), experts_(experts), top_k_(top_k), weights_(weights),
          has_exact_mask_(moe_mask.size() == layers) {
        if (has_exact_mask_) {
            for (std::size_t i = 0; i < layers; ++i) {
                layers_[i].expected_moe = moe_mask[i];
            }
        }
    }

    enum class Completeness : std::uint8_t {
        complete = 0,
        missing_expected_moe = 1,
        incomplete_tokens = 2,
        no_moe_observed = 3,
    };

    struct CheckResult {
        Completeness status = Completeness::complete;
        std::size_t expected_moe_layers = 0;
        std::size_t observed_moe_layers = 0;
        std::size_t first_bad_layer = 0;
        std::size_t observed_tokens = 0;
    };

    // Validates route completeness against the model's expected MoE layer mask:
    // - Dense layers (!expected_moe) with 0 tokens are valid (nullopt in RoutePosition).
    // - Expected MoE layers with 0 tokens or id_tokens != count are flagged as incomplete.
    CheckResult check_complete(std::size_t count) const {
        CheckResult res{};
        for (std::size_t layer = 0; layer < layers_.size(); ++layer) {
            const auto & route = layers_[layer];
            if (has_exact_mask_) {
                if (!route.expected_moe) {
                    continue;
                }
                ++res.expected_moe_layers;
                if (route.id_tokens == 0) {
                    res.status = Completeness::missing_expected_moe;
                    res.first_bad_layer = layer;
                    res.observed_tokens = 0;
                    return res;
                }
                ++res.observed_moe_layers;
                if (route.id_tokens != count || (weights_ && route.weight_tokens != count)) {
                    res.status = Completeness::incomplete_tokens;
                    res.first_bad_layer = layer;
                    res.observed_tokens = route.id_tokens;
                    return res;
                }
            } else {
                if (route.id_tokens == 0) {
                    continue;
                }
                ++res.observed_moe_layers;
                if (route.id_tokens != count || (weights_ && route.weight_tokens != count)) {
                    res.status = Completeness::incomplete_tokens;
                    res.first_bad_layer = layer;
                    res.observed_tokens = route.id_tokens;
                    return res;
                }
            }
        }
        if (res.observed_moe_layers == 0 && (!has_exact_mask_ || res.expected_moe_layers > 0)) {
            res.status = Completeness::no_moe_observed;
        }
        return res;
    }

    static std::string describe_incomplete(const CheckResult & res, std::size_t expected_count) {
        switch (res.status) {
            case Completeness::complete:
                return {};
            case Completeness::missing_expected_moe:
                return "missing expected MoE layer " + std::to_string(res.first_bad_layer) +
                       " (0/" + std::to_string(expected_count) + " tokens observed)";
            case Completeness::incomplete_tokens:
                return "incomplete token count at MoE layer " + std::to_string(res.first_bad_layer) +
                       " (" + std::to_string(res.observed_tokens) + "/" + std::to_string(expected_count) + " tokens)";
            case Completeness::no_moe_observed:
                return "no MoE layers observed";
        }
        return "incomplete router observation";
    }

    bool is_position_complete(const ppr::RoutePosition & pos) const noexcept {
        if (pos.sites.size() != layers_.size()) {
            return false;
        }
        std::size_t observed = 0;
        for (std::size_t layer = 0; layer < layers_.size(); ++layer) {
            if (has_exact_mask_) {
                if (layers_[layer].expected_moe) {
                    if (!pos.sites[layer].has_value()) {
                        return false;
                    }
                    ++observed;
                }
            } else if (pos.sites[layer].has_value()) {
                ++observed;
            }
        }
        return observed > 0 || (has_exact_mask_ && std::none_of(layers_.begin(), layers_.end(),
                                    [](const LayerRoute & r) { return r.expected_moe; }));
    }

    ppr::RoutePosition position(std::size_t first, std::size_t count, std::size_t index,
                                ppr::RoutePhase phase) const {
        ppr::RoutePosition value{first + index, phase, {}};
        value.sites.resize(layers_.size());
        if (!failure_) {
            for (std::size_t layer = 0; layer < layers_.size(); ++layer) {
                const auto & route = layers_[layer];
                if (has_exact_mask_ && !route.expected_moe) {
                    continue; // Dense layer intentionally remains std::nullopt.
                }
                const std::size_t k = route.top_k ? route.top_k : top_k_;
                if (route.id_tokens == count && k > 0) {
                    const auto begin = route.ids.begin() + index * k;
                    value.sites[layer].emplace(begin, begin + k);
                }
            }
        }
        return value;
    }

    using ObserveSite = std::function<void(std::size_t, const ppr::ExpertSet &)>;
    void observe_site(ObserveSite observe) { observe_ = std::move(observe); }
    void allow_site_observation(bool enabled) { observe_enabled_ = enabled; }

    void reset() {
        for (auto & route : layers_) {
            route.ids.clear();
            route.weights.clear();
            route.id_tokens = route.weight_tokens = 0;
            route.top_k = 0;
        }
        failure_ = {};
    }

    void check_failure() const {
        if (failure_) {
            std::rethrow_exception(failure_);
        }
    }

#if PPR_ON_DEMAND
    static void ppr_observer(uint64_t first_pos, size_t n_tokens, size_t layer, size_t top_k,
                             const int32_t * ids, const float * weights, void * userdata) noexcept {
        (void) first_pos;
        auto & self = *static_cast<RouteCapture *>(userdata);
        if (self.failure_) {
            return;
        }
        try {
            self.record_ppr(n_tokens, layer, top_k, ids, weights);
        } catch (...) {
            self.failure_ = std::current_exception();
        }
    }
#else
    static bool callback(ggml_tensor * tensor, bool ask, void * userdata) noexcept {
        auto & self = *static_cast<RouteCapture *>(userdata);
        if (self.failure_) {
            return !ask;
        }
        try {
            return self.capture(tensor, ask);
        } catch (...) {
            self.failure_ = std::current_exception();
            return !ask;
        }
    }
#endif

    std::size_t write(std::ostream & out, const llama_token * input, std::size_t position, std::size_t count) const {
        if (failure_) {
            std::rethrow_exception(failure_);
        }
        const auto chk = check_complete(count);
        if (chk.status != Completeness::complete) {
            throw std::runtime_error("incomplete router observation: " + describe_incomplete(chk, count));
        }
        std::size_t nonfinite = 0;
        for (std::size_t i = 0; i < count; ++i) {
            for (std::size_t layer = 0; layer < layers_.size(); ++layer) {
                const auto & route = layers_[layer];
                if (route.id_tokens == 0) {
                    continue;
                }
                const std::size_t k = route.top_k ? route.top_k : top_k_;
                out << "{\"position\":" << position + i << ",\"token\":" << input[i]
                    << ",\"layer\":" << layer << ",\"ids\":[";
                for (std::size_t rank = 0; rank < k; ++rank) {
                    out << (rank ? "," : "") << route.ids[i * k + rank];
                }
                out << "],\"weights\":[";
                if (weights_) {
                    for (std::size_t rank = 0; rank < k; ++rank) {
                        const float weight = route.weights[i * k + rank];
                        out << (rank ? "," : "");
                        if (std::isfinite(weight)) {
                            out << weight;
                        } else {
                            ppr::json_string(out, std::isnan(weight) ? "nan" : weight > 0 ? "+inf" : "-inf");
                            ++nonfinite;
                        }
                    }
                }
                out << "]}\n";
            }
        }
        return nonfinite;
    }

private:
#if PPR_ON_DEMAND
    void record_ppr(std::size_t count, std::size_t layer, std::size_t top_k,
                    const std::int32_t * ids, const float * weights) {
        if (!observe_enabled_) {
            return;
        }
        if (layer >= layers_.size()) {
            throw std::runtime_error("invalid router layer");
        }
        if (top_k == 0 || top_k > top_k_ || count == 0 || !ids) {
            throw std::runtime_error("unexpected router observer payload");
        }
        if (weights_ && !weights) {
            throw std::runtime_error("missing router weights in observer");
        }
        auto & route = layers_[layer];
        if (route.top_k == 0) {
            route.top_k = top_k;
        } else if (route.top_k != top_k) {
            throw std::runtime_error("inconsistent router top_k within layer");
        }
        const std::size_t n = count * top_k;
        for (std::size_t i = 0; i < n; ++i) {
            const auto id = ids[i];
            if (id < 0 || static_cast<std::size_t>(id) >= experts_) {
                throw std::runtime_error("router expert ID outside model");
            }
            route.ids.push_back(id);
        }
        route.id_tokens += count;
        if (weights_) {
            route.weights.insert(route.weights.end(), weights, weights + n);
            route.weight_tokens += count;
        }
        if (observe_enabled_ && observe_ && count == 1) {
            observe_(layer, {route.ids.end() - top_k, route.ids.end()});
        }
    }
#else
    bool capture(ggml_tensor * tensor, bool ask) {
        constexpr std::string_view argsort = "ffn_moe_argsort-";
        constexpr std::string_view normalized = "ffn_moe_weights_norm-";
        constexpr std::string_view scaled = "ffn_moe_weights_scaled-";
        std::string_view name(ggml_get_name(tensor));
        const bool ids = name.substr(0, argsort.size()) == argsort;
        if (!ids && !weights_) {
            return false;
        }
        const bool scaled_weights = name.substr(0, scaled.size()) == scaled;
        const auto prefix = ids ? argsort : scaled_weights ? scaled : normalized;
        if (name.substr(0, prefix.size()) != prefix) {
            return false;
        }
        name.remove_prefix(prefix.size());
        // GGML propagates names to views, adding a suffix such as " (reshaped)".
        if (name.empty() || name.find_first_not_of("0123456789") != name.npos) {
            return false;
        }
        const auto layer = ppr::parse_integer<std::size_t>(name);
        if (layer >= layers_.size()) {
            throw std::runtime_error("invalid router layer");
        }
        if (ask) {
            return true;
        }

        const int64_t count = tensor->ne[scaled_weights ? 2 : 1];
        const int64_t actual_ranks = scaled_weights ? tensor->ne[1] : tensor->ne[0];
        const auto stride_rank = tensor->nb[scaled_weights ? 1 : 0];
        const auto stride_token = tensor->nb[scaled_weights ? 2 : 1];
        const int64_t max_ranks = ids ? static_cast<int64_t>(experts_) : static_cast<int64_t>(top_k_);
        if (tensor->type != (ids ? GGML_TYPE_I32 : GGML_TYPE_F32) || count < 1 ||
            actual_ranks < 1 || actual_ranks > max_ranks ||
            tensor->ne[0] != (scaled_weights ? 1 : actual_ranks) ||
            tensor->ne[1] != (scaled_weights ? actual_ranks : count) ||
            tensor->ne[2] != (scaled_weights ? count : 1) || tensor->ne[3] != 1) {
            throw std::runtime_error("unexpected router tensor layout");
        }
        std::vector<unsigned char> bytes(ggml_nbytes(tensor));
        ggml_backend_tensor_get(tensor, bytes.data(), 0, bytes.size());
        auto & route = layers_[layer];
        const std::size_t k = ids ? std::min<std::size_t>(top_k_, static_cast<std::size_t>(actual_ranks))
                                  : static_cast<std::size_t>(actual_ranks);
        if (route.top_k == 0) {
            route.top_k = k;
        }
        if (scaled_weights && route.weight_tokens < static_cast<std::size_t>(count)) {
            throw std::runtime_error("scaled router weights missing normalized input");
        }
        const auto replace = scaled_weights ? route.weights.size() - count * k : 0;
        for (int64_t i = 0; i < count; ++i) {
            for (std::size_t rank = 0; rank < k; ++rank) {
                const auto offset = i * stride_token + rank * stride_rank;
                if (offset > bytes.size() || bytes.size() - offset < 4) {
                    throw std::runtime_error("router stride outside tensor");
                }
                if (ids) {
                    std::int32_t id;
                    std::memcpy(&id, bytes.data() + offset, sizeof(id));
                    if (id < 0 || static_cast<std::size_t>(id) >= experts_) {
                        throw std::runtime_error("router expert ID outside model");
                    }
                    route.ids.push_back(id);
                } else {
                    float weight;
                    std::memcpy(&weight, bytes.data() + offset, sizeof(weight));
                    if (scaled_weights) {
                        route.weights[replace + i * k + rank] = weight;
                    } else {
                        route.weights.push_back(weight);
                    }
                }
            }
        }
        if (ids) {
            route.id_tokens += count;
            if (observe_enabled_ && observe_ && count == 1) {
                observe_(layer, {route.ids.end() - k, route.ids.end()});
            }
        } else if (!scaled_weights) {
            route.weight_tokens += count;
        }
        return true;
    }
#endif

    std::vector<LayerRoute> layers_;
    std::size_t experts_;
    std::size_t top_k_;
    bool weights_;
    bool has_exact_mask_ = false;
    ObserveSite observe_;
    bool observe_enabled_ = true;
    std::exception_ptr failure_;
};

#ifndef __APPLE__
int library_path(dl_phdr_info * library, std::size_t, void * userdata) {
    const std::filesystem::path path(library->dlpi_name);
    const auto name = path.filename().string();
    if (name.rfind("libllama.", 0) == 0 || name.rfind("libggml", 0) == 0) {
        static_cast<std::vector<std::string> *>(userdata)->push_back(path.string());
    }
    return 0;
}
#endif

void write_libraries(std::ostream & out) {
    std::vector<std::string> libraries;
#ifdef __APPLE__
    const std::uint32_t img_count = _dyld_image_count();
    for (std::uint32_t i = 0; i < img_count; ++i) {
        const char * img = _dyld_get_image_name(i);
        if (!img) {
            continue;
        }
        const std::filesystem::path path(img);
        const auto name = path.filename().string();
        if (name.rfind("libllama.", 0) == 0 || name.rfind("libggml", 0) == 0) {
            libraries.push_back(path.string());
        }
    }
#else
    dl_iterate_phdr(library_path, &libraries);
#endif
    out << '[';
    for (std::size_t i = 0; i < libraries.size(); ++i) {
        if (i) {
            out << ',';
        }
        ppr::json_string(out, libraries[i]);
    }
    out << ']';
}

#if PPR_ON_DEMAND
struct LinearPredictorRunner {
    ppr::LinearPredictor predictor;
    std::unique_ptr<ppr::PrefetchGateController> gate;
    llama_context * ctx = nullptr;
    std::size_t layers = 0;
    std::size_t experts = 0;
    std::size_t max_per_layer = 6;
    std::size_t max_requests = 64;
    float logit_tau = 0.0f;
    std::uint64_t current_pos = 0;
    std::uint64_t revision = 0;
    std::uint64_t prev_prepare_decode_ns = 0;
    std::uint64_t prev_comp_ns = 0;
    std::uint64_t total_predict_ns = 0;
    std::uint64_t predict_calls = 0;
    std::uint64_t submitted_batches = 0;

    std::vector<float> z_embd;
    std::vector<float> cur_g;
    std::vector<float> prev_g;
    std::vector<float> x_in;
    std::vector<float> out_logits;
    std::vector<std::int32_t> sel_ids;
    std::vector<std::vector<std::int32_t>> pending_layer;
    std::vector<llama_ppr_prediction> reqs;

    std::chrono::steady_clock::time_point t_step_start{};
    std::chrono::steady_clock::time_point t_last_moe_out{};
    std::chrono::steady_clock::time_point t_cur_logits{};
    double sum_attn_ms = 0.0;
    double sum_moe_ms = 0.0;
    std::size_t layers_timed = 0;
    std::uint64_t cb_eval_tokens = 0;
    bool in_decode = false;
    bool cb_eval_enabled = false;

    void init(const std::string & weights_path, const std::string & model_path,
              std::size_t n_layers, std::size_t n_experts, std::size_t n_embd,
              const ppr::ResolvedRuntimeConfig & cfg) {
        layers = n_layers;
        experts = n_experts;
        max_per_layer = cfg.linear_predictor_max_per_layer;
        const double tau = std::clamp(cfg.linear_predictor_tau, 1e-4, 1.0 - 1e-4);
        logit_tau = static_cast<float>(std::log(tau / (1.0 - tau)));

        predictor.load_weights(weights_path, layers, experts, n_embd);
        predictor.open_model_embeddings(model_path);

        ppr::PrefetchGateConfig gcfg;
        gcfg.mode = cfg.linear_predictor_gate;
        gcfg.distance = predictor.distance();
        gcfg.min_ctx = cfg.linear_predictor_min_ctx;
        gcfg.window_ratio = cfg.linear_predictor_window_ratio;
        gcfg.min_io_share = cfg.linear_predictor_min_io_share;
        gcfg.eval_steps = cfg.linear_predictor_eval_steps;
        gcfg.min_hit_rate = cfg.linear_predictor_min_hit_rate;
        gcfg.default_p2_expert_ms = cfg.prefetch_direct ? 1.2 : 4.4;
        gate = std::make_unique<ppr::PrefetchGateController>(gcfg);

        z_embd.assign(predictor.rank(), 0.0f);
        cur_g.assign(experts, 0.0f);
        prev_g.assign(experts, 0.0f);
        x_in.assign(predictor.input_dim(), 0.0f);
        out_logits.assign(experts, 0.0f);
        sel_ids.assign(max_per_layer, 0);
        pending_layer.assign(layers, {});
        reqs.reserve(64);
    }

    void attach(llama_context * context, std::size_t pf_slots) {
        ctx = context;
        max_requests = std::min<std::size_t>(std::max<std::size_t>(1, pf_slots), 64);
    }

    void begin_turn_decode(std::size_t kv_len) {
        if (ctx) {
            llama_ppr_expert_stats exp{};
            llama_ppr_sched_stats sched{};
            if (llama_ppr_get_expert_stats(ctx, &exp)) {
                prev_prepare_decode_ns = exp.prepare_decode_ns;
            }
            if (llama_ppr_get_sched_stats(ctx, &sched)) {
                prev_comp_ns = sched.p0_pass1_comp_ns + sched.p0_pass2_comp_ns;
            }
        }
        if (gate) {
            gate->begin_turn_decode(kv_len);
        }
    }

    void begin_decode_token(std::uint64_t pos, llama_token token_id) {
        current_pos = pos;
        in_decode = true;
        cb_eval_enabled = (gate != nullptr) && gate->wants_layer_timing(static_cast<std::size_t>(pos));
        if (cb_eval_enabled) {
            ++cb_eval_tokens;
        }
        sum_attn_ms = 0.0;
        sum_moe_ms = 0.0;
        layers_timed = 0;
        t_step_start = std::chrono::steady_clock::now();
        t_last_moe_out = t_step_start;
        t_cur_logits = t_step_start;
        for (auto & v : pending_layer) {
            v.clear();
        }
        if (!gate || !gate->active() || !ctx) {
            return;
        }
        const auto tp0 = std::chrono::steady_clock::now();
        predictor.project_token(static_cast<std::int32_t>(token_id), z_embd.data());
        predictor.predict_l0(z_embd.data(), out_logits.data());
        const std::size_t n_sel = ppr::LinearPredictor::select_top_above(
            out_logits.data(), experts, logit_tau, max_per_layer, sel_ids.data());
        const auto tp1 = std::chrono::steady_clock::now();
        total_predict_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(tp1 - tp0).count());
        ++predict_calls;

        pending_layer[0].assign(sel_ids.data(), sel_ids.data() + n_sel);
        reqs.clear();
        for (const auto eid : pending_layer[0]) {
            if (reqs.size() >= max_requests) {
                break;
            }
            reqs.push_back({current_pos, 0U, eid});
        }
        if (!reqs.empty()) {
            llama_ppr_replace_predictions(ctx, ++revision, reqs.data(), reqs.size());
            ++submitted_batches;
        }
    }

    void end_decode_token(std::size_t kv_len) {
        const bool attn_measured = cb_eval_enabled && (layers_timed > 0);
        in_decode = false;
        cb_eval_enabled = false;
        if (!gate || !ctx) {
            return;
        }
        llama_ppr_expert_stats exp{};
        llama_ppr_sched_stats sched{};
        llama_ppr_prefetch_stats pf{};
        (void) llama_ppr_get_expert_stats(ctx, &exp);
        (void) llama_ppr_get_sched_stats(ctx, &sched);
        (void) llama_ppr_get_prefetch_stats(ctx, &pf);
        const std::uint64_t wait_ns = exp.prepare_decode_ns >= prev_prepare_decode_ns
            ? (exp.prepare_decode_ns - prev_prepare_decode_ns) : 0;
        prev_prepare_decode_ns = exp.prepare_decode_ns;
        const std::uint64_t cur_comp_ns = sched.p0_pass1_comp_ns + sched.p0_pass2_comp_ns;
        const std::uint64_t comp_ns = cur_comp_ns >= prev_comp_ns ? (cur_comp_ns - prev_comp_ns) : 0;
        prev_comp_ns = cur_comp_ns;

        const double denom = layers_timed > 0 ? static_cast<double>(layers_timed)
                                              : static_cast<double>(std::max<std::size_t>(1, layers));
        const double attn_per_l = attn_measured ? (sum_attn_ms / denom) : 0.0;
        const double comp_per_l = (static_cast<double>(comp_ns) * 1e-6) / denom;
        const double wait_per_l = (static_cast<double>(wait_ns) * 1e-6) / denom;

        const bool was_active = gate->active();
        const bool now_active = gate->observe_decode_token(
            kv_len, attn_per_l, comp_per_l, wait_per_l, pf.admitted, pf.hit_blocks, attn_measured);
        if (was_active && !now_active) {
            llama_ppr_replace_predictions(ctx, ++revision, nullptr, 0);
        }
    }

    static bool parse_layer_suffix(const char * name, const char * prefix, std::size_t prefix_len,
                                   std::size_t max_layers, std::size_t & out_layer) noexcept {
        if (std::strncmp(name, prefix, prefix_len) != 0) {
            return false;
        }
        const char * s = name + prefix_len;
        if (*s < '0' || *s > '9') {
            return false;
        }
        char * end = nullptr;
        const unsigned long v = std::strtoul(s, &end, 10);
        if (!end || *end != '\0' || v >= max_layers) {
            return false;
        }
        out_layer = static_cast<std::size_t>(v);
        return true;
    }

    static bool callback(ggml_tensor * t, bool ask, void * userdata) noexcept {
        auto & self = *static_cast<LinearPredictorRunner *>(userdata);
        if (!self.in_decode || !self.cb_eval_enabled || !t || !t->name[0]) {
            return !ask;
        }
        if (ask) {
            if (std::strncmp(t->name, "ffn_moe_", 8) != 0) {
                return false;
            }
            std::size_t layer = 0;
            return parse_layer_suffix(t->name, "ffn_moe_logits-", 15, self.layers, layer) ||
                   parse_layer_suffix(t->name, "ffn_moe_out-", 12, self.layers, layer);
        }
        if (t->ne[1] != 1 || t->ne[2] != 1) {
            return true;
        }
        std::size_t layer = 0;
        if (parse_layer_suffix(t->name, "ffn_moe_logits-", 15, self.layers, layer)) {
            const auto now = std::chrono::steady_clock::now();
            const auto prev_t = (layer == 0) ? self.t_step_start : self.t_last_moe_out;
            self.sum_attn_ms += std::chrono::duration<double, std::milli>(now - prev_t).count();

            if (!self.gate || !self.gate->active() || !self.ctx ||
                t->type != GGML_TYPE_F32 || static_cast<std::size_t>(t->ne[0]) != self.experts || !t->data) {
                self.t_cur_logits = std::chrono::steady_clock::now();
                return true;
            }
            try {
                const auto tp0 = std::chrono::steady_clock::now();
                ppr::LinearPredictor::standardize_logits(
                    static_cast<const float *>(t->data), self.cur_g.data(), self.experts);
                const std::size_t d = self.predictor.distance();
                const std::size_t target_l = layer + d;
                if (target_l < self.layers) {
                    std::memcpy(self.x_in.data(), self.cur_g.data(), self.experts * sizeof(float));
                    if (layer == 0) {
                        std::fill_n(self.x_in.data() + self.experts, self.experts, 0.0f);
                    } else {
                        std::memcpy(self.x_in.data() + self.experts, self.prev_g.data(), self.experts * sizeof(float));
                    }
                    std::memcpy(self.x_in.data() + 2 * self.experts, self.z_embd.data(),
                                self.predictor.rank() * sizeof(float));
                    self.predictor.predict_layer(target_l, self.x_in.data(), self.out_logits.data());
                    const std::size_t n_sel = ppr::LinearPredictor::select_top_above(
                        self.out_logits.data(), self.experts, self.logit_tau,
                        self.max_per_layer, self.sel_ids.data());
                    self.pending_layer[target_l].assign(self.sel_ids.data(), self.sel_ids.data() + n_sel);
                }
                self.prev_g.swap(self.cur_g);
                const auto tp1 = std::chrono::steady_clock::now();
                self.total_predict_ns += static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(tp1 - tp0).count());
                ++self.predict_calls;

                // Sliding window [max(0, layer) .. min(L-1, layer + d)] preserves current layer
                // before CpuExperts::evaluate(layer) runs, ordered nearest-first.
                self.reqs.clear();
                const std::size_t last_l = std::min<std::size_t>(self.layers - 1, layer + d);
                for (std::size_t tl = layer; tl <= last_l && self.reqs.size() < self.max_requests; ++tl) {
                    for (const auto eid : self.pending_layer[tl]) {
                        if (self.reqs.size() >= self.max_requests) {
                            break;
                        }
                        self.reqs.push_back({self.current_pos, static_cast<std::uint32_t>(tl), eid});
                    }
                }
                llama_ppr_replace_predictions(self.ctx, ++self.revision, self.reqs.data(), self.reqs.size());
                ++self.submitted_batches;
            } catch (...) {
                // Speculative prediction failure must never abort inference.
            }
            // Start MoE interval AFTER predictor & replace_predictions (ISSUE-01).
            self.t_cur_logits = std::chrono::steady_clock::now();
            return true;
        }
        if (parse_layer_suffix(t->name, "ffn_moe_out-", 12, self.layers, layer)) {
            const auto now = std::chrono::steady_clock::now();
            self.sum_moe_ms += std::chrono::duration<double, std::milli>(now - self.t_cur_logits).count();
            self.t_last_moe_out = now;
            ++self.layers_timed;
            return true;
        }
        return true;
    }

    std::string summary_json() const {
        std::ostringstream out;
        out << "{\"format\":\"" << (predictor.fp16_storage() ? "PPRF12L2_FP16" : "PPRF12L1_FP32") << "\""
            << ",\"distance\":" << predictor.distance()
            << ",\"disk_bytes\":" << predictor.disk_bytes()
            << ",\"resident_bytes\":" << predictor.resident_bytes()
            << ",\"cb_eval_tokens\":" << cb_eval_tokens
            << ",\"predict_calls\":" << predict_calls
            << ",\"total_predict_ns\":" << total_predict_ns
            << ",\"submitted_batches\":" << submitted_batches
            << ",\"gate\":" << (gate ? gate->stats_json() : "null") << "}";
        return out.str();
    }
};
#endif

void write_stats(std::ostream & out, const llama_context * context) {
#if PPR_ON_DEMAND
    llama_ppr_expert_stats stats{};
    if (llama_ppr_get_expert_stats(context, &stats)) {
        out << ",\"experts\":{\"budget\":" << stats.budget << ",\"allocated\":" << stats.allocated
            << ",\"peak\":" << stats.peak << ",\"bank_bytes\":" << stats.bank_bytes
            << ",\"peak_used_bytes\":" << stats.peak_used_bytes << ",\"slots\":" << stats.slots
            << ",\"groups_ready\":" << stats.groups_ready << ",\"groups_failed\":" << stats.groups_failed
            << ",\"groups_released\":" << stats.groups_released << ",\"blocks_read\":" << stats.blocks_read
            << ",\"bytes_read\":" << stats.bytes_read
            << ",\"cs_slots\":" << stats.cs_slots << ",\"cs_bytes\":" << stats.cs_bytes
            << ",\"cs_requests\":" << stats.cs_requests << ",\"cs_hits\":" << stats.cs_hits
            << ",\"cs_hit_bytes\":" << stats.cs_hit_bytes << ",\"cs_evictions\":" << stats.cs_evictions
            << ",\"prepare_prefill_ns\":" << stats.prepare_prefill_ns
            << ",\"prepare_prefill_groups\":" << stats.prepare_prefill_groups
            << ",\"prepare_decode_ns\":" << stats.prepare_decode_ns
            << ",\"prepare_decode_groups\":" << stats.prepare_decode_groups
            << ",\"fadv_random_applied\":" << stats.fadv_random_applied
            << ",\"fadv_dontneed_calls\":" << stats.fadv_dontneed_calls
            << ",\"fadv_dontneed_bytes\":" << stats.fadv_dontneed_bytes
            << ",\"fadv_dontneed_failed\":" << stats.fadv_dontneed_failed
            << ",\"fadv_dontneed_skipped\":" << stats.fadv_dontneed_skipped << '}';
    }
    llama_ppr_prefetch_stats ahead{};
    if (llama_ppr_get_prefetch_stats(context, &ahead)) {
        out << ",\"prefetch\":{\"admitted\":" << ahead.admitted << ",\"ready\":" << ahead.ready
            << ",\"failed\":" << ahead.failed << ",\"expired\":" << ahead.expired
            << ",\"hit_blocks\":" << ahead.hit_blocks << ",\"bytes_read\":" << ahead.bytes_read
            << ",\"bytes_copied\":" << ahead.bytes_copied << '}';
    }
    llama_ppr_sched_stats sched{};
    if (llama_ppr_get_sched_stats(context, &sched)) {
        out << ",\"sched\":{\"p0_demand_pause_events\":" << sched.p0_demand_pause_events
            << ",\"p2_yielded_for_p0\":" << sched.p2_yielded_for_p0
            << ",\"p2_cancelled_roles\":" << sched.p2_cancelled_roles
            << ",\"p2_cancelled_bytes_saved\":" << sched.p2_cancelled_bytes_saved
            << ",\"p0_role_ready_hits\":" << sched.p0_role_ready_hits
            << ",\"p0_io_threads\":" << sched.p0_io_threads
            << ",\"p0_parallel_groups\":" << sched.p0_parallel_groups
            << ",\"p0_parallel_blocks\":" << sched.p0_parallel_blocks
            << ",\"p0_parallel_disk_blocks\":" << sched.p0_parallel_disk_blocks
            << ",\"p0_max_rounds\":" << sched.p0_max_rounds
            << ",\"p0_coalesce_us\":" << sched.p0_coalesce_us
            << ",\"p0_coalesce_min\":" << sched.p0_coalesce_min
            << ",\"p0_rounds_1\":" << sched.p0_rounds_1
            << ",\"p0_rounds_2\":" << sched.p0_rounds_2
            << ",\"p0_rounds_gt2\":" << sched.p0_rounds_gt2
            << ",\"p0_coalesce_waits\":" << sched.p0_coalesce_waits
            << ",\"p0_coalesce_hit_all\":" << sched.p0_coalesce_hit_all
            << ",\"p0_pass1_experts\":" << sched.p0_pass1_experts
            << ",\"p0_pass2_experts\":" << sched.p0_pass2_experts
            << ",\"p0_pass1_comp_ns\":" << sched.p0_pass1_comp_ns
            << ",\"p0_pass1_overlap_comp_ns\":" << sched.p0_pass1_overlap_comp_ns
            << ",\"p0_pass2_comp_ns\":" << sched.p0_pass2_comp_ns
            << ",\"p0_pass2_wait_ns\":" << sched.p0_pass2_wait_ns
            << ",\"p0_io_wait_ns\":" << sched.p0_io_wait_ns
            << ",\"p0_coalesce_idle_ns\":" << sched.p0_coalesce_idle_ns
            << ",\"p0_tail_idle_ns\":" << sched.p0_tail_idle_ns << '}';
    }
    llama_ppr_prefill_stats prefill{};
    if (llama_ppr_get_prefill_stats(context, &prefill)) {
        out << ",\"prefill\":{\"cs_retain_policy\":" << prefill.cs_retain_policy
            << ",\"double_buffer_enabled\":" << prefill.double_buffer_enabled
            << ",\"cs_retained\":" << prefill.prefill_cs_retained
            << ",\"cs_skipped\":" << prefill.prefill_cs_skipped
            << ",\"cs_retain_bytes\":" << prefill.prefill_cs_retain_bytes
            << ",\"db_groups\":" << prefill.prefill_db_groups
            << ",\"db_overlap_launches\":" << prefill.prefill_db_overlap_launches
            << ",\"db_exposed_wait_ns\":" << prefill.prefill_db_exposed_wait_ns
            << ",\"db_compute_ns\":" << prefill.prefill_db_compute_ns
            << ",\"compute_ns\":" << prefill.prefill_compute_ns << '}';
    }
    llama_ppr_io_stats io_opt{};
    if (llama_ppr_get_io_stats(context, &io_opt)) {
        out << ",\"io_opt\":{\"coalesce_read\":" << io_opt.coalesce_read
            << ",\"group_identity_check\":" << io_opt.group_identity_check
            << ",\"pread_calls\":" << io_opt.pread_calls
            << ",\"fstat_calls\":" << io_opt.fstat_calls
            << ",\"merged_reads\":" << io_opt.merged_reads
            << ",\"merged_blocks\":" << io_opt.merged_blocks
            << ",\"io_uring_enabled\":" << io_opt.io_uring_enabled
            << ",\"io_uring_direct\":" << io_opt.io_uring_direct
            << ",\"io_uring_qd\":" << io_opt.io_uring_qd
            << ",\"io_uring_submits\":" << io_opt.io_uring_submits
            << ",\"io_uring_reqs\":" << io_opt.io_uring_reqs
            << ",\"io_uring_cqe_retries\":" << io_opt.io_uring_cqe_retries
            << ",\"io_uring_fixed_buf_reqs\":" << io_opt.io_uring_fixed_buf_reqs
            << ",\"cs_pretouch\":" << io_opt.cs_pretouch << '}';
    }
#else
    (void) out;
    (void) context;
#endif
}

struct FileClose {
    void operator()(FILE * file) const { std::fclose(file); }
};

#if PPR_ON_DEMAND
ppr::ForwardResult forward_result(const llama_context * context, int result) {
    if (result == 2) {
        return {result, ppr::ForwardFailure::cancelled};
    }
    if (result == 1 || result == -2) {
        return {result, ppr::ForwardFailure::capacity};
    }
    if (result != 0) {
        switch (llama_ppr_get_forward_failure(context)) {
            case LLAMA_PPR_FAILURE_RETRYABLE_IO: return {result, ppr::ForwardFailure::recoverable_io};
            case LLAMA_PPR_FAILURE_SOURCE: return {result, ppr::ForwardFailure::source_invalid};
            case LLAMA_PPR_FAILURE_CAPACITY: return {result, ppr::ForwardFailure::capacity};
            case LLAMA_PPR_FAILURE_OTHER: break;
        }
    }
    return {result, ppr::ForwardFailure::other};
}
#endif

struct Backend {
    Backend() { llama_backend_init(); }
    ~Backend() { llama_backend_free(); }
};

#if PPR_ON_DEMAND
struct ContextFree {
    void operator()(llama_context * ctx) const noexcept {
        if (ctx) {
            llama_detach_threadpool(ctx);
            llama_free(ctx);
        }
    }
};
#endif

void run(const char * model_path, const std::filesystem::path & directory, Settings & s) {
    const Backend backend;
#if PPR_ON_DEMAND
    ppr::ForwardRecovery recovery(s.recovery);
    struct DiagnosticFailure {
        std::string component;
        std::string path;
        std::string reason;
    };
    std::vector<DiagnosticFailure> diagnostic_failures;

    // Preliminary local runtime options before ExpertSource::open(): when auto-opt is ON
    // and direct-io wasn't explicitly forced off, probe O_DIRECT non-destructively (auto_probe).
    ppr::RuntimeOptions open_rt_opts = s.resolved_runtime.to_options();
    if (s.resolved_runtime.auto_opt == ppr::AutoOptMode::on &&
        s.resolved_runtime.sources.io_uring_direct == ppr::ConfigSource::default_value) {
        open_rt_opts.io_uring_direct = ppr::IoDirectMode::auto_select;
    }
#endif
    std::unique_ptr<FILE, FileClose> file;
    std::shared_ptr<const ppr::ExpertSource> source;
    {
#if PPR_ON_DEMAND
        const ppr::ScopedLocalRuntimeOptions open_scope(open_rt_opts);
#endif
        if (s.n_gpu_layers > 0) {
            // Multi-shard and single-shard heterogeneous models open by path so sibling shards auto-discover.
            source = ppr::ExpertSource::open(model_path);
        } else {
            file.reset(std::fopen(model_path, "rb"));
            if (!file) {
                throw std::runtime_error("cannot open model");
            }
            source = ppr::ExpertSource::open(file.get());
        }
    }
#if PPR_ON_DEMAND
    // Detect concrete runtime environment, backend, and device topology for both
    // strict fail-closed profile-match-* validation and Type 2a auto-preset resolution.
    const auto host_mem = ppr::inspect_host_memory();
    const std::optional<std::uint64_t> avail_mem_opt = host_mem.effective();
    const std::uint64_t avail_mem = avail_mem_opt.value_or(0);
    ppr::BackendPreference detected_backend = ppr::BackendPreference::cpu;
    ppr::DeviceTopologyClass detected_topology = ppr::DeviceTopologyClass::cpu_only;
    ppr::EnvClass detected_env = ppr::EnvClass::cpu_fallback;

    struct DiscoveredGpu {
        ggml_backend_dev_t dev = nullptr;
        ppr::BackendPreference backend = ppr::BackendPreference::auto_select;
        ppr::DeviceTopologyClass topology = ppr::DeviceTopologyClass::unknown;
        std::uint64_t free_vram = 0;
        std::uint64_t total_vram = 0;
        double bw_gbps = 0.0;
    };
    std::vector<DiscoveredGpu> selected_gpus;
    std::vector<float> effective_tensor_split;
    std::string split_plan_reason;

    if (s.n_gpu_layers > 0) {
        const auto cuda_summaries = ppr::enumerate_cuda_devices();
        std::vector<DiscoveredGpu> all_gpus;
        std::size_t cuda_seen = 0;
        for (std::size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const auto dtype = ggml_backend_dev_type(dev);
            if (dtype != GGML_BACKEND_DEVICE_TYPE_GPU && dtype != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                continue;
            }
            const char * raw_name = ggml_backend_dev_name(dev);
            const char * raw_desc = ggml_backend_dev_description(dev);
            const std::string dname = raw_name ? raw_name : "";
            const std::string ddesc = raw_desc ? raw_desc : "";
            std::string lower_desc = ddesc;
            std::transform(lower_desc.begin(), lower_desc.end(), lower_desc.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (lower_desc.find("llvmpipe") != std::string::npos ||
                lower_desc.find("swiftshader") != std::string::npos) {
                continue;
            }
            ppr::BackendPreference be = ppr::BackendPreference::auto_select;
            double bw = 0.0;
            if (dname.find("ROCm") != std::string::npos || dname.find("HIP") != std::string::npos) {
                be = ppr::BackendPreference::hip;
            } else if (dname.find("Vulkan") != std::string::npos) {
                be = ppr::BackendPreference::vulkan;
            } else if (dname.find("CUDA") != std::string::npos) {
                be = ppr::BackendPreference::cuda;
                if (cuda_seen < cuda_summaries.size()) {
                    bw = cuda_summaries[cuda_seen].approx_mem_bandwidth_gbps;
                }
                ++cuda_seen;
            } else if (dname.rfind("MTL", 0) == 0 || dname.find("Metal") != std::string::npos) {
                be = ppr::BackendPreference::metal;
            }
            std::size_t dev_free = 0, dev_total = 0;
            ggml_backend_dev_memory(dev, &dev_free, &dev_total);
            const bool is_apple_silicon_metal =
                (be == ppr::BackendPreference::metal) &&
#if defined(__APPLE__) && (defined(__arm64__) || defined(__aarch64__))
                true;
#else
                (ddesc.find("Apple") != std::string::npos);
#endif
            ppr::DeviceTopologyClass topo = ppr::DeviceTopologyClass::weak_igpu;
            if (is_apple_silicon_metal) {
                topo = ppr::DeviceTopologyClass::strong_uma_gpu;
            } else if (dtype == GGML_BACKEND_DEVICE_TYPE_GPU) {
                topo = ppr::DeviceTopologyClass::discrete_gpu;
            } else if (dtype == GGML_BACKEND_DEVICE_TYPE_IGPU && dev_total >= (4ULL << 30)) {
                topo = ppr::DeviceTopologyClass::strong_uma_gpu;
            }
            all_gpus.push_back(DiscoveredGpu{dev, be, topo, dev_free, dev_total, bw});
        }

        // Apply --backend filter if explicitly requested (fail-closed if unavailable).
        const auto req_be = s.resolved_runtime.backend;
        std::vector<DiscoveredGpu> be_gpus;
        for (const auto & g : all_gpus) {
            if (req_be == ppr::BackendPreference::auto_select || g.backend == req_be) {
                be_gpus.push_back(g);
            }
        }
        if (req_be != ppr::BackendPreference::auto_select && req_be != ppr::BackendPreference::cpu &&
            be_gpus.empty()) {
            throw std::runtime_error(
                std::string("requested --backend ") + ppr::backend_preference_name(req_be) +
                " has no eligible GPU devices in this build/host");
        }

        // Apply --device selection (explicit list e.g. 0 or 0,1 vs auto all eligible discrete/strong-UMA).
        const auto & req_devs = s.resolved_runtime.devices;
        if (!req_devs.empty()) {
            for (const int idx : req_devs) {
                if (idx < 0 || static_cast<std::size_t>(idx) >= be_gpus.size()) {
                    throw std::invalid_argument(
                        "requested --device index " + std::to_string(idx) +
                        " out of range (visible GPU devices: " + std::to_string(be_gpus.size()) + ")");
                }
                selected_gpus.push_back(be_gpus[static_cast<std::size_t>(idx)]);
            }
        } else {
            for (const auto & g : be_gpus) {
                if (g.topology == ppr::DeviceTopologyClass::discrete_gpu ||
                    g.topology == ppr::DeviceTopologyClass::strong_uma_gpu) {
                    selected_gpus.push_back(g);
                }
            }
        }

        if (!selected_gpus.empty()) {
            detected_backend = selected_gpus[0].backend;
            detected_topology = selected_gpus[0].topology;
        } else if (req_be != ppr::BackendPreference::auto_select && req_be != ppr::BackendPreference::cpu) {
            throw std::runtime_error(
                std::string("requested --backend ") + ppr::backend_preference_name(req_be) +
                " has no eligible discrete/strong-UMA GPU devices in this build/host");
        }
        if (selected_gpus.size() > llama_max_devices()) {
            throw std::invalid_argument(
                "selected GPU count (" + std::to_string(selected_gpus.size()) +
                ") exceeds llama_max_devices() (" + std::to_string(llama_max_devices()) + ")");
        }
        if (!selected_gpus.empty()) {
            // Classify Type A / Type B / Type C physical memory domains,
            // deducting actual n_ctx / KV-quant / n_seq_max KV cache bytes before evaluating V_net / E_total.
            const auto default_cparams = llama_context_default_params();
            const auto guard_probe = ppr::probe_desktop_environment();
            const auto guard_cfg = ppr::resolve_desktop_vram_guard(
                s.resolved_runtime.desktop_vram_guard, guard_probe);

            ppr::EnvClassificationInput env_in;
            env_in.topology = detected_topology;
            env_in.non_expert_bytes = source->resident_tensor_bytes();
            env_in.estimated_kv_bytes = source->estimate_kv_cache_bytes(
                static_cast<std::uint64_t>(s.context),
                /*n_seq_max=*/1,
                default_cparams.type_k,
                default_cparams.type_v);
            env_in.model_expert_bytes = source->expert_bytes();
            env_in.host_mem_available_bytes = avail_mem;
            if (s.cs.budget > 0) {
                env_in.explicit_cs_budget_bytes = s.cs.budget;
            }
            if (s.capacity.hs_budget_explicit) {
                env_in.explicit_hs_budget_bytes = s.capacity.hs_budget_bytes;
            }
            for (const auto & g : selected_gpus) {
                std::uint64_t eff_free = g.free_vram;
                if (g.topology == ppr::DeviceTopologyClass::discrete_gpu) {
                    ggml_backend_dev_props props{};
                    ggml_backend_dev_get_props(g.dev, &props);
                    const auto drm = ppr::query_linux_drm_vram_info(props.device_id ? props.device_id : "", g.total_vram);
                    if (drm.available && drm.free_vram_bytes < eff_free) {
                        eff_free = drm.free_vram_bytes;
                    }
                } else if (g.topology == ppr::DeviceTopologyClass::strong_uma_gpu && avail_mem_opt.has_value() && *avail_mem_opt < eff_free) {
                    eff_free = *avail_mem_opt;
                }
                env_in.total_free_vram_bytes = ppr::capacity_add(env_in.total_free_vram_bytes, eff_free);
                env_in.compute_workspace_bytes = ppr::capacity_add(env_in.compute_workspace_bytes, 128ULL << 20);
                const std::uint64_t drv_res = s.resolved_runtime.hetero_driver_reserve > 0
                    ? s.resolved_runtime.hetero_driver_reserve
                    : (g.topology == ppr::DeviceTopologyClass::strong_uma_gpu
                        ? (64ULL << 20)
                        : (g.backend == ppr::BackendPreference::vulkan ? (192ULL << 20) : (256ULL << 20)));
                env_in.driver_misc_reserve_bytes = ppr::capacity_add(env_in.driver_misc_reserve_bytes, drv_res);
                env_in.safety_headroom_bytes =
                    ppr::capacity_add(env_in.safety_headroom_bytes, guard_cfg.safety_headroom_bytes);
            }
            detected_env = ppr::classify_runtime_env(env_in).env_class;
        } else {
            detected_env = ppr::EnvClass::cpu_fallback;
        }
    } else {
        detected_env = ppr::EnvClass::cpu_fallback;
    }

    if (!s.profile_matches.empty()) {
        ppr::ProfileValidationContext val_ctx;
        val_ctx.arch = source->architecture();
        val_ctx.layers = source->layers();
        val_ctx.experts = source->experts();
        val_ctx.top_k = source->top_k();
        val_ctx.env_class = detected_env;
        val_ctx.backend = detected_backend;
        val_ctx.topology = detected_topology;
        ppr::validate_profile_matches(s.profile_matches, val_ctx);
    }

    ppr::AutoPresetContext auto_ctx;
    auto_ctx.enabled = true;
    auto_ctx.env_class = detected_env;
    auto_ctx.topology = detected_topology;
    auto_ctx.backend = detected_backend;
    auto_ctx.host_mem_available_bytes = avail_mem;
    auto_ctx.model_expert_bytes = source->expert_bytes();
    auto_ctx.cpu_threads = static_cast<std::size_t>(s.threads);
    const bool automatic_profile = s.capacity.profile != static_cast<int32_t>(ppr::MemoryProfile::manual);
    auto_ctx.slot_pool_applicable =
        (s.n_gpu_layers == 0) && (s.cs.policy == ppr::CsPolicy::shared || automatic_profile);
    auto_ctx.prefill_double_buffer_safe =
        (s.n_gpu_layers == 0) && (automatic_profile || s.budget >= (256ULL << 20));

    s.resolved_runtime = ppr::resolve_runtime_config(s.runtime_layers, auto_ctx, /*resolve_io_backend=*/true);

    // Resolve multi-GPU tensor-split weights (explicit Type 3 override vs Type 2 joint VRAM+bandwidth).
    if (s.n_gpu_layers > 0 && selected_gpus.size() > 1) {
        if (!s.resolved_runtime.tensor_split.empty()) {
            if (s.resolved_runtime.tensor_split.size() != selected_gpus.size()) {
                throw std::invalid_argument(
                    "--tensor-split length (" + std::to_string(s.resolved_runtime.tensor_split.size()) +
                    ") must match selected GPU count (" + std::to_string(selected_gpus.size()) + ")");
            }
            effective_tensor_split = s.resolved_runtime.tensor_split;
            split_plan_reason = "explicit_tensor_split";
        } else {
            std::vector<ppr::MultiGpuCandidate> cands;
            cands.reserve(selected_gpus.size());
            for (std::size_t i = 0; i < selected_gpus.size(); ++i) {
                cands.push_back(ppr::MultiGpuCandidate{
                    static_cast<int>(i),
                    selected_gpus[i].free_vram > 0 ? selected_gpus[i].free_vram : selected_gpus[i].total_vram,
                    selected_gpus[i].bw_gbps,
                    0,
                    selected_gpus[i].topology});
            }
            const auto plan = ppr::compute_auto_multi_gpu_split(cands);
            split_plan_reason = plan.reason;
            std::vector<DiscoveredGpu> filtered_gpus;
            for (std::size_t i = 0; i < selected_gpus.size(); ++i) {
                if (i < plan.active.size() && plan.active[i] && plan.weights[i] > 0.0f) {
                    filtered_gpus.push_back(selected_gpus[i]);
                    effective_tensor_split.push_back(plan.weights[i]);
                }
            }
            if (!filtered_gpus.empty()) {
                selected_gpus = std::move(filtered_gpus);
            }
        }
    } else if (s.n_gpu_layers > 0 && !s.resolved_runtime.tensor_split.empty() &&
               s.resolved_runtime.tensor_split.size() != std::max<std::size_t>(1, selected_gpus.size())) {
        throw std::invalid_argument(
            "--tensor-split length (" + std::to_string(s.resolved_runtime.tensor_split.size()) +
            ") does not match selected GPU count (" + std::to_string(selected_gpus.size()) + ")");
    }
    const auto resolved_rt_opts = s.resolved_runtime.to_options();
    const ppr::ScopedLocalRuntimeOptions local_rt_scope(resolved_rt_opts);
    const ppr::ScopedLlamaRuntimeOptions llama_rt_scope(resolved_rt_opts);

    switch (s.resolved_runtime.flash_attn) {
        case ppr::FlashAttnMode::on: s.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; break;
        case ppr::FlashAttnMode::off: s.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; break;
        case ppr::FlashAttnMode::auto_select: s.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO; break;
    }

    const bool oracle_next_layer_all = env_flag_enabled("PPR_ORACLE_NEXT_LAYER_ALL");
    if (!s.oracle.empty() && oracle_next_layer_all && s.prefetch < source->top_k()) {
        throw std::invalid_argument("PPR_ORACLE_NEXT_LAYER_ALL requires --prefetch-slots >= model top_k");
    }
#endif
    if (!std::filesystem::create_directory(directory)) {
        throw std::invalid_argument("output directory must be new");
    }
    auto steps = output(directory / "steps.jsonl");
    std::ofstream logits;
    if (s.logits) {
        logits = output(directory / "logits.f32");
    }
    std::ofstream routes;
    if (s.routes) {
        routes = output(directory / "routes.jsonl");
        routes << std::setprecision(std::numeric_limits<float>::max_digits10);
    }

    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = s.n_gpu_layers;
    model_params.use_extra_bufts = false;
    model_params.load_mode = s.load_mode;
#if PPR_ON_DEMAND
    model_params.ppr_experts = true;
    std::vector<ggml_backend_dev_t> model_devices;
    std::vector<float> padded_tensor_split;
    if (s.n_gpu_layers > 0 && !selected_gpus.empty()) {
        model_devices.reserve(selected_gpus.size() + 1);
        for (const auto & g : selected_gpus) {
            model_devices.push_back(g.dev);
        }
        model_devices.push_back(nullptr);
        model_params.devices = model_devices.data();
        model_params.split_mode = LLAMA_SPLIT_MODE_LAYER;
        if (effective_tensor_split.size() > 1) {
            padded_tensor_split.assign(llama_max_devices(), 0.0f);
            const std::size_t copy_n = std::min(effective_tensor_split.size(), padded_tensor_split.size());
            std::copy_n(effective_tensor_split.begin(), copy_n, padded_tensor_split.begin());
            model_params.tensor_split = padded_tensor_split.data();
        }
    }
    const auto pack_src = s.resolved_runtime.sources.nonexpert_pack;
    const auto pack_seq_src = s.resolved_runtime.sources.nonexpert_pack_madv_seq;
    const std::optional<std::string> pack_override =
        (pack_src == ppr::ConfigSource::cli || pack_src == ppr::ConfigSource::file ||
         pack_src == ppr::ConfigSource::config_dir)
            ? std::optional<std::string>(s.resolved_runtime.nonexpert_pack)
            : std::nullopt;
    const std::optional<std::string> pack_seq_override =
        (pack_seq_src == ppr::ConfigSource::cli || pack_seq_src == ppr::ConfigSource::file ||
         pack_seq_src == ppr::ConfigSource::config_dir)
            ? std::optional<std::string>(s.resolved_runtime.nonexpert_pack_madv_seq ? "1" : "0")
            : std::nullopt;
#endif
    const auto load_start = process_io();
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(nullptr, llama_model_free);
    {
#if PPR_ON_DEMAND
        ScopedEnvVar pack_guard("PPR_NONEXPERT_PACK", pack_override);
        ScopedEnvVar pack_seq_guard("PPR_NONEXPERT_PACK_MADV_SEQ", pack_seq_override);
#endif
        if (s.n_gpu_layers > 0) {
            model.reset(llama_model_load_from_file(model_path, model_params));
        } else {
            model.reset(llama_model_load_from_file_ptr(file.get(), model_params));
        }
    }
    if (!model) {
        throw std::runtime_error("llama.cpp model load failed");
    }
    source->verify_identity();
    const auto load_end = process_io();
    const auto vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    for (const auto * input : {&s.prompt, &s.decode}) {
        if (std::any_of(input->begin(), input->end(), [vocab](auto token) { return token >= vocab; })) {
            throw std::invalid_argument("token ID outside model vocabulary");
        }
    }
    const bool capture_route_weights = s.routes && s.n_gpu_layers == 0;
    const std::size_t model_virt_layers = std::max<std::size_t>(
        source->layers(), static_cast<std::size_t>(llama_model_n_layer(model.get())));
    std::vector<bool> moe_mask;
#if PPR_ON_DEMAND
    std::vector<std::size_t> layout_experts(model_virt_layers, source->experts());
    std::vector<std::size_t> layout_top_k(model_virt_layers, source->top_k());
    moe_mask.resize(model_virt_layers, false);
    for (std::size_t v = 0; v < model_virt_layers; ++v) {
        const int32_t phys_i = llama_ppr_layer_phys(model.get(), static_cast<int32_t>(v));
        const bool valid_phys = phys_i >= 0 && static_cast<std::size_t>(phys_i) < source->layers();
        const std::size_t phys = valid_phys ? static_cast<std::size_t>(phys_i) : v;
        const bool is_moe = (valid_phys || v < source->layers()) && source->is_moe_layer(phys);
        moe_mask[v] = is_moe;
        if (is_moe) {
            const std::size_t le = source->layer_experts(phys);
            const std::size_t lk = source->layer_top_k(phys);
            if (le > 0) {
                layout_experts[v] = le;
            }
            if (lk > 0) {
                layout_top_k[v] = lk;
            }
        }
    }
#else
    if (model_virt_layers == source->layers()) {
        moe_mask.resize(model_virt_layers, false);
        for (std::size_t l = 0; l < model_virt_layers; ++l) {
            moe_mask[l] = source->is_moe_layer(l);
        }
    }
#endif
    RouteCapture capture(model_virt_layers, source->experts(), source->top_k(), capture_route_weights, std::move(moe_mask));
    bool observe_routes = s.routes;
#if PPR_ON_DEMAND
    std::optional<ppr::RoutePredictor> predictor;
    std::optional<ppr::PlacementQueue> placements;
    std::optional<ppr::ReplayOracle> oracle;
    std::optional<ppr::ReplayMlp> mlp;
    std::unique_ptr<ppr::TrainingStore> training;
    ppr::StoreRecoveryReport store_recovery;
    bool artifact_degraded = false;
    std::string artifact_degrade_reason;
    std::string runtime_capture_error;
    std::string active_artifact;
    const ppr::RouteLayout layout{
        s.route_model.empty() ? "local-model" : s.route_model,
        std::move(layout_experts),
        std::move(layout_top_k)};
    if (!s.oracle.empty()) {
        oracle.emplace(s.oracle, s.prompt.size() + s.decode.size(), layout);
    }
    if (!s.mlp.empty()) {
        mlp.emplace(s.mlp, layout);
    }
    if (!s.training_store.empty()) {
        const ppr::StoreRecoveryBudget rec_budget{
            std::chrono::milliseconds(s.resolved_runtime.store_recovery_ms),
            s.resolved_runtime.store_recovery_scan_limit};
        training = ppr::TrainingStore::open_with_recovery(
            s.training_store, ppr::GruSpec{layout}, rec_budget, store_recovery);
        if (training) {
            observe_routes = observe_routes || !s.stream.empty();
            try {
                active_artifact = training->active();
            } catch (const std::exception & err) {
                artifact_degraded = true;
                artifact_degrade_reason = err.what();
                active_artifact.clear();
                std::cerr << "optional training artifact lookup degraded: " << err.what() << '\n';
            }
        } else {
            std::cerr << "optional training store degraded (" << store_recovery.isolated_scope
                      << "): " << store_recovery.reason << '\n';
        }
    }
    // Legacy CPU linear predictor (cb_eval) is strictly for CPU-only mode (ngl == 0).
    // When ngl > 0, HeteroExperts consumes --linear-predictor directly via RouterSignalTap (zero cb_eval).
    const bool use_linear_predictor = !s.resolved_runtime.linear_predictor.empty() && s.n_gpu_layers == 0;
    std::unique_ptr<LinearPredictorRunner> linear_runner;
    if (use_linear_predictor) {
        if (s.resolved_runtime.slot_pool_enabled && s.cs.policy == ppr::CsPolicy::fixed &&
            (!s.cs.layer_slots || s.cs.layer_slots <= source->top_k())) {
            throw std::invalid_argument(
                "--linear-predictor with --slot-pool 1 --cs-policy fixed requires --cs-layer-slots > model top_k");
        }
        linear_runner = std::make_unique<LinearPredictorRunner>();
        linear_runner->init(s.resolved_runtime.linear_predictor, model_path,
                            source->layers(), source->experts(),
                            static_cast<std::size_t>(llama_model_n_embd(model.get())),
                            s.resolved_runtime);
    }
    observe_routes = observe_routes || (s.capacity.prefetch_enabled && !use_linear_predictor);
#endif
    auto context_params = llama_context_default_params();
    context_params.n_ctx = s.context;
    context_params.n_batch = s.batch;
    context_params.n_ubatch = s.ubatch;
    context_params.n_threads = context_params.n_threads_batch = s.threads;
    context_params.moe_cache_size = 0;
    if (s.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_AUTO) {
        context_params.flash_attn_type = s.flash_attn_type;
    }
#if !PPR_ON_DEMAND
    else if (s.n_gpu_layers > 0) {
        context_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
#endif
#if PPR_ON_DEMAND
    if (linear_runner) {
        context_params.cb_eval = LinearPredictorRunner::callback;
        context_params.cb_eval_user_data = linear_runner.get();
    }
    context_params.ppr_expert_budget = s.budget;
    context_params.ppr_expert_slots = s.slots ? s.slots : source->top_k();
    context_params.ppr_prefetch_slots = s.prefetch;
    context_params.ppr_cs_policy = static_cast<int32_t>(s.cs.policy);
    context_params.ppr_cs_budget = s.cs.budget;
    context_params.ppr_cs_layer_slots = s.cs.layer_slots;
    auto capacity_options = s.capacity;
    context_params.ppr_capacity = &capacity_options;
    auto capacity_path = directory / "capacity.json";
    context_params.ppr_report_capacity = [](void * data, const char * json) {
        const auto & path = *static_cast<const std::filesystem::path *>(data);
        auto report = output(path);
        report << json << '\n';
        report.close();
    };
    context_params.ppr_report_capacity_data = &capacity_path;
    if (observe_routes) {
        context_params.ppr_route_observer = RouteCapture::ppr_observer;
        context_params.ppr_route_observer_data = &capture;
        context_params.ppr_route_observer_weights = capture_route_weights;
    }
    if (!s.dump_router_signals.empty()) {
        context_params.ppr_dump_router_signals = s.dump_router_signals.c_str();
    }
    const int outer_threads = std::max(context_params.n_threads, context_params.n_threads_batch);
    auto tp_params = ggml_threadpool_params_default(outer_threads);
    tp_params.poll = 0;
    std::unique_ptr<ggml_threadpool, decltype(&ggml_threadpool_free)> tp(
        ggml_threadpool_new(&tp_params), ggml_threadpool_free);
    if (!tp) {
        throw std::runtime_error("cannot create outer ggml threadpool");
    }
    std::unique_ptr<llama_context, ContextFree> context(
        llama_init_from_model(model.get(), context_params));
    if (!context) {
        throw std::runtime_error("llama.cpp context initialization failed");
    }
    llama_attach_threadpool(context.get(), tp.get(), tp.get());
#else
    if (observe_routes) {
        context_params.cb_eval = RouteCapture::callback;
        context_params.cb_eval_user_data = &capture;
    }
    std::unique_ptr<llama_context, decltype(&llama_free)> context(
        llama_init_from_model(model.get(), context_params), llama_free);
    if (!context) {
        throw std::runtime_error("llama.cpp context initialization failed");
    }
#endif

#if PPR_ON_DEMAND
    llama_ppr_expert_stats effective{};
    if (!llama_ppr_get_expert_stats(context.get(), &effective)) {
        throw std::runtime_error("could not read the admitted expert capacity");
    }
    s.prefetch = effective.hs_slots;
    if (!s.weights.empty() && !s.prefetch) {
        throw std::runtime_error("explicit predictor weights could not be enabled under this capacity profile");
    }
    if (linear_runner) {
        if (!s.prefetch) {
            throw std::runtime_error("linear predictor could not enable prefetch slots under this capacity profile");
        }
        linear_runner->attach(context.get(), s.prefetch);
    }
    if (s.prefetch && !linear_runner) {
        std::shared_ptr<const ppr::TinyGru> weights;
        if (!s.weights.empty()) {
            weights = std::make_shared<const ppr::TinyGru>(ppr::TinyGru::load(s.weights, ppr::GruSpec{layout}));
            active_artifact = weights->identity();
        } else if (training && !active_artifact.empty()) {
            try {
                weights = std::make_shared<const ppr::TinyGru>(
                    ppr::TinyGru::load(training->weights(active_artifact), ppr::GruSpec{layout}));
                if (weights->identity() != active_artifact) {
                    throw std::runtime_error("active predictor content does not match its registered identity");
                }
            } catch (const std::exception & err) {
                artifact_degraded = true;
                artifact_degrade_reason = err.what();
                weights.reset();
                active_artifact.clear();
                std::cerr << "optional active predictor artifact degraded to traditional baseline: "
                          << err.what() << '\n';
            }
        }
        ppr::PredictorRecipe recipe;
        recipe.candidates = source->top_k();
        predictor.emplace(layout, recipe, std::move(weights));
        placements.emplace(model_virt_layers, recipe.candidates + recipe.additions);
    }
    if (s.recovery.attempts) {
        // Rebuilds recheck the same recipe against their current available
        // memory. They must not silently change resident or prediction slots.
        context_params.ppr_expert_budget = effective.budget;
        context_params.ppr_cs_policy = effective.cs_policy;
        context_params.ppr_cs_budget = effective.cs_bytes;
        context_params.ppr_prefetch_slots = effective.hs_slots;
        capacity_options.expert_budget_explicit = true;
        capacity_options.cs_policy_explicit = true;
        capacity_options.cs_budget_explicit = true;
        capacity_options.prefetch_slots_explicit = true;
        capacity_options.prefetch_enabled = effective.hs_slots != 0;
    }

    const auto write_degradation = [&](std::ostream & out, bool include_runtime_capture) {
        const bool degraded = store_recovery.degraded || artifact_degraded ||
                              (include_runtime_capture && !runtime_capture_error.empty());
        std::string scope = store_recovery.isolated_scope;
        std::string reason = store_recovery.reason;
        std::string effective_mode = "normal";
        if (!training && store_recovery.attempted) {
            scope = "training_store";
            effective_mode = s.prefetch ? "traditional_without_store" : "ondemand_without_store";
        } else if (artifact_degraded) {
            scope = (scope == "none") ? "active_artifact" : (scope + "+active_artifact");
            if (reason.empty()) {
                reason = artifact_degrade_reason;
            }
            effective_mode = "traditional_fallback";
        } else if (include_runtime_capture && !runtime_capture_error.empty()) {
            scope = (scope == "none") ? "route_capture" : (scope + "+route_capture");
            reason = runtime_capture_error;
            effective_mode = "inference_continued_capture_disabled";
        } else if (store_recovery.degraded) {
            effective_mode = "recovered_with_isolated_shards";
        }
        out << "{\"component\":\"training_store\",\"degraded\":" << (degraded ? "true" : "false")
            << ",\"recovery_attempted\":" << (store_recovery.attempted ? "true" : "false")
            << ",\"recovery_budget_ms\":" << s.resolved_runtime.store_recovery_ms
            << ",\"recovery_scan_limit\":" << s.resolved_runtime.store_recovery_scan_limit
            << ",\"recovery_elapsed_ms\":" << store_recovery.elapsed_ms
            << ",\"recovery_budget_exhausted\":" << (store_recovery.budget_exhausted ? "true" : "false")
            << ",\"scanned_entries\":" << store_recovery.scanned_entries
            << ",\"orphans_removed\":" << store_recovery.orphans_removed
            << ",\"missing_shards_isolated\":" << store_recovery.missing_shards_isolated
            << ",\"corrupt_shards_isolated\":" << store_recovery.corrupt_shards_isolated
            << ",\"isolated_scope\":";
        ppr::json_string(out, scope);
        out << ",\"reason\":";
        ppr::json_string(out, reason);
        out << ",\"effective_mode\":";
        ppr::json_string(out, effective_mode);
        out << '}';
    };

    const auto write_effective_config = [&](std::ostream & out) {
        const auto emit_cap_tail = [&](const char * key, ppr::ConfigSource src) {
            out << ",\"source\":\"" << ppr::config_source_name(src) << '"';
            if (src == ppr::ConfigSource::config_dir || src == ppr::ConfigSource::file) {
                const auto it = s.cap_source_files.find(key);
                if (it != s.cap_source_files.end() && !it->second.empty()) {
                    out << ",\"source_file\":";
                    ppr::json_string(out, it->second);
                }
            }
            out << '}';
        };
        const auto emit_u64 = [&](const char * key, std::uint64_t req, std::uint64_t eff, ppr::ConfigSource src, bool comma) {
            if (comma) out << ',';
            out << '"' << key << "\":{\"requested\":" << req << ",\"effective\":" << eff;
            emit_cap_tail(key, src);
        };
        const auto emit_str = [&](const char * key, std::string_view req, std::string_view eff, ppr::ConfigSource src, bool comma) {
            if (comma) out << ',';
            out << '"' << key << "\":{\"requested\":";
            ppr::json_string(out, req);
            out << ",\"effective\":";
            ppr::json_string(out, eff);
            emit_cap_tail(key, src);
        };
        const auto emit_bool = [&](const char * key, bool req, bool eff, ppr::ConfigSource src, bool comma) {
            if (comma) out << ',';
            out << '"' << key << "\":{\"requested\":" << (req ? "true" : "false")
                << ",\"effective\":" << (eff ? "true" : "false");
            emit_cap_tail(key, src);
        };
        out << "{\"provenance\":";
        s.resolved_runtime.write_provenance_json(out);
        out << ",\"capacity\":{";
        emit_str("memory-profile",
                 ppr::memory_profile_name(static_cast<ppr::MemoryProfile>(s.capacity.profile)),
                 ppr::memory_profile_name(static_cast<ppr::MemoryProfile>(s.capacity.profile)),
                 s.cap_sources.memory_profile, false);
        emit_u64("budget", s.budget, effective.budget, s.cap_sources.budget, true);
        emit_u64("slots", s.slots, effective.slots, s.cap_sources.slots, true);
        emit_str("cs-policy",
                 ppr::cs_policy_name(s.cs.policy),
                 ppr::cs_policy_name(static_cast<ppr::CsPolicy>(effective.cs_policy)),
                 s.cap_sources.cs_policy, true);
        emit_u64("cs-budget", s.cs.budget, effective.cs_bytes, s.cap_sources.cs_budget, true);
        emit_u64("cs-layer-slots", s.cs.layer_slots, s.cs.layer_slots, s.cap_sources.cs_layer_slots, true);
        emit_bool("prefetch", s.capacity.prefetch_enabled, effective.hs_slots != 0, s.cap_sources.prefetch, true);
        emit_u64("prefetch-slots", s.prefetch, effective.hs_slots, s.cap_sources.prefetch_slots, true);
        emit_u64("hs-budget", s.capacity.hs_budget_bytes, s.capacity.hs_budget_bytes, s.cap_sources.hs_budget, true);
        emit_u64("memory-budget", s.capacity.host_limit_bytes, s.capacity.host_limit_bytes, s.cap_sources.memory_budget, true);
        emit_u64("memory-calibrated-bytes", s.capacity.calibrated_bytes, s.capacity.calibrated_bytes, s.cap_sources.memory_calibrated_bytes, true);
        emit_u64("memory-reserve", s.capacity.reserve_bytes, s.capacity.reserve_bytes, s.cap_sources.memory_reserve, true);
        out << "},\"runtime\":";
        s.resolved_runtime.write_json(out);
        out << '}';
    };

    if (!s.effective_config_out.empty()) {
        try {
            auto eff_out = output(s.effective_config_out);
            write_effective_config(eff_out);
            eff_out << '\n';
            eff_out.close();
        } catch (const std::exception & err) {
            diagnostic_failures.push_back({"effective-config-out", s.effective_config_out, err.what()});
            std::cerr << "PPR diagnostic write failed (effective-config-out='"
                      << s.effective_config_out << "'): " << err.what() << '\n';
        }
    }
#endif

    const bool all_pos_logits = s.all_position_logits.value_or(s.logits || observe_routes);
#if PPR_ON_DEMAND
    const int actual_gpu_layers = (s.n_gpu_layers > 0 && !selected_gpus.empty())
        ? std::min<int>(s.n_gpu_layers, llama_model_n_layer(model.get()))
        : 0;
#else
    bool has_any_gpu = false;
    for (std::size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        const auto dt = ggml_backend_dev_type(ggml_backend_dev_get(i));
        if (dt == GGML_BACKEND_DEVICE_TYPE_GPU || dt == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            has_any_gpu = true;
            break;
        }
    }
    const int actual_gpu_layers = (s.n_gpu_layers > 0 && has_any_gpu)
        ? std::min<int>(s.n_gpu_layers, llama_model_n_layer(model.get()))
        : 0;
#endif
    auto metadata = output(directory / "run.json");
    metadata << "{\"engine\":\"" << (PPR_ON_DEMAND ? "ondemand" : "reference")
             << "\",\"commit\":\"" PPR_ENGINE_COMMIT "\",\"tree\":\"" PPR_ENGINE_TREE
                "\",\"adapter_patch_sha256\":\"" PPR_ADAPTER_PATCH_SHA256
                "\",\"compiler\":\"" PPR_COMPILER "\",\"libraries\":";
    write_libraries(metadata);
    metadata << ",\"model_path\":";
    ppr::json_string(metadata, std::filesystem::canonical(model_path).string());
    metadata << ",\"model_identity\":";
    ppr::write_identity(metadata, source->identity());
    metadata << ",\"vocab\":" << vocab << ",\"layers\":" << source->layers() << ",\"expert_count\":"
             << source->experts() << ",\"top_k\":" << source->top_k()
             << ",\"logits_format\":\"f32le\",\"all_position_logits\":" << (all_pos_logits ? "true" : "false")
             << ",\"logits_written\":" << (s.logits ? "true" : "false")
             << ",\"gpu_layers\":" << actual_gpu_layers
             << ",\"model_gpu_layers\":" << actual_gpu_layers
#if PPR_ON_DEMAND
             << ",\"requested_backend\":\"" << ppr::backend_preference_name(s.resolved_runtime.backend) << '"'
             << ",\"resolved_backend\":\"" << ppr::backend_preference_name(detected_backend) << '"'
#endif
             << ",\"use_extra_bufts\":false,\"moe_cache_size\":0,\"load_mode\":\""
             << (s.load_mode == LLAMA_LOAD_MODE_MMAP ? "mmap" : "none")
             << "\",\"native_mmap\":"
             << (PPR_ON_DEMAND ? "false" : (s.load_mode == LLAMA_LOAD_MODE_MMAP ? "true" : "false"))
             << ",\"weight_mapping\":\""
             << (PPR_ON_DEMAND ? (s.load_mode == LLAMA_LOAD_MODE_MMAP ? "non-experts" : "none")
                               : (s.load_mode == LLAMA_LOAD_MODE_MMAP ? "all" : "none"))
             << '"';
#if PPR_ON_DEMAND
    if (s.load_mode == LLAMA_LOAD_MODE_MMAP && !s.resolved_runtime.nonexpert_pack.empty()) {
        metadata << ",\"nonexpert_pack\":";
        ppr::json_string(metadata, s.resolved_runtime.nonexpert_pack);
    }
    metadata << ",\"slot_pool_config\":" << (s.resolved_runtime.slot_pool_enabled ? "true" : "false")
             << ",\"heavy_probe_active\":" << (observe_routes ? "true" : "false")
             << ",\"effective_config\":";
    write_effective_config(metadata);
    if (!s.training_store.empty()) {
        metadata << ",\"optional_cache_degradation\":";
        write_degradation(metadata, false);
    }
#else
    metadata << ",\"heavy_probe_active\":" << (observe_routes ? "true" : "false");
#endif
    metadata << ",\"routes\":" << (s.routes ? "true" : "false")
             << ",\"context\":" << llama_n_ctx(context.get()) << ",\"batch\":" << llama_n_batch(context.get())
             << ",\"microbatch\":" << llama_n_ubatch(context.get()) << ",\"chunk\":" << s.chunk
             << ",\"threads\":" << s.threads
             << ",\"n_threads\":" << context_params.n_threads
             << ",\"n_threads_batch\":" << context_params.n_threads_batch
#if PPR_ON_DEMAND
             << ",\"outer_pool_threads\":" << outer_threads
             << ",\"outer_pool_poll\":" << tp_params.poll
#endif
             << ",\"prefill\":";
    json_array(metadata, s.prompt);
    metadata << ",\"decode\":";
    json_array(metadata, s.decode);
    metadata << ",\"model_load\":{";
    write_io(metadata, load_start, load_end);
    metadata << '}';
    write_stats(metadata, context.get());
#if PPR_ON_DEMAND
    if (s.prefetch) {
        metadata << ",\"prefetch_slots\":" << s.prefetch << ",\"predictor\":";
        ppr::json_string(metadata, linear_runner ? "f12-g12e-lin" :
                         oracle ? "oracle" : mlp ? "mlp-7-plus-1" :
                         active_artifact.empty() ? "traditional" : "tiny-gru-plus-traditional");
        if (!active_artifact.empty()) {
            metadata << ",\"predictor_artifact\":";
            ppr::json_string(metadata, active_artifact);
        }
    }
    if (s.recovery.attempts) {
        metadata << ",\"recovery\":{\"attempts\":" << s.recovery.attempts
                 << ",\"tokens\":" << s.recovery.tokens << ",\"input_bytes\":" << s.recovery.input_bytes
                 << ",\"time_ms\":" << s.recovery.time.count() << '}';
    }
#endif
    metadata << "}\n";
    metadata.close();

    std::size_t position = 0;
#if PPR_ON_DEMAND
    const auto prompt_batches = (s.prompt.size() - 1) / s.chunk + 1;
    const auto input_at = [&](std::size_t i) -> ppr::ReplayBatch {
        if (i < prompt_batches) {
            const auto begin = i * s.chunk;
            return {s.prompt.data() + begin, std::min<std::size_t>(s.chunk, s.prompt.size() - begin)};
        }
        if (i - prompt_batches < s.decode.size()) {
            return {s.decode.data() + (i - prompt_batches), 1};
        }
        return {};
    };
    std::vector<ppr::RoutePosition> route_shard;
    std::size_t saved_positions = 0, capture_gaps = 0, capture_dropped_queue_full = 0;
    std::size_t capture_incomplete_positions = 0;
    std::string last_incomplete_reason;
    bool capture_disabled = (!training && !s.training_store.empty());
    constexpr std::size_t shard_positions = 64;
    const std::size_t capture_queue_cap = s.resolved_runtime.capture_queue_shards;
    const std::size_t capture_flush_batch = std::min(ppr::TrainingStore::record_batch_limit, capture_queue_cap);
    std::vector<std::vector<ppr::RoutePosition>> training_batch;
    const auto flush_training = [&] {
        if (!route_shard.empty()) {
            if (capture_disabled || training_batch.size() >= capture_queue_cap) {
                capture_gaps += route_shard.size();
                if (!capture_disabled) {
                    capture_dropped_queue_full += route_shard.size();
                }
                route_shard.clear();
            } else {
                training_batch.push_back(std::move(route_shard));
                route_shard.clear();
            }
        }
        if (training_batch.empty() || capture_disabled || !training) {
            return;
        }
        try {
            saved_positions += training->record_batch(s.stream, s.family, s.purpose,
                                                       ppr::TrainingOrigin::local, training_batch);
        } catch (const std::exception & error) {
            capture_disabled = true;
            runtime_capture_error = error.what();
            for (const auto & shard : training_batch) {
                capture_gaps += shard.size();
            }
            std::cerr << "route capture stopped: " << error.what() << '\n';
        }
        training_batch.clear();
    };
    std::vector<llama_ppr_prediction> prepared;
    std::uint64_t prediction_revision = 0;
    if (oracle && oracle_next_layer_all && s.prefetch < source->top_k()) {
        throw std::invalid_argument("PPR_ORACLE_NEXT_LAYER_ALL requires --prefetch-slots >= model top_k");
    }
    if (predictor) {
        capture.observe_site([&](std::size_t site, const ppr::ExpertSet & actual) {
            if (position < s.prompt.size() || site + 1 >= model_virt_layers) {
                return;
            }
            if (oracle && oracle_next_layer_all) {
                const auto next_layer = static_cast<std::uint32_t>(site + 1);
                const auto & ids = oracle->actual(position, next_layer);
                std::vector<llama_ppr_prediction> next_reqs;
                next_reqs.reserve(std::min(s.prefetch, ids.size()));
                for (const auto id : ids) {
                    if (next_reqs.size() >= s.prefetch) {
                        break;
                    }
                    next_reqs.push_back({position, next_layer, id});
                }
                if (llama_ppr_replace_predictions(context.get(), ++prediction_revision,
                                                  next_reqs.data(), next_reqs.size())) {
                    prepared = std::move(next_reqs);
                }
                return;
            }
            auto combined = prepared;
            bool changed = false;
            for (const auto & c : predictor->spatial(site, site + 1, actual)) {
                if (combined.size() >= s.prefetch || c.support < 4 || c.score <= 0.10f) {
                    break;
                }
                if (std::none_of(combined.begin(), combined.end(), [&](const auto & item) {
                        return item.layer == site + 1 && item.expert == c.expert;
                    })) {
                    const auto layer = static_cast<std::uint32_t>(site + 1);
                    auto expert = c.expert;
                    if (oracle) {
                        const auto & ids = oracle->actual(position, layer);
                        const auto next = std::find_if(ids.begin(), ids.end(), [&](auto id) {
                            return std::none_of(combined.begin(), combined.end(), [&](const auto & item) {
                                return item.layer == layer && item.expert == id;
                            });
                        });
                        if (next == ids.end()) {
                            break;
                        }
                        expert = *next;
                    }
                    combined.push_back({position, layer, expert});
                    changed = true;
                }
            }
            if (changed && llama_ppr_replace_predictions(context.get(), ++prediction_revision,
                    combined.data(), combined.size())) {
                prepared = std::move(combined);
            }
        });
    }
    std::ofstream recovery_log;
    if (s.recovery.attempts) {
        recovery_log = output(directory / "recovery.jsonl");
    }
    const auto record = [&](const ppr::RecoveryRecord & event) {
        if (!recovery_log.is_open()) {
            return;
        }
        const auto & progress = event.progress;
        recovery_log << "{\"event\":";
        ppr::json_string(recovery_log, ppr::recovery_event_name(event.event));
        recovery_log << ",\"reason\":";
        ppr::json_string(recovery_log, event.reason);
        recovery_log << ",\"failure\":";
        ppr::json_string(recovery_log, ppr::forward_failure_name(event.result.failure));
        recovery_log << ",\"batch\":" << event.batch << ",\"engine_status\":" << event.result.engine_status
                     << ",\"committed_tokens\":" << progress.committed_tokens << ",\"attempts\":" << progress.attempts
                     << ",\"replayed_tokens\":" << progress.replayed_tokens << ",\"replayed_bytes\":" << progress.replayed_bytes
                     << ",\"epoch\":" << progress.epoch;
        if (context && event.result.engine_status != 0) {
            if (const auto * detail = llama_ppr_expert_error(context.get())) {
                recovery_log << ",\"detail\":";
                ppr::json_string(recovery_log, detail);
            }
        }
        if (context) {
            write_stats(recovery_log, context.get());
        }
        recovery_log << "}\n";
        recovery_log.flush();
    };
#endif
#if PPR_ON_DEMAND
    const auto batch_phase = [&](const llama_token * ptr, std::size_t cnt) -> llama_ppr_batch_phase {
        const auto * p_begin = s.prompt.data();
        const auto * p_end = p_begin + s.prompt.size();
        std::less<const llama_token *> lt;
        if (!lt(ptr, p_begin) && lt(ptr, p_end)) {
            return (ptr + cnt == p_end) ? LLAMA_PPR_PHASE_PREFILL_FINAL : LLAMA_PPR_PHASE_PREFILL;
        }
        return LLAMA_PPR_PHASE_DECODE;
    };
#endif
    const auto execute = [&](llama_token * input, std::size_t count, bool replay) -> int {
        capture.reset();
        using BatchExtPtr = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>;
        BatchExtPtr batch(llama_batch_ext_init(context.get()), &llama_batch_ext_free);
        if (!batch) {
            return -1;
        }
        llama_memory_t mem = llama_get_memory(context.get());
        const llama_pos base_pos = mem ? (llama_memory_seq_pos_max(mem, 0) + 1) : 0;
        for (std::size_t i = 0; i < count; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, input[i]);
            if (idx < 0) {
                return -1;
            }
            const llama_pos pos = base_pos + static_cast<llama_pos>(i);
            const bool want_logits = all_pos_logits || (i + 1 == count);
            if (!llama_batch_ext_set_pos(batch.get(), idx, &pos) ||
                !llama_batch_ext_set_output_logits(batch.get(), idx, want_logits)) {
                return -1;
            }
        }
        capture.allow_site_observation(!replay);
#if PPR_ON_DEMAND
        llama_ppr_set_batch_phase(context.get(), batch_phase(input, count));
#endif
        const int result = llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        llama_synchronize(context.get());
        if (replay) {
            capture.reset();
        }
        return result;
    };
    const auto forward = [&](llama_token * input, std::size_t count, const char * phase) {
        const auto before = process_io();
        const auto start = std::chrono::steady_clock::now();
        int result;
#if PPR_ON_DEMAND
        result = recovery.forward(input_at,
            [&](ppr::ReplayBatch batch, bool replay) {
                // The llama API takes a mutable pointer and does not change token IDs.
                const auto code = execute(const_cast<llama_token *>(batch.tokens), batch.count, replay);
                return forward_result(context.get(), code);
            },
            [&] {
                prepared.clear();
                context.reset(); // Synchronous decode and synchronize established CPU quiescence.
                try {
                    source->verify_identity();
                } catch (const ppr::Error &) {
                    return false;
                }
                context.reset(llama_init_from_model(model.get(), context_params));
                if (!context) {
                    return false;
                }
                llama_attach_threadpool(context.get(), tp.get(), tp.get());
                return true;
            },
            record).engine_status;
#else
        result = execute(input, count, false);
#endif
        const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start);
        const auto after = process_io();

        steps << "{\"phase\":\"" << phase << "\",\"position\":" << position << ",\"count\":" << count
              << ",\"result\":" << result << ",\"elapsed_ms\":" << elapsed.count() << ',';
        write_io(steps, before, after);
        write_stats(steps, context.get());
        if (result != 0) {
#if PPR_ON_DEMAND
            if (const auto * error = llama_ppr_expert_error(context.get())) {
                steps << ",\"error\":";
                ppr::json_string(steps, error);
            }
#endif
            steps << "}\n";
            steps.flush();
            throw std::runtime_error("forward failed at position " + std::to_string(position));
        }
        std::size_t route_nonfinite = 0;
        if (s.routes) {
            try {
                route_nonfinite = capture.write(routes, input, position, count);
            } catch (const std::exception & error) {
                steps << ",\"capture_error\":";
                ppr::json_string(steps, error.what());
                steps << "}\n";
                steps.flush();
                throw;
            }
        } else if (observe_routes) {
            try {
                capture.check_failure();
            } catch (const std::exception & error) {
                steps << ",\"capture_error\":";
                ppr::json_string(steps, error.what());
                steps << "}\n";
                steps.flush();
                throw;
            }
        }
        std::size_t nonfinite = 0;
        if (count > 0) {
            const std::size_t logit_begin = all_pos_logits ? 0 : (count - 1);
            for (std::size_t i = logit_begin; i < count; ++i) {
                const auto * row = llama_get_logits_ith(context.get(), static_cast<int32_t>(i));
                if (!row) {
                    throw std::runtime_error("missing logits row");
                }
                nonfinite += std::count_if(row, row + vocab, [](float v) { return !std::isfinite(v); });
                if (s.logits) {
                    logits.write(reinterpret_cast<const char *>(row), vocab * sizeof(float));
                }
            }
        }
        steps << ",\"nonfinite_logits\":" << nonfinite << ",\"nonfinite_routes\":" << route_nonfinite << "}\n";
#if PPR_ON_DEMAND
        if (predictor || (!s.training_store.empty() && !s.stream.empty())) {
            const auto phase = position < s.prompt.size() ? ppr::RoutePhase::prefill : ppr::RoutePhase::decode;
            const auto route_chk = capture.check_complete(count);
            const bool step_routes_complete = (route_chk.status == RouteCapture::Completeness::complete);
            if (!step_routes_complete && !s.training_store.empty() && !s.stream.empty() && training && !capture_disabled) {
                last_incomplete_reason = RouteCapture::describe_incomplete(route_chk, count);
                std::cerr << "training route capture skipped incomplete step at position " << position
                          << " (" << count << " tokens): " << last_incomplete_reason << '\n';
            }
            for (std::size_t i = 0; i < count; ++i) {
                if (!predictor && (!training || capture_disabled)) {
                    ++capture_gaps;
                    continue;
                }
                auto route = capture.position(position, count, i, phase);
                if (predictor) {
                    predictor->commit(route);
                }
                if (mlp) {
                    mlp->observe(route);
                }
                if (!s.training_store.empty() && !s.stream.empty()) {
                    if (!training || capture_disabled) {
                        ++capture_gaps;
                    } else if (!step_routes_complete || !capture.is_position_complete(route)) {
                        ++capture_gaps;
                        ++capture_incomplete_positions;
                    } else {
                        route_shard.push_back(std::move(route));
                        if (route_shard.size() == shard_positions) {
                            if (training_batch.size() >= capture_queue_cap) {
                                capture_dropped_queue_full += route_shard.size();
                                capture_gaps += route_shard.size();
                                route_shard.clear();
                            } else {
                                training_batch.push_back(std::move(route_shard));
                                route_shard.clear();
                                if (training_batch.size() >= capture_flush_batch) {
                                    flush_training();
                                }
                            }
                        }
                    }
                }
            }
        }
        if (predictor) {
            const auto target = position + count;
            if (target < s.prompt.size() + s.decode.size()) {
                if (oracle && oracle_next_layer_all && target >= s.prompt.size()) {
                    const auto & ids = oracle->actual(target, 0);
                    std::vector<llama_ppr_prediction> requests;
                    requests.reserve(std::min(s.prefetch, ids.size()));
                    for (const auto id : ids) {
                        if (requests.size() >= s.prefetch) {
                            break;
                        }
                        requests.push_back({target, 0, id});
                    }
                    if (llama_ppr_replace_predictions(context.get(), ++prediction_revision,
                                                      requests.data(), requests.size())) {
                        prepared = std::move(requests);
                    }
                } else {
                placements->expire(1, 0, target);
                const auto & predictions = predictor->next();
                std::optional<llama_ppr_prediction> novel;
                for (std::size_t site = 0; site < predictions.size(); ++site) {
                    std::vector<ppr::PlacementIntent> intents;
                    auto candidates = mlp && target >= s.prompt.size() ? mlp->next(site) : ppr::Candidates{};
                    if (!candidates.empty() && !novel) {
                        novel = {target, static_cast<std::uint32_t>(site), candidates.back().expert};
                    }
                    const auto & prediction = candidates.empty() ? predictions[site].combined : candidates;
                    const auto retained = prediction.size() - !candidates.empty();
                    for (std::size_t i = 0; i < retained; ++i) {
                        intents.push_back({prediction[i].expert, prediction[i].score,
                                           static_cast<std::uint32_t>(i), false});
                    }
                    placements->replace({1, 0, target, site, ppr::CandidateSource::temporal}, target, std::move(intents));
                }
                std::vector<llama_ppr_prediction> requests;
                const auto temporal_slots = s.prefetch > 1 ? s.prefetch - 1 : s.prefetch;
                while (requests.size() < temporal_slots - novel.has_value()) {
                    const auto next = placements->next(ppr::Capacity::sufficient);
                    if (!next) {
                        break;
                    }
                    const auto tgt = next->scope.target;
                    const auto site = static_cast<std::uint32_t>(next->scope.site);
                    auto expert = next->intent.expert;
                    if (oracle) {
                        const auto rank = std::count_if(requests.begin(), requests.end(),
                                                       [site](const auto & item) { return item.layer == site; });
                        const auto & ids = oracle->actual(tgt, site);
                        if (static_cast<std::size_t>(rank) >= ids.size()) {
                            continue;
                        }
                        expert = ids[rank];
                    }
                    requests.push_back({tgt, site, expert});
                }
                if (novel) {
                    requests.push_back(*novel);
                }
                if (llama_ppr_replace_predictions(context.get(), ++prediction_revision, requests.data(), requests.size())) {
                    prepared = std::move(requests);
                }
                }
            }
        }
#endif
        position += count;
    };

    for (std::size_t i = 0; i < s.prompt.size(); i += s.chunk) {
        forward(s.prompt.data() + i, std::min<std::size_t>(s.chunk, s.prompt.size() - i), "prefill");
    }
#if PPR_ON_DEMAND
    if (linear_runner && !s.decode.empty()) {
        linear_runner->begin_turn_decode(s.prompt.size());
    }
#endif
    for (auto & token : s.decode) {
#if PPR_ON_DEMAND
        if (linear_runner) {
            linear_runner->begin_decode_token(position, token);
        }
#endif
        forward(&token, 1, "decode");
#if PPR_ON_DEMAND
        if (linear_runner) {
            linear_runner->end_decode_token(position);
        }
#endif
    }
#if PPR_ON_DEMAND
    if (!s.training_store.empty() && !s.stream.empty()) {
        flush_training();
        const auto cap_path = directory / "training_capture.json";
        try {
            auto summary = output(cap_path);
            summary << "{\"saved_positions\":" << saved_positions << ",\"gap_positions\":" << capture_gaps
                    << ",\"incomplete_observation_positions\":" << capture_incomplete_positions
                    << ",\"dropped_queue_full_positions\":" << capture_dropped_queue_full
                    << ",\"capture_queue_shards\":" << capture_queue_cap
                    << ",\"disabled_after_error\":" << (capture_disabled ? "true" : "false")
                    << ",\"last_incomplete_reason\":";
            ppr::json_string(summary, last_incomplete_reason);
            summary << ",\"degradation\":";
            write_degradation(summary, true);
            summary << "}\n";
            summary.close();
        } catch (const std::exception & err) {
            diagnostic_failures.push_back({"training-capture-summary", cap_path.string(), err.what()});
            std::cerr << "PPR diagnostic write failed (training_capture.json): " << err.what() << '\n';
        }
    }
    if (linear_runner && !s.resolved_runtime.linear_predictor_stats_out.empty()) {
        const auto & lp_path = s.resolved_runtime.linear_predictor_stats_out;
        try {
            auto lp_out = output(lp_path);
            lp_out << linear_runner->summary_json() << '\n';
            lp_out.close();
        } catch (const std::exception & err) {
            diagnostic_failures.push_back({"linear-predictor-stats-out", lp_path, err.what()});
            std::cerr << "PPR diagnostic write failed (linear-predictor-stats-out='"
                      << lp_path << "'): " << err.what() << '\n';
        }
    }
    if (predictor) {
        auto summary = output(directory / "prediction.json");
        const auto metrics = predictor->metrics();
        summary << "{\"comparisons\":" << metrics.comparisons
                << ",\"temporal_hits\":" << metrics.temporal_hits
                << ",\"neural_hits\":" << metrics.neural_hits
                << ",\"combined_hits\":" << metrics.combined_hits
                << ",\"shadow_sites\":" << metrics.shadow_sites
                << ",\"placement_sorts\":" << placements->sorts();
        write_stats(summary, context.get());
        summary << "}\n";
        summary.close();
    }
#endif
    logits.close();
    steps.close();
    if (s.routes) {
        routes.close();
    }
    auto complete = output(directory / "complete.json");
    complete << "{\"positions\":" << position;
    write_stats(complete, context.get());
#if PPR_ON_DEMAND
    if (const std::size_t hs_len = llama_ppr_get_hetero_summary_json(context.get(), nullptr, 0); hs_len > 0) {
        std::string hs_json(hs_len + 1, '\0');
        llama_ppr_get_hetero_summary_json(context.get(), hs_json.data(), hs_json.size());
        hs_json.resize(hs_len);
        complete << ",\"hetero_summary\":" << hs_json;
    }
    if (linear_runner) {
        complete << ",\"linear_predictor\":" << linear_runner->summary_json();
    }
    if (!s.training_store.empty()) {
        complete << ",\"optional_cache_degradation\":";
        write_degradation(complete, true);
    }
    if (!diagnostic_failures.empty()) {
        complete << ",\"diagnostic_write_failures\":[";
        for (std::size_t i = 0; i < diagnostic_failures.size(); ++i) {
            if (i) complete << ',';
            complete << "{\"component\":";
            ppr::json_string(complete, diagnostic_failures[i].component);
            complete << ",\"path\":";
            ppr::json_string(complete, diagnostic_failures[i].path);
            complete << ",\"reason\":";
            ppr::json_string(complete, diagnostic_failures[i].reason);
            complete << '}';
        }
        complete << ']';
    }
#endif
    complete << "}\n";
    complete.close();
}

} // namespace

int main(int argc, char ** argv) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    const uint32_t one = 1;
    if (*reinterpret_cast<const unsigned char *>(&one) != 1) {
        std::cerr << "replay requires a little-endian host\n";
        return 2;
    }
    if (argc < 5) {
        std::cerr << "Usage: ppr-replay MODEL NEW_OUTPUT_DIR PREFILL_IDS DECODE_IDS "
                     "[--ctx N] [--batch N] [--ubatch N] [--chunk N] [--threads N] [--routes 0|1 --logits 0|1 --all-position-logits 0|1] [--load-mode mmap|none]"
#if PPR_ON_DEMAND
                     " [--budget BYTES] [--slots N] [--recovery-attempts N --recovery-tokens N"
                     " --recovery-bytes N --recovery-ms N]"
                     " [--cs-policy single|shared|fixed] [--cs-budget BYTES] [--cs-layer-slots N]"
                     " [--slot-pool 0|1] [--slot-class-weights W0,W1,...] [--slot-pool-stats-out PATH]"
                     " [--io-engine pread|io_uring|auto] [--io-uring-qd N] [--direct-io 0|1|prefill|auto] [--io-uring-direct 0|1|prefill|auto]"
                     " [--io-uring-direct-slots N] [--cs-pretouch 0|1]"
                     " [--expert-fadv-random 0|1] [--expert-fadv-dontneed 0|1] [--nonexpert-pack PATH]"
                     " [--hetero-resident-mode auto|off] [--hetero-resident-routes on|off] [--hetero-adaptive-ubatch 0|1] [--hetero-driver-reserve BYTES]"
                     " [--prefill-cs-retain all|skip|last_token] [--prefill-double-buffer 0|1] [--prefill-coalesce-read 0|1]"
                     " [--p0-io-threads N] [--p0-max-rounds N] [--store-recovery-ms N] [--store-recovery-scan-limit N]"
                     " [--capture-queue-shards N] [--effective-config-out PATH]"
                     " [--config FILE | --capacity-config FILE] [--memory-profile manual|conservative|balanced|aggressive]"
                     " [--memory-budget BYTES] [--memory-calibrated-bytes BYTES] [--memory-reserve BYTES]"
                     " [--prefetch 0|1] [--prefetch-direct 0|1] [--hs-budget BYTES] [--prefetch-slots N]"
                     " [--linear-predictor PATH] [--linear-predictor-tau F] [--linear-predictor-max-per-layer N]"
                     " [--linear-predictor-gate auto|on|off] [--linear-predictor-min-ctx N]"
                     " [--linear-predictor-window-ratio F] [--linear-predictor-min-io-share F]"
                     " [--linear-predictor-eval-steps N] [--linear-predictor-min-hit-rate F]"
                     " [--linear-predictor-stats-out PATH]"
                     " [--dump-router-signals PATH]"
                     " [--predictor-weights PATH --route-model ID]"
                     " [--prefetch-oracle PATH | --prefetch-mlp PATH --route-model ID]"
                     " [--training-store PATH --route-model ID --route-stream ID --route-family ID --route-purpose train|holdout]"
#endif
                     "\nUse comma-separated token IDs and an empty string for no decode tokens.\n";
        return 2;
    }
    try {
        if (std::getenv("PPR_TRACE_LAYER")) {
            throw std::invalid_argument("unset the historical PPR_TRACE_LAYER probe before replay");
        }
        auto config = settings(argc, argv);
        run(argv[1], argv[2], config);
        return 0;
    } catch (const ppr::Error & error) {
        ppr::write_error(std::cerr, error);
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
    }
    return 1;
}
