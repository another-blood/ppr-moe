#include "ppr/runtime_config.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <utility>

namespace ppr {
namespace {

thread_local std::optional<RuntimeOptions> tls_local_runtime_options;

void write_json_escaped(std::ostream & out, std::string_view text) {
    out << '"';
    for (const unsigned char ch : text) {
        if (ch == '"' || ch == '\\') {
            out << '\\' << static_cast<char>(ch);
        } else if (ch == '\n') {
            out << "\\n";
        } else if (ch == '\r') {
            out << "\\r";
        } else if (ch == '\t') {
            out << "\\t";
        } else if (ch < 0x20) {
            constexpr char hex[] = "0123456789abcdef";
            out << "\\u00" << hex[ch >> 4] << hex[ch & 0x0f];
        } else {
            out << static_cast<char>(ch);
        }
    }
    out << '"';
}

bool equals_ci(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

std::string_view trim_ascii(std::string_view value) {
    const auto begin = value.find_first_not_of(" \t\r");
    if (begin == value.npos) {
        return {};
    }
    return value.substr(begin, value.find_last_not_of(" \t\r") - begin + 1);
}

std::string strip_key_prefix(std::string_view key) {
    const std::string_view canon = canonical_config_key(key);
    if (canon.size() >= 2 && canon[0] == '-' && canon[1] == '-') {
        return std::string(canon.substr(2));
    }
    if (!canon.empty() && canon[0] == '-') {
        return std::string(canon.substr(1));
    }
    return std::string(canon);
}

const char * nonempty_env(const char * name) {
    const char * value = std::getenv(name);
    return (value && *value != '\0') ? value : nullptr;
}

const std::string * lookup_source_file(const LayeredRuntimeOptions & layer, std::string_view key) {
    const auto it = layer.source_files.find(std::string(key));
    return it != layer.source_files.end() ? &it->second : nullptr;
}

template <class T>
T pick_layered_option(const char * key,
                      const std::optional<T> & cli_val,
                      const std::optional<T> & file_val,
                      const LayeredRuntimeOptions & files_layer,
                      const std::optional<T> & dir_val,
                      const LayeredRuntimeOptions & dir_layer,
                      const std::optional<T> & env_val,
                      const std::optional<T> & preset_val,
                      const std::unordered_map<std::string, std::string> & preset_reasons,
                      T def_val,
                      ConfigSource & src_out,
                      std::unordered_map<std::string, std::string> & out_files,
                      std::unordered_map<std::string, std::string> & out_reasons) {
    if (cli_val.has_value()) {
        src_out = ConfigSource::cli;
        return *cli_val;
    }
    if (file_val.has_value()) {
        src_out = ConfigSource::file;
        if (const auto * sf = lookup_source_file(files_layer, key)) {
            out_files[key] = *sf;
        }
        return *file_val;
    }
    if (dir_val.has_value()) {
        src_out = ConfigSource::config_dir;
        if (const auto * sf = lookup_source_file(dir_layer, key)) {
            out_files[key] = *sf;
        }
        return *dir_val;
    }
    if (env_val.has_value()) {
        src_out = ConfigSource::env;
        return *env_val;
    }
    if (preset_val.has_value()) {
        src_out = ConfigSource::auto_preset;
        const auto it = preset_reasons.find(key);
        if (it != preset_reasons.end()) {
            out_reasons[key] = it->second;
        }
        return *preset_val;
    }
    src_out = ConfigSource::default_value;
    return def_val;
}

bool parent_suppresses(bool parent_off, ConfigSource parent_src, ConfigSource candidate_src) noexcept {
    return parent_off && static_cast<int>(parent_src) > static_cast<int>(candidate_src);
}

template <class T>
std::optional<T> filter_by_parent(const std::optional<T> & val,
                                  bool parent_off,
                                  ConfigSource parent_src,
                                  ConfigSource layer_src) {
    return parent_suppresses(parent_off, parent_src, layer_src) ? std::nullopt : val;
}

} // namespace

const char * config_source_name(ConfigSource source) noexcept {
    switch (source) {
        case ConfigSource::default_value: return "default";
        case ConfigSource::auto_preset: return "auto_preset";
        case ConfigSource::env: return "env";
        case ConfigSource::config_dir: return "config_dir";
        case ConfigSource::file: return "file";
        case ConfigSource::cli: return "cli";
    }
    return "default";
}

const char * io_engine_name(IoEngine engine) noexcept {
    switch (engine) {
        case IoEngine::pread: return "pread";
        case IoEngine::io_uring: return "io_uring";
        case IoEngine::auto_select: return "auto";
    }
    return "pread";
}

const char * io_direct_mode_name(IoDirectMode mode) noexcept {
    switch (mode) {
        case IoDirectMode::off: return "0";
        case IoDirectMode::all: return "1";
        case IoDirectMode::prefill_only: return "prefill";
        case IoDirectMode::auto_select: return "auto";
    }
    return "0";
}

const char * prefill_cs_retain_name(PrefillCsRetain retain) noexcept {
    switch (retain) {
        case PrefillCsRetain::all: return "all";
        case PrefillCsRetain::skip: return "skip";
        case PrefillCsRetain::last_token: return "last_token";
    }
    return "all";
}

const char * linear_predictor_gate_name(LinearPredictorGateMode mode) noexcept {
    switch (mode) {
        case LinearPredictorGateMode::auto_gate: return "auto";
        case LinearPredictorGateMode::always_on: return "on";
        case LinearPredictorGateMode::always_off: return "off";
    }
    return "auto";
}

const char * auto_opt_mode_name(AutoOptMode mode) noexcept {
    switch (mode) {
        case AutoOptMode::off: return "off";
        case AutoOptMode::on: return "on";
    }
    return "on";
}

const char * env_class_name(EnvClass env_class) noexcept {
    switch (env_class) {
        case EnvClass::type_a: return "type_a";
        case EnvClass::type_b: return "type_b";
        case EnvClass::type_c: return "type_c";
        case EnvClass::cpu_fallback: return "cpu_fallback";
    }
    return "cpu_fallback";
}

const char * backend_preference_name(BackendPreference backend) noexcept {
    switch (backend) {
        case BackendPreference::auto_select: return "auto";
        case BackendPreference::cpu: return "cpu";
        case BackendPreference::hip: return "hip";
        case BackendPreference::vulkan: return "vulkan";
        case BackendPreference::cuda: return "cuda";
        case BackendPreference::metal: return "metal";
    }
    return "auto";
}

const char * flash_attn_mode_name(FlashAttnMode mode) noexcept {
    switch (mode) {
        case FlashAttnMode::auto_select: return "auto";
        case FlashAttnMode::on: return "on";
        case FlashAttnMode::off: return "off";
    }
    return "auto";
}

const char * hetero_vram_policy_name(HeteroVramPolicy policy) noexcept {
    switch (policy) {
        case HeteroVramPolicy::auto_select: return "auto";
        case HeteroVramPolicy::freq_2q: return "freq";
        case HeteroVramPolicy::lru: return "lru";
    }
    return "lru";
}

const char * hetero_cold_cpu_mode_name(HeteroColdCpuMode mode) noexcept {
    switch (mode) {
        case HeteroColdCpuMode::auto_select: return "auto";
        case HeteroColdCpuMode::always_on: return "on";
        case HeteroColdCpuMode::off: return "off";
    }
    return "off";
}

const char * hetero_hs_tiering_mode_name(HeteroHsTieringMode mode) noexcept {
    switch (mode) {
        case HeteroHsTieringMode::auto_select: return "auto";
        case HeteroHsTieringMode::always_on: return "on";
        case HeteroHsTieringMode::off: return "off";
    }
    return "off";
}

std::string_view canonical_config_key(std::string_view key) noexcept {
    if (key == "--io-uring-direct") {
        return "--direct-io";
    }
    if (key == "-fa") {
        return "--flash-attn";
    }
    if (key == "--ngl") {
        return "--n-gpu-layers";
    }
    if (key == "--capacity-config") {
        return "--config";
    }
    return key;
}

void reject_config_placeholder(std::string_view key, std::string_view value) {
    if (value.empty()) {
        throw Error(Failure::invalid_group,
                    "invalid empty value for configuration option '" + std::string(key) + "'");
    }
    if (equals_ci(value, "tbd") || equals_ci(value, "todo") ||
        equals_ci(value, "null") || equals_ci(value, "unset") ||
        equals_ci(value, "n/a") || equals_ci(value, "none_tbd") ||
        (value.size() >= 2 && value.front() == '<' && value.back() == '>')) {
        throw Error(Failure::invalid_group,
                    "configuration option '" + std::string(key) +
                    "' contains unresolved placeholder '" + std::string(value) + "'");
    }
}

bool parse_config_bool(std::string_view key, std::string_view value) {
    reject_config_placeholder(key, value);
    if (value == "0") {
        return false;
    }
    if (value == "1") {
        return true;
    }
    throw Error(Failure::invalid_group,
                "invalid boolean option " + std::string(key) + "='" + std::string(value) +
                "' (expected 0 or 1)");
}

std::uint64_t parse_config_u64(std::string_view key, std::string_view value,
                               std::uint64_t min_val, std::uint64_t max_val) {
    reject_config_placeholder(key, value);
    std::uint64_t parsed = 0;
    const auto res = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (res.ec != std::errc{} || res.ptr != value.data() + value.size() ||
        parsed < min_val || parsed > max_val) {
        throw Error(Failure::invalid_group,
                    "invalid " + std::string(key) + "='" + std::string(value) +
                    "' (expected " + std::to_string(min_val) + ".." + std::to_string(max_val) + ")");
    }
    return parsed;
}

double parse_config_double(std::string_view key, std::string_view value,
                           double min_val, double max_val) {
    reject_config_placeholder(key, value);
    for (const unsigned char ch : value) {
        if (std::isspace(ch)) {
            throw Error(Failure::invalid_group,
                        "invalid " + std::string(key) + "='" + std::string(value) + "' (unexpected whitespace)");
        }
    }
    std::string tmp(value);
    char * end = nullptr;
    errno = 0;
    const double parsed = std::strtod(tmp.c_str(), &end);
    if (errno != 0 || end != tmp.c_str() + tmp.size() || !std::isfinite(parsed) ||
        parsed < min_val || parsed > max_val) {
        throw Error(Failure::invalid_group,
                    "invalid " + std::string(key) + "='" + std::string(value) +
                    "' (expected " + std::to_string(min_val) + ".." + std::to_string(max_val) + ")");
    }
    return parsed;
}

LinearPredictorGateMode parse_config_gate_mode(std::string_view key, std::string_view value) {
    reject_config_placeholder(key, value);
    if (value == "auto") {
        return LinearPredictorGateMode::auto_gate;
    }
    if (value == "on") {
        return LinearPredictorGateMode::always_on;
    }
    if (value == "off") {
        return LinearPredictorGateMode::always_off;
    }
    throw Error(Failure::invalid_group,
                "invalid " + std::string(key) + "='" + std::string(value) +
                "' (expected auto, on, or off)");
}

IoEngine parse_config_io_engine(std::string_view key, std::string_view value) {
    reject_config_placeholder(key, value);
    if (value == "pread") {
        return IoEngine::pread;
    }
    if (value == "io_uring") {
        return IoEngine::io_uring;
    }
    if (value == "auto") {
        return IoEngine::auto_select;
    }
    throw Error(Failure::invalid_group,
                "invalid " + std::string(key) + "='" + std::string(value) +
                "' (expected pread, io_uring, or auto)");
}

IoDirectMode parse_config_io_direct_mode(std::string_view key, std::string_view value) {
    reject_config_placeholder(key, value);
    if (value == "0" || value == "off") {
        return IoDirectMode::off;
    }
    if (value == "1" || value == "on") {
        return IoDirectMode::all;
    }
    if (value == "prefill") {
        return IoDirectMode::prefill_only;
    }
    if (value == "auto") {
        return IoDirectMode::auto_select;
    }
    throw Error(Failure::invalid_group,
                "invalid " + std::string(key) + "='" + std::string(value) +
                "' (expected 0/off, 1/on, prefill, or auto)");
}

PrefillCsRetain parse_config_prefill_cs_retain(std::string_view key, std::string_view value) {
    reject_config_placeholder(key, value);
    if (value == "all") {
        return PrefillCsRetain::all;
    }
    if (value == "skip") {
        return PrefillCsRetain::skip;
    }
    if (value == "last_token") {
        return PrefillCsRetain::last_token;
    }
    throw Error(Failure::invalid_group,
                "invalid " + std::string(key) + "='" + std::string(value) +
                "' (expected all, skip, or last_token)");
}

AutoOptMode parse_config_auto_opt(std::string_view key, std::string_view value) {
    reject_config_placeholder(key, value);
    if (value == "on" || value == "1") {
        return AutoOptMode::on;
    }
    if (value == "off" || value == "0") {
        return AutoOptMode::off;
    }
    throw Error(Failure::invalid_group,
                "invalid " + std::string(key) + "='" + std::string(value) +
                "' (expected on or off)");
}

EnvClass parse_config_env_class(std::string_view key, std::string_view value) {
    reject_config_placeholder(key, value);
    if (value == "type_a") {
        return EnvClass::type_a;
    }
    if (value == "type_b") {
        return EnvClass::type_b;
    }
    if (value == "type_c") {
        return EnvClass::type_c;
    }
    if (value == "cpu_fallback") {
        return EnvClass::cpu_fallback;
    }
    throw Error(Failure::invalid_group,
                "invalid " + std::string(key) + "='" + std::string(value) +
                "' (expected type_a, type_b, type_c, or cpu_fallback)");
}

EnvClassificationResult classify_runtime_env(const EnvClassificationInput & input) noexcept {
    EnvClassificationResult out;
    if (input.topology == DeviceTopologyClass::strong_uma_gpu) {
        out.env_class = EnvClass::type_b;
        out.host_hs_usable = false;
        return out;
    }
    if (input.topology != DeviceTopologyClass::discrete_gpu) {
        out.env_class = EnvClass::cpu_fallback;
        out.host_hs_usable = false;
        return out;
    }

    auto sat_add = [](std::uint64_t a, std::uint64_t b) noexcept -> std::uint64_t {
        return (a > UINT64_MAX - b) ? UINT64_MAX : (a + b);
    };
    std::uint64_t deductions = sat_add(input.non_expert_bytes, input.estimated_kv_bytes);
    deductions = sat_add(deductions, input.compute_workspace_bytes);
    deductions = sat_add(deductions, input.driver_misc_reserve_bytes);
    deductions = sat_add(deductions, input.safety_headroom_bytes);

    std::uint64_t v_net = input.total_free_vram_bytes > deductions
        ? (input.total_free_vram_bytes - deductions)
        : 0ULL;
    if (input.explicit_cs_budget_bytes.has_value() && *input.explicit_cs_budget_bytes > 0) {
        v_net = std::min(v_net, *input.explicit_cs_budget_bytes);
    }
    out.net_expert_vram_bytes = v_net;

    const double ratio = (input.model_expert_bytes > 0)
        ? (static_cast<double>(v_net) / static_cast<double>(input.model_expert_bytes))
        : 1.0;
    out.vram_coverage_ratio = ratio;

    const std::uint64_t overflow_bytes = input.model_expert_bytes > v_net
        ? (input.model_expert_bytes - v_net)
        : 0ULL;
    std::uint64_t usable_hs = 0;
    if (input.explicit_hs_budget_bytes.has_value()) {
        usable_hs = *input.explicit_hs_budget_bytes;
    } else if (input.host_mem_available_bytes > (2ULL << 30)) {
        usable_hs = input.host_mem_available_bytes - (2ULL << 30);
    }
    const std::uint64_t min_usable_hs = (overflow_bytes + 3ULL) / 4ULL; // 25% of overflow expert bytes
    out.host_hs_usable = (overflow_bytes > 0) && (usable_hs >= min_usable_hs);

    if (ratio >= 0.80 || !out.host_hs_usable) {
        out.env_class = EnvClass::type_a;
    } else {
        out.env_class = EnvClass::type_c;
    }
    return out;
}

BackendPreference parse_config_backend_preference(std::string_view key, std::string_view value,
                                                  bool allow_auto) {
    reject_config_placeholder(key, value);
    if (allow_auto && value == "auto") {
        return BackendPreference::auto_select;
    }
    if (value == "cpu") {
        return BackendPreference::cpu;
    }
    if (value == "hip") {
        return BackendPreference::hip;
    }
    if (value == "vulkan") {
        return BackendPreference::vulkan;
    }
    if (value == "cuda") {
        return BackendPreference::cuda;
    }
    if (value == "metal" || value == "mtl") {
        return BackendPreference::metal;
    }
    throw Error(Failure::invalid_group,
                "invalid " + std::string(key) + "='" + std::string(value) +
                (allow_auto ? "' (expected auto, cpu, hip, vulkan, cuda, or metal)"
                            : "' (expected cpu, hip, vulkan, cuda, or metal)"));
}

FlashAttnMode parse_config_flash_attn_mode(std::string_view key, std::string_view value) {
    reject_config_placeholder(key, value);
    if (value == "auto") {
        return FlashAttnMode::auto_select;
    }
    if (value == "on" || value == "1") {
        return FlashAttnMode::on;
    }
    if (value == "off" || value == "0") {
        return FlashAttnMode::off;
    }
    throw Error(Failure::invalid_group,
                "invalid " + std::string(key) + "='" + std::string(value) +
                "' (expected auto, on, or off)");
}

std::vector<int> parse_config_device_list(std::string_view key, std::string_view value) {
    reject_config_placeholder(key, value);
    if (value == "auto") {
        return {};
    }
    std::vector<int> out;
    std::set<int> seen;
    std::string_view rem = value;
    while (true) {
        const auto comma = rem.find(',');
        const auto token = trim_ascii(rem.substr(0, comma));
        if (token.empty()) {
            throw Error(Failure::invalid_group,
                        "invalid " + std::string(key) + "='" + std::string(value) +
                        "' (empty device index)");
        }
        const int idx = static_cast<int>(parse_config_u64(key, token, 0, 63));
        if (!seen.insert(idx).second) {
            throw Error(Failure::invalid_group,
                        "duplicate device index " + std::to_string(idx) + " in " + std::string(key));
        }
        out.push_back(idx);
        if (out.size() > 16) {
            throw Error(Failure::invalid_group,
                        "too many devices in " + std::string(key) + " (max 16)");
        }
        if (comma == rem.npos) {
            break;
        }
        rem.remove_prefix(comma + 1);
    }
    return out;
}

std::string format_config_device_list(const std::vector<int> & devices) {
    if (devices.empty()) {
        return "auto";
    }
    std::string out;
    for (std::size_t i = 0; i < devices.size(); ++i) {
        if (i) {
            out.push_back(',');
        }
        out += std::to_string(devices[i]);
    }
    return out;
}

std::vector<float> parse_config_tensor_split(std::string_view key, std::string_view value) {
    reject_config_placeholder(key, value);
    std::vector<float> out;
    std::string_view rem = value;
    while (true) {
        const auto comma = rem.find(',');
        const auto token = trim_ascii(rem.substr(0, comma));
        if (token.empty()) {
            throw Error(Failure::invalid_group,
                        "invalid " + std::string(key) + "='" + std::string(value) +
                        "' (empty weight)");
        }
        const double w = parse_config_double(key, token, 1e-6, 1e6);
        out.push_back(static_cast<float>(w));
        if (out.size() > 16) {
            throw Error(Failure::invalid_group,
                        "too many entries in " + std::string(key) + " (max 16)");
        }
        if (comma == rem.npos) {
            break;
        }
        rem.remove_prefix(comma + 1);
    }
    return out;
}

MultiGpuSplitPlan compute_auto_multi_gpu_split(const std::vector<MultiGpuCandidate> & candidates) {
    MultiGpuSplitPlan plan;
    if (candidates.empty()) {
        plan.reason = "no_gpu_candidates";
        return plan;
    }
    plan.weights.assign(candidates.size(), 0.0f);
    plan.active.assign(candidates.size(), false);

    if (candidates.size() == 1) {
        if (candidates[0].topology != DeviceTopologyClass::weak_igpu && candidates[0].usable_vram_bytes > 0) {
            plan.weights[0] = 1.0f;
            plan.active[0] = true;
            plan.reason = "single_gpu";
        } else {
            plan.reason = "single_gpu_ineligible";
        }
        return plan;
    }

    double max_bw = 0.0;
    bool all_have_bw = true;
    for (const auto & c : candidates) {
        if (c.topology == DeviceTopologyClass::weak_igpu || c.usable_vram_bytes == 0) {
            continue;
        }
        if (c.mem_bandwidth_gbps > 0.0) {
            max_bw = std::max(max_bw, c.mem_bandwidth_gbps);
        } else {
            all_have_bw = false;
        }
    }

    double sum_vram = 0.0;
    double sum_bw = 0.0;
    std::size_t active_count = 0;
    bool dropped_weak = false;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const auto & c = candidates[i];
        if (c.topology == DeviceTopologyClass::weak_igpu || c.usable_vram_bytes == 0) {
            dropped_weak = true;
            continue;
        }
        // Exclude extremely slow secondary GPUs (< 20% peak bandwidth) so they do not
        // bottleneck every token in the serial Layer Split pipeline.
        if (all_have_bw && max_bw > 0.0 && c.mem_bandwidth_gbps < 0.20 * max_bw) {
            dropped_weak = true;
            continue;
        }
        plan.active[i] = true;
        sum_vram += static_cast<double>(c.usable_vram_bytes);
        if (all_have_bw) {
            sum_bw += c.mem_bandwidth_gbps;
        }
        ++active_count;
    }

    if (active_count == 0 || sum_vram <= 0.0) {
        plan.reason = "no_eligible_active_gpus";
        return plan;
    }

    std::vector<double> raw(candidates.size(), 0.0);
    double raw_sum = 0.0;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (!plan.active[i]) {
            continue;
        }
        const double v_share = static_cast<double>(candidates[i].usable_vram_bytes) / sum_vram;
        double score = v_share;
        if (all_have_bw && sum_bw > 0.0) {
            const double b_share = candidates[i].mem_bandwidth_gbps / sum_bw;
            score = std::sqrt(v_share * b_share);
            // Cap any card's share to <= 1.5x its VRAM share to avoid OOM on a fast small-VRAM GPU.
            score = std::min(score, v_share * 1.5);
        }
        raw[i] = score;
        raw_sum += score;
    }

    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (plan.active[i] && raw_sum > 0.0) {
            plan.weights[i] = static_cast<float>(raw[i] / raw_sum);
        }
    }

    plan.reason = all_have_bw
        ? (dropped_weak ? "joint_vram_bandwidth_dropped_weak" : "joint_vram_bandwidth")
        : (dropped_weak ? "vram_weighted_dropped_weak" : "vram_weighted");
    return plan;
}

HeteroVramPolicy parse_config_hetero_vram_policy(std::string_view key, std::string_view value) {
    reject_config_placeholder(key, value);
    if (value == "auto") {
        return HeteroVramPolicy::auto_select;
    }
    if (value == "freq" || value == "2q") {
        return HeteroVramPolicy::freq_2q;
    }
    if (value == "lru") {
        return HeteroVramPolicy::lru;
    }
    throw Error(Failure::invalid_group,
                "invalid " + std::string(key) + "='" + std::string(value) +
                "' (expected auto, freq, or lru)");
}

HeteroColdCpuMode parse_config_hetero_cold_cpu(std::string_view key, std::string_view value) {
    reject_config_placeholder(key, value);
    if (value == "auto") {
        return HeteroColdCpuMode::auto_select;
    }
    if (value == "on" || value == "1" || value == "true") {
        return HeteroColdCpuMode::always_on;
    }
    if (value == "off" || value == "0" || value == "false") {
        return HeteroColdCpuMode::off;
    }
    throw Error(Failure::invalid_group,
                "invalid " + std::string(key) + "='" + std::string(value) +
                "' (expected auto, on, or off)");
}

HeteroHsTieringMode parse_config_hetero_hs_tiering(std::string_view key, std::string_view value) {
    reject_config_placeholder(key, value);
    if (value == "auto") {
        return HeteroHsTieringMode::auto_select;
    }
    if (value == "on" || value == "1" || value == "true") {
        return HeteroHsTieringMode::always_on;
    }
    if (value == "off" || value == "0" || value == "false") {
        return HeteroHsTieringMode::off;
    }
    throw Error(Failure::invalid_group,
                "invalid " + std::string(key) + "='" + std::string(value) +
                "' (expected auto, on/1, or off/0)");
}

std::optional<std::uint64_t> parse_optional_u64_env_with_alias(const char * primary_env,
                                                               const char * alias_env,
                                                               std::uint64_t min_val,
                                                               std::uint64_t max_val) {
    std::optional<std::uint64_t> primary_val;
    std::optional<std::uint64_t> alias_val;
    if (primary_env) {
        if (const char * v = nonempty_env(primary_env)) {
            primary_val = parse_config_u64(primary_env, v, min_val, max_val);
        }
    }
    if (alias_env) {
        if (const char * v = nonempty_env(alias_env)) {
            alias_val = parse_config_u64(alias_env, v, min_val, max_val);
        }
    }
    if (primary_val.has_value() && alias_val.has_value() && *primary_val != *alias_val) {
        throw Error(Failure::invalid_group,
                    std::string("conflicting environment variables ") + primary_env +
                    " and " + alias_env);
    }
    return primary_val.has_value() ? primary_val : alias_val;
}

bool ProfileMatchSpec::empty() const noexcept {
    return !arch.has_value() && !layers.has_value() && !experts.has_value() &&
           !top_k.has_value() && !env_class.has_value() && !backend.has_value() &&
           !topology.has_value();
}

bool parse_profile_match_option(ProfileMatchSpec & spec, std::string_view key, std::string_view value) {
    constexpr std::string_view kPrefix = "--profile-match-";
    if (key.size() < kPrefix.size() || key.substr(0, kPrefix.size()) != kPrefix) {
        return false;
    }
    if (key == "--profile-match-arch") {
        reject_config_placeholder(key, value);
        spec.arch = std::string(value);
    } else if (key == "--profile-match-layers") {
        spec.layers = static_cast<std::size_t>(parse_config_u64(key, value, 1, 100000));
    } else if (key == "--profile-match-experts") {
        spec.experts = static_cast<std::size_t>(parse_config_u64(key, value, 1, 100000));
    } else if (key == "--profile-match-topk") {
        spec.top_k = static_cast<std::size_t>(parse_config_u64(key, value, 1, 100000));
    } else if (key == "--profile-match-env") {
        spec.env_class = parse_config_env_class(key, value);
    } else if (key == "--profile-match-backend") {
        spec.backend = parse_config_backend_preference(key, value, /*allow_auto=*/false);
    } else if (key == "--profile-match-topology") {
        reject_config_placeholder(key, value);
        spec.topology = parse_device_topology_class(value);
    } else {
        throw Error(Failure::invalid_group, "unknown profile match key '" + std::string(key) + "'");
    }
    return true;
}

void validate_profile_matches(const std::vector<ProfileMatchSpec> & matches,
                              const ProfileValidationContext & ctx) {
    const auto fail_mismatch = [](const std::string & file, const char * key,
                                  const std::string & expected, const char * subject,
                                  const std::string & actual) {
        throw Error(Failure::invalid_group,
                    "profile mismatch in '" + file + "': key '" + key +
                    "' expected '" + expected + "' but " + subject + " has '" + actual + "'");
    };
    for (const auto & spec : matches) {
        if (spec.arch.has_value() && ctx.arch.has_value() && *spec.arch != *ctx.arch) {
            fail_mismatch(spec.source_file, "profile-match-arch", *spec.arch, "loaded model", *ctx.arch);
        }
        if (spec.layers.has_value() && ctx.layers.has_value() && *spec.layers != *ctx.layers) {
            fail_mismatch(spec.source_file, "profile-match-layers", std::to_string(*spec.layers),
                          "loaded model", std::to_string(*ctx.layers));
        }
        if (spec.experts.has_value() && ctx.experts.has_value() && *spec.experts != *ctx.experts) {
            fail_mismatch(spec.source_file, "profile-match-experts", std::to_string(*spec.experts),
                          "loaded model", std::to_string(*ctx.experts));
        }
        if (spec.top_k.has_value() && ctx.top_k.has_value() && *spec.top_k != *ctx.top_k) {
            fail_mismatch(spec.source_file, "profile-match-topk", std::to_string(*spec.top_k),
                          "loaded model", std::to_string(*ctx.top_k));
        }
        if (spec.env_class.has_value() && ctx.env_class.has_value() && *spec.env_class != *ctx.env_class) {
            fail_mismatch(spec.source_file, "profile-match-env", env_class_name(*spec.env_class),
                          "runtime environment", env_class_name(*ctx.env_class));
        }
        if (spec.backend.has_value() && ctx.backend.has_value() && *spec.backend != *ctx.backend) {
            fail_mismatch(spec.source_file, "profile-match-backend", backend_preference_name(*spec.backend),
                          "runtime backend", backend_preference_name(*ctx.backend));
        }
        if (spec.topology.has_value() && ctx.topology.has_value() && *spec.topology != *ctx.topology) {
            fail_mismatch(spec.source_file, "profile-match-topology", device_topology_name(*spec.topology),
                          "runtime topology", device_topology_name(*ctx.topology));
        }
    }
}

std::vector<std::filesystem::path> list_config_dir_files(const std::filesystem::path & dir_path) {
    std::error_code ec;
    if (!std::filesystem::exists(dir_path, ec) || ec || !std::filesystem::is_directory(dir_path, ec) || ec) {
        throw Error(Failure::invalid_group,
                    "config-dir path does not exist or is not a readable directory: '" + dir_path.string() + "'");
    }
    std::vector<std::pair<std::string, std::filesystem::path>> entries;
    std::filesystem::directory_iterator it(dir_path, ec);
    if (ec) {
        throw Error(Failure::invalid_group,
                    "cannot read config-dir '" + dir_path.string() + "': " + ec.message());
    }
    for (const auto & entry : it) {
        const std::string name = entry.path().filename().string();
        if (name.empty() || name.front() == '.') {
            continue;
        }
        if (name.size() < 4 || name.compare(name.size() - 4, 4, ".cfg") != 0) {
            continue;
        }
        std::error_code file_ec;
        if (!std::filesystem::is_regular_file(entry.path(), file_ec) || file_ec) {
            continue;
        }
        entries.emplace_back(name, entry.path());
    }
    if (entries.size() > kMaxConfigDirFiles) {
        throw Error(Failure::invalid_group,
                    "config-dir '" + dir_path.string() + "' exceeds maximum of " +
                    std::to_string(kMaxConfigDirFiles) + " .cfg files");
    }
    std::sort(entries.begin(), entries.end(),
              [](const auto & a, const auto & b) { return a.first < b.first; });
    std::vector<std::filesystem::path> result;
    result.reserve(entries.size());
    for (auto & item : entries) {
        result.push_back(std::move(item.second));
    }
    return result;
}

void load_config_file(const std::filesystem::path & path,
                      const std::function<bool(std::string_view key, std::string_view value)> & on_option,
                      ProfileMatchSpec * match_out) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || ec) {
        throw Error(Failure::invalid_group,
                    "expected a regular configuration file: '" + path.string() + "'");
    }
    const auto sz = std::filesystem::file_size(path, ec);
    if (ec || sz > kMaxConfigFileBytes) {
        throw Error(Failure::invalid_group,
                    "configuration file '" + path.string() + "' exceeds maximum size of " +
                    std::to_string(kMaxConfigFileBytes) + " bytes");
    }
    std::ifstream input(path);
    if (!input.is_open()) {
        throw Error(Failure::invalid_group, "could not open config file '" + path.string() + "'");
    }
    ProfileMatchSpec local_match;
    local_match.source_file = path.string();
    std::set<std::string> seen_canonical;
    for (std::string line; std::getline(input, line);) {
        const auto text = trim_ascii(line);
        if (text.empty() || text.front() == '#') {
            continue;
        }
        const auto separator = text.find('=');
        if (separator == text.npos) {
            throw Error(Failure::invalid_group,
                        "malformed config line in '" + path.string() + "' (missing '='): " + std::string(text));
        }
        const auto raw_key = trim_ascii(text.substr(0, separator));
        if (raw_key.empty()) {
            throw Error(Failure::invalid_group, "empty config key in '" + path.string() + "'");
        }
        const std::string key = "--" + std::string(raw_key);
        const std::string canon(canonical_config_key(key));
        if (!seen_canonical.insert(canon).second) {
            throw Error(Failure::invalid_group,
                        "duplicate or conflicting alias config option '" + key + "' in '" + path.string() + "'");
        }
        const auto value = trim_ascii(text.substr(separator + 1));
        if (parse_profile_match_option(local_match, key, value)) {
            continue;
        }
        if (!on_option || !on_option(key, value)) {
            throw Error(Failure::invalid_group,
                        "unknown or invalid config option '" + key + "' in '" + path.string() + "'");
        }
    }
    if (!input.eof()) {
        throw Error(Failure::invalid_group, "could not read config file '" + path.string() + "'");
    }
    if (match_out) {
        *match_out = std::move(local_match);
    }
}

bool RuntimeOptions::parse_option(std::string_view key, std::string_view value) {
    if (key == "--auto-opt") {
        auto_opt = parse_config_auto_opt(key, value);
    } else if (key == "--backend") {
        backend = parse_config_backend_preference(key, value, /*allow_auto=*/true);
    } else if (key == "--device") {
        devices = parse_config_device_list(key, value);
    } else if (key == "--tensor-split") {
        tensor_split = parse_config_tensor_split(key, value);
    } else if (key == "--flash-attn" || key == "-fa") {
        flash_attn = parse_config_flash_attn_mode(key, value);
    } else if (key == "--io-engine") {
        io_engine = parse_config_io_engine(key, value);
    } else if (key == "--io-uring-qd") {
        io_uring_qd = static_cast<std::size_t>(parse_config_u64(key, value, 1, 256));
    } else if (key == "--io-uring-direct" || key == "--direct-io") {
        io_uring_direct = parse_config_io_direct_mode(key, value);
    } else if (key == "--io-uring-direct-slots") {
        io_uring_direct_slots = static_cast<std::size_t>(parse_config_u64(key, value, 1, 32));
    } else if (key == "--cs-pretouch") {
        cs_pretouch = parse_config_bool(key, value);
    } else if (key == "--expert-fadv-random") {
        expert_fadv_random = parse_config_bool(key, value);
    } else if (key == "--expert-fadv-dontneed") {
        expert_fadv_dontneed = parse_config_bool(key, value);
    } else if (key == "--nonexpert-pack") {
        reject_config_placeholder(key, value);
        nonexpert_pack = std::string(value);
    } else if (key == "--nonexpert-pack-madv-seq") {
        nonexpert_pack_madv_seq = parse_config_bool(key, value);
    } else if (key == "--prefill-cs-retain") {
        prefill_cs_retain = parse_config_prefill_cs_retain(key, value);
    } else if (key == "--prefill-double-buffer") {
        prefill_double_buffer = parse_config_bool(key, value);
    } else if (key == "--prefill-coalesce-read") {
        prefill_coalesce_read = parse_config_bool(key, value);
    } else if (key == "--group-identity-check") {
        group_identity_check = parse_config_bool(key, value);
    } else if (key == "--p0-io-threads") {
        p0_io_threads = static_cast<std::size_t>(parse_config_u64(key, value, 1, 8));
    } else if (key == "--p0-max-rounds") {
        p0_max_rounds = static_cast<std::size_t>(parse_config_u64(key, value, 1, 16));
    } else if (key == "--p0-coalesce-us") {
        p0_coalesce_us = parse_config_u64(key, value, 0, 1000000);
    } else if (key == "--p0-coalesce-min") {
        p0_coalesce_min = static_cast<std::size_t>(parse_config_u64(key, value, 0, 1024));
    } else if (key == "--p0-tail-wait-us") {
        p0_tail_wait_us = parse_config_u64(key, value, 0, 1000000);
    } else if (key == "--sched-d21") {
        sched_d21 = parse_config_bool(key, value);
    } else if (key == "--p0-pause-p2") {
        p0_pause_p2 = parse_config_bool(key, value);
    } else if (key == "--p2-cancel-roles") {
        p2_cancel_roles = parse_config_bool(key, value);
    } else if (key == "--p2-role-ready") {
        p2_role_ready = parse_config_bool(key, value);
    } else if (key == "--slot-pool") {
        slot_pool.enabled = parse_config_bool(key, value);
    } else if (key == "--slot-class-weights") {
        reject_config_placeholder(key, value);
        slot_pool.class_weights = parse_slot_class_weights(value);
    } else if (key == "--slot-pool-stats-out") {
        reject_config_placeholder(key, value);
        slot_pool.stats_out = std::string(value);
    } else if (key == "--prefetch-direct") {
        prefetch_direct = parse_config_bool(key, value);
    } else if (key == "--linear-predictor") {
        reject_config_placeholder(key, value);
        linear_predictor = std::string(value);
    } else if (key == "--linear-predictor-tau") {
        linear_predictor_tau = parse_config_double(key, value, 0.05, 0.99);
    } else if (key == "--linear-predictor-max-per-layer") {
        linear_predictor_max_per_layer = static_cast<std::size_t>(parse_config_u64(key, value, 1, 16));
    } else if (key == "--linear-predictor-gate") {
        linear_predictor_gate = parse_config_gate_mode(key, value);
    } else if (key == "--linear-predictor-min-ctx") {
        linear_predictor_min_ctx = static_cast<std::size_t>(parse_config_u64(key, value, 0, 1048576));
    } else if (key == "--linear-predictor-window-ratio") {
        linear_predictor_window_ratio = parse_config_double(key, value, 0.5, 10.0);
    } else if (key == "--linear-predictor-min-io-share") {
        linear_predictor_min_io_share = parse_config_double(key, value, 0.0, 0.95);
    } else if (key == "--linear-predictor-eval-steps") {
        linear_predictor_eval_steps = static_cast<std::size_t>(parse_config_u64(key, value, 4, 1024));
    } else if (key == "--linear-predictor-min-hit-rate") {
        linear_predictor_min_hit_rate = parse_config_double(key, value, 0.0, 1.0);
    } else if (key == "--linear-predictor-stats-out") {
        reject_config_placeholder(key, value);
        linear_predictor_stats_out = std::string(value);
    } else if (key == "--ss-prefetch-max-inflight-mib") {
        ss_prefetch_max_inflight_mib = static_cast<std::size_t>(parse_config_u64(key, value, 4, 128));
    } else if (key == "--ss-prefetch-threads") {
        ss_prefetch_threads = static_cast<std::size_t>(parse_config_u64(key, value, 0, 4));
    } else if (key == "--desktop-vram-guard") {
        reject_config_placeholder(key, value);
        desktop_vram_guard = parse_desktop_vram_guard_mode(value);
    } else if (key == "--hetero-io-threads") {
        hetero_io_threads = static_cast<std::size_t>(parse_config_u64(key, value, 0, 16));
    } else if (key == "--hetero-vram-policy") {
        hetero_vram_policy = parse_config_hetero_vram_policy(key, value);
    } else if (key == "--hetero-cold-cpu") {
        hetero_cold_cpu = parse_config_hetero_cold_cpu(key, value);
    } else if (key == "--hetero-cold-threads") {
        hetero_cold_threads = static_cast<int>(parse_config_u64(key, value, 0, 64));
    } else if (key == "--hetero-hs-tiering") {
        hetero_hs_tiering = parse_config_hetero_hs_tiering(key, value);
    } else if (key == "--hetero-prefetch") {
        hetero_prefetch = parse_config_bool(key, value);
    } else if (key == "--hetero-max-promo-per-layer") {
        hetero_max_promo_per_layer = static_cast<std::size_t>(parse_config_u64(key, value, 0, 64));
    } else if (key == "--hetero-promo-hysteresis") {
        hetero_promo_hysteresis = static_cast<std::uint16_t>(parse_config_u64(key, value, 0, 1024));
    } else if (key == "--hetero-promo-grace") {
        hetero_promo_grace = parse_config_u64(key, value, 0, 100000);
    } else if (key == "--hetero-evict-cooldown") {
        hetero_evict_cooldown = parse_config_u64(key, value, 0, 100000);
    } else if (key == "--hetero-uma-host-hs") {
        hetero_uma_host_hs = parse_config_bool(key, value);
    } else if (key == "--hetero-resident-mode") {
        reject_config_placeholder(key, value);
        if (value == "auto" || value == "on" || value == "1") {
            hetero_resident_mode = true;
        } else if (value == "off" || value == "0") {
            hetero_resident_mode = false;
        } else {
            throw Error(Failure::invalid_group,
                        "invalid --hetero-resident-mode '" + std::string(value) + "' (expected auto or off)");
        }
    } else if (key == "--hetero-resident-routes") {
        reject_config_placeholder(key, value);
        if (value == "on" || value == "1") {
            hetero_resident_routes = true;
        } else if (value == "off" || value == "0") {
            hetero_resident_routes = false;
        } else {
            throw Error(Failure::invalid_group,
                        "invalid --hetero-resident-routes '" + std::string(value) + "' (expected on or off)");
        }
    } else if (key == "--hetero-adaptive-ubatch") {
        reject_config_placeholder(key, value);
        if (value == "1" || value == "on") {
            hetero_adaptive_ubatch = true;
        } else if (value == "0" || value == "off") {
            hetero_adaptive_ubatch = false;
        } else {
            throw Error(Failure::invalid_group,
                        "invalid --hetero-adaptive-ubatch '" + std::string(value) + "' (expected 0|1 or on|off)");
        }
    } else if (key == "--hetero-driver-reserve") {
        hetero_driver_reserve = parse_config_u64(key, value, 0, std::numeric_limits<std::uint64_t>::max());
    } else if (key == "--store-recovery-ms") {
        store_recovery_ms = parse_config_u64(key, value, 1, 60000);
    } else if (key == "--store-recovery-scan-limit") {
        store_recovery_scan_limit = static_cast<std::size_t>(parse_config_u64(key, value, 1, 100000));
    } else if (key == "--capture-queue-shards") {
        capture_queue_shards = static_cast<std::size_t>(parse_config_u64(key, value, 1, 64));
    } else {
        return false;
    }
    return true;
}

bool LayeredRuntimeOptions::parse_option_from_file(std::string_view key,
                                                   std::string_view value,
                                                   const std::string & file_path) {
    if (!options.parse_option(key, value)) {
        return false;
    }
    source_files[strip_key_prefix(key)] = file_path;
    return true;
}

RuntimeOptions ResolvedRuntimeConfig::to_options() const {
    RuntimeOptions out;
    out.auto_opt = auto_opt;
    out.backend = backend;
    out.devices = devices;
    if (!tensor_split.empty()) {
        out.tensor_split = tensor_split;
    }
    out.flash_attn = flash_attn;
    out.io_engine = io_engine_requested;
    out.io_uring_qd = io_uring_qd;
    out.io_uring_direct = io_uring_direct;
    if (io_uring_direct_slots != 0) {
        out.io_uring_direct_slots = io_uring_direct_slots;
    }
    out.cs_pretouch = cs_pretouch;
    out.expert_fadv_random = expert_fadv_random;
    out.expert_fadv_dontneed = expert_fadv_dontneed;
    out.nonexpert_pack = nonexpert_pack;
    out.nonexpert_pack_madv_seq = nonexpert_pack_madv_seq;
    out.prefill_cs_retain = prefill_cs_retain;
    out.prefill_double_buffer = prefill_double_buffer;
    out.prefill_coalesce_read = prefill_coalesce_read;
    out.group_identity_check = group_identity_check;
    out.p0_io_threads = p0_io_threads;
    out.p0_max_rounds = p0_max_rounds;
    out.p0_coalesce_us = p0_coalesce_us;
    out.p0_coalesce_min = p0_coalesce_min;
    out.p0_tail_wait_us = p0_tail_wait_us;
    out.sched_d21 = sched_d21;
    out.p0_pause_p2 = p0_pause_p2;
    out.p2_cancel_roles = p2_cancel_roles;
    out.p2_role_ready = p2_role_ready;
    out.slot_pool.enabled = slot_pool_enabled;
    out.slot_pool.class_weights = slot_class_weights;
    out.slot_pool.stats_out = slot_pool_stats_out;
    out.prefetch_direct = prefetch_direct;
    if (!linear_predictor.empty()) {
        out.linear_predictor = linear_predictor;
        if (sources.linear_predictor_tau != ConfigSource::default_value) {
            out.linear_predictor_tau = linear_predictor_tau;
        }
        if (sources.linear_predictor_max_per_layer != ConfigSource::default_value) {
            out.linear_predictor_max_per_layer = linear_predictor_max_per_layer;
        }
        if (sources.linear_predictor_gate != ConfigSource::default_value) {
            out.linear_predictor_gate = linear_predictor_gate;
        }
        if (sources.linear_predictor_min_ctx != ConfigSource::default_value) {
            out.linear_predictor_min_ctx = linear_predictor_min_ctx;
        }
        if (sources.linear_predictor_window_ratio != ConfigSource::default_value) {
            out.linear_predictor_window_ratio = linear_predictor_window_ratio;
        }
        if (sources.linear_predictor_min_io_share != ConfigSource::default_value) {
            out.linear_predictor_min_io_share = linear_predictor_min_io_share;
        }
        if (sources.linear_predictor_eval_steps != ConfigSource::default_value) {
            out.linear_predictor_eval_steps = linear_predictor_eval_steps;
        }
        if (sources.linear_predictor_min_hit_rate != ConfigSource::default_value) {
            out.linear_predictor_min_hit_rate = linear_predictor_min_hit_rate;
        }
        if (!linear_predictor_stats_out.empty()) {
            out.linear_predictor_stats_out = linear_predictor_stats_out;
        }
        if (sources.ss_prefetch_max_inflight_mib != ConfigSource::default_value) {
            out.ss_prefetch_max_inflight_mib = ss_prefetch_max_inflight_mib;
        }
        if (sources.ss_prefetch_threads != ConfigSource::default_value) {
            out.ss_prefetch_threads = ss_prefetch_threads;
        }
    }
    out.desktop_vram_guard = desktop_vram_guard;
    out.hetero_io_threads = hetero_io_threads;
    out.hetero_vram_policy = hetero_vram_policy;
    out.hetero_cold_cpu = hetero_cold_cpu;
    out.hetero_cold_threads = hetero_cold_threads;
    out.hetero_hs_tiering = hetero_hs_tiering;
    out.hetero_prefetch = hetero_prefetch;
    out.hetero_max_promo_per_layer = hetero_max_promo_per_layer;
    out.hetero_promo_hysteresis = hetero_promo_hysteresis;
    out.hetero_promo_grace = hetero_promo_grace;
    out.hetero_evict_cooldown = hetero_evict_cooldown;
    out.hetero_uma_host_hs = hetero_uma_host_hs;
    out.hetero_resident_mode = hetero_resident_mode;
    out.hetero_resident_routes = hetero_resident_routes;
    out.hetero_adaptive_ubatch = hetero_adaptive_ubatch;
    out.hetero_driver_reserve = hetero_driver_reserve;
    out.store_recovery_ms = store_recovery_ms;
    out.store_recovery_scan_limit = store_recovery_scan_limit;
    out.capture_queue_shards = capture_queue_shards;
    return out;
}

void ResolvedRuntimeConfig::write_provenance_json(std::ostream & out) const {
    out << "{\"auto_opt\":";
    write_json_escaped(out, auto_opt_mode_name(provenance.auto_opt));
    out << ",\"detected_env\":";
    write_json_escaped(out, env_class_name(provenance.detected_env));
    out << ",\"detected_topology\":";
    write_json_escaped(out, device_topology_name(provenance.detected_topology));
    out << ",\"detected_backend\":";
    write_json_escaped(out, backend_preference_name(provenance.detected_backend));
    out << ",\"config_dir\":";
    if (provenance.config_dir.empty()) {
        out << "null";
    } else {
        write_json_escaped(out, provenance.config_dir);
    }
    out << ",\"loaded_files\":[";
    for (std::size_t i = 0; i < provenance.loaded_files.size(); ++i) {
        if (i) {
            out << ',';
        }
        write_json_escaped(out, provenance.loaded_files[i]);
    }
    out << "]}";
}

void ResolvedRuntimeConfig::write_json(std::ostream & out) const {
    bool first = true;
    const auto sep = [&] {
        if (!first) {
            out << ',';
        }
        first = false;
    };
    const auto emit_meta_tail = [&](const char * k, ConfigSource src) {
        out << ",\"source\":\"" << config_source_name(src) << '"';
        if (src == ConfigSource::config_dir || src == ConfigSource::file) {
            const auto it = source_files.find(k);
            if (it != source_files.end() && !it->second.empty()) {
                out << ",\"source_file\":";
                write_json_escaped(out, it->second);
            }
        }
        const auto rit = reasons.find(k);
        if (rit != reasons.end() && !rit->second.empty()) {
            out << ",\"reason\":";
            write_json_escaped(out, rit->second);
        }
        out << '}';
    };
    const auto emit_str = [&](const char * k, std::string_view req, std::string_view eff, ConfigSource src) {
        sep();
        out << '"' << k << "\":{\"requested\":";
        write_json_escaped(out, req);
        out << ",\"effective\":";
        write_json_escaped(out, eff);
        emit_meta_tail(k, src);
    };
    const auto emit_bool = [&](const char * k, bool req, bool eff, ConfigSource src) {
        sep();
        out << '"' << k << "\":{\"requested\":" << (req ? "true" : "false")
            << ",\"effective\":" << (eff ? "true" : "false");
        emit_meta_tail(k, src);
    };
    const auto emit_u64 = [&](const char * k, std::uint64_t req, std::uint64_t eff, ConfigSource src) {
        sep();
        out << '"' << k << "\":{\"requested\":" << req << ",\"effective\":" << eff;
        emit_meta_tail(k, src);
    };
    const auto emit_double = [&](const char * k, double req, double eff, ConfigSource src) {
        sep();
        out << '"' << k << "\":{\"requested\":" << req << ",\"effective\":" << eff;
        emit_meta_tail(k, src);
    };

    out << '{';
    emit_str("auto-opt", auto_opt_mode_name(auto_opt), auto_opt_mode_name(auto_opt), sources.auto_opt);
    emit_str("backend", backend_preference_name(backend),
             backend == BackendPreference::auto_select
                 ? backend_preference_name(provenance.detected_backend)
                 : backend_preference_name(backend),
             sources.backend);
    const std::string dev_str = format_config_device_list(devices);
    emit_str("device", dev_str, dev_str, sources.device);
    sep();
    out << "\"tensor-split\":{\"requested\":[";
    for (std::size_t i = 0; i < tensor_split.size(); ++i) {
        if (i) out << ',';
        out << tensor_split[i];
    }
    out << "],\"effective\":[";
    for (std::size_t i = 0; i < tensor_split.size(); ++i) {
        if (i) out << ',';
        out << tensor_split[i];
    }
    out << ']';
    emit_meta_tail("tensor-split", sources.tensor_split);
    emit_str("flash-attn", flash_attn_mode_name(flash_attn), flash_attn_mode_name(flash_attn), sources.flash_attn);

    emit_str("io-engine", io_engine_name(io_engine_requested), io_engine_name(io_engine_effective), sources.io_engine);
    emit_u64("io-uring-qd", io_uring_qd, io_uring_qd, sources.io_uring_qd);
    emit_str("direct-io", io_direct_mode_name(io_uring_direct), io_direct_mode_name(io_uring_direct), sources.io_uring_direct);
    const std::size_t eff_direct_slots =
        (io_engine_effective == IoEngine::io_uring && io_uring_direct != IoDirectMode::off)
            ? (io_uring_direct_slots ? io_uring_direct_slots : std::min<std::size_t>(io_uring_qd, 8))
            : 0;
    emit_u64("io-uring-direct-slots", io_uring_direct_slots, eff_direct_slots, sources.io_uring_direct_slots);
    emit_bool("cs-pretouch", cs_pretouch, cs_pretouch, sources.cs_pretouch);
    emit_bool("expert-fadv-random", expert_fadv_random, expert_fadv_random, sources.expert_fadv_random);
    emit_bool("expert-fadv-dontneed", expert_fadv_dontneed, expert_fadv_dontneed, sources.expert_fadv_dontneed);
    emit_str("nonexpert-pack", nonexpert_pack, nonexpert_pack, sources.nonexpert_pack);
    emit_bool("nonexpert-pack-madv-seq", nonexpert_pack_madv_seq, nonexpert_pack_madv_seq, sources.nonexpert_pack_madv_seq);
    emit_str("prefill-cs-retain", prefill_cs_retain_name(prefill_cs_retain), prefill_cs_retain_name(prefill_cs_retain), sources.prefill_cs_retain);
    emit_bool("prefill-double-buffer", prefill_double_buffer, prefill_double_buffer, sources.prefill_double_buffer);
    emit_bool("prefill-coalesce-read", prefill_coalesce_read, prefill_coalesce_read, sources.prefill_coalesce_read);
    emit_bool("group-identity-check", group_identity_check, group_identity_check, sources.group_identity_check);
    emit_u64("p0-io-threads", p0_io_threads, p0_io_threads, sources.p0_io_threads);
    emit_u64("p0-max-rounds", p0_max_rounds, p0_max_rounds, sources.p0_max_rounds);
    emit_u64("p0-coalesce-us", p0_coalesce_us, p0_coalesce_us, sources.p0_coalesce_us);
    emit_u64("p0-coalesce-min", p0_coalesce_min, p0_coalesce_min, sources.p0_coalesce_min);
    emit_u64("p0-tail-wait-us", p0_tail_wait_us, p0_tail_wait_us, sources.p0_tail_wait_us);
    emit_bool("sched-d21", sched_d21, sched_d21, sources.sched_d21);
    emit_bool("p0-pause-p2", p0_pause_p2, sched_d21 || p0_pause_p2, sources.p0_pause_p2);
    emit_bool("p2-cancel-roles", p2_cancel_roles, sched_d21 || p2_cancel_roles, sources.p2_cancel_roles);
    emit_bool("p2-role-ready", p2_role_ready, sched_d21 || p2_role_ready, sources.p2_role_ready);
    emit_bool("slot-pool", slot_pool_enabled, slot_pool_enabled, sources.slot_pool);
    sep();
    out << "\"slot-class-weights\":{\"requested\":[";
    for (std::size_t i = 0; i < slot_class_weights.size(); ++i) {
        if (i) out << ',';
        out << slot_class_weights[i];
    }
    out << "],\"effective\":[";
    for (std::size_t i = 0; i < slot_class_weights.size(); ++i) {
        if (i) out << ',';
        out << slot_class_weights[i];
    }
    out << ']';
    emit_meta_tail("slot-class-weights", sources.slot_class_weights);
    emit_str("slot-pool-stats-out", slot_pool_stats_out, slot_pool_stats_out, sources.slot_pool_stats_out);
    emit_bool("prefetch-direct", prefetch_direct, prefetch_direct, sources.prefetch_direct);
    emit_str("linear-predictor", linear_predictor, linear_predictor, sources.linear_predictor);
    emit_double("linear-predictor-tau", linear_predictor_tau, linear_predictor_tau, sources.linear_predictor_tau);
    emit_u64("linear-predictor-max-per-layer", linear_predictor_max_per_layer, linear_predictor_max_per_layer, sources.linear_predictor_max_per_layer);
    emit_str("linear-predictor-gate", linear_predictor_gate_name(linear_predictor_gate), linear_predictor_gate_name(linear_predictor_gate), sources.linear_predictor_gate);
    emit_u64("linear-predictor-min-ctx", linear_predictor_min_ctx, linear_predictor_min_ctx, sources.linear_predictor_min_ctx);
    emit_double("linear-predictor-window-ratio", linear_predictor_window_ratio, linear_predictor_window_ratio, sources.linear_predictor_window_ratio);
    emit_double("linear-predictor-min-io-share", linear_predictor_min_io_share, linear_predictor_min_io_share, sources.linear_predictor_min_io_share);
    emit_u64("linear-predictor-eval-steps", linear_predictor_eval_steps, linear_predictor_eval_steps, sources.linear_predictor_eval_steps);
    emit_double("linear-predictor-min-hit-rate", linear_predictor_min_hit_rate, linear_predictor_min_hit_rate, sources.linear_predictor_min_hit_rate);
    emit_str("linear-predictor-stats-out", linear_predictor_stats_out, linear_predictor_stats_out, sources.linear_predictor_stats_out);
    emit_u64("ss-prefetch-max-inflight-mib", ss_prefetch_max_inflight_mib, ss_prefetch_max_inflight_mib, sources.ss_prefetch_max_inflight_mib);
    emit_u64("ss-prefetch-threads", ss_prefetch_threads, ss_prefetch_threads, sources.ss_prefetch_threads);
    emit_str("desktop-vram-guard", desktop_vram_guard_mode_name(desktop_vram_guard),
             desktop_vram_guard_mode_name(desktop_vram_guard), sources.desktop_vram_guard);
    emit_u64("hetero-io-threads", hetero_io_threads, hetero_io_threads, sources.hetero_io_threads);
    emit_str("hetero-vram-policy", hetero_vram_policy_name(hetero_vram_policy),
             hetero_vram_policy_name(hetero_vram_policy), sources.hetero_vram_policy);
    emit_str("hetero-cold-cpu", hetero_cold_cpu_mode_name(hetero_cold_cpu),
             hetero_cold_cpu_mode_name(hetero_cold_cpu), sources.hetero_cold_cpu);
    emit_u64("hetero-cold-threads", static_cast<std::uint64_t>(std::max(0, hetero_cold_threads)),
             static_cast<std::uint64_t>(std::max(0, hetero_cold_threads)), sources.hetero_cold_threads);
    emit_str("hetero-hs-tiering", hetero_hs_tiering_mode_name(hetero_hs_tiering),
             hetero_hs_tiering_mode_name(hetero_hs_tiering), sources.hetero_hs_tiering);
    emit_bool("hetero-prefetch", hetero_prefetch, hetero_prefetch, sources.hetero_prefetch);
    emit_u64("hetero-max-promo-per-layer", hetero_max_promo_per_layer, hetero_max_promo_per_layer, sources.hetero_max_promo_per_layer);
    emit_u64("hetero-promo-hysteresis", hetero_promo_hysteresis, hetero_promo_hysteresis, sources.hetero_promo_hysteresis);
    emit_u64("hetero-promo-grace", hetero_promo_grace, hetero_promo_grace, sources.hetero_promo_grace);
    emit_u64("hetero-evict-cooldown", hetero_evict_cooldown, hetero_evict_cooldown, sources.hetero_evict_cooldown);
    emit_bool("hetero-uma-host-hs", hetero_uma_host_hs, hetero_uma_host_hs, sources.hetero_uma_host_hs);
    emit_str("hetero-resident-mode", hetero_resident_mode ? "auto" : "off",
             hetero_resident_mode ? "auto" : "off", sources.hetero_resident_mode);
    emit_str("hetero-resident-routes", hetero_resident_routes ? "on" : "off",
             hetero_resident_routes ? "on" : "off", sources.hetero_resident_routes);
    emit_bool("hetero-adaptive-ubatch", hetero_adaptive_ubatch, hetero_adaptive_ubatch, sources.hetero_adaptive_ubatch);
    emit_u64("hetero-driver-reserve", hetero_driver_reserve, hetero_driver_reserve, sources.hetero_driver_reserve);
    emit_u64("store-recovery-ms", store_recovery_ms, store_recovery_ms, sources.store_recovery_ms);
    emit_u64("store-recovery-scan-limit", store_recovery_scan_limit, store_recovery_scan_limit, sources.store_recovery_scan_limit);
    emit_u64("capture-queue-shards", capture_queue_shards, capture_queue_shards, sources.capture_queue_shards);
    out << '}';
}

ResolvedRuntimeConfig resolve_runtime_config(const RuntimeConfigLayers & layers,
                                             const AutoPresetContext & auto_ctx,
                                             bool resolve_io_backend) {
    ResolvedRuntimeConfig r;
    const RuntimeOptions & cli_opts = layers.cli;
    const RuntimeOptions & file_opts = layers.files.options;
    const RuntimeOptions & dir_opts = layers.config_dir.options;

    r.provenance.detected_env = auto_ctx.env_class;
    r.provenance.detected_topology = auto_ctx.topology;
    r.provenance.detected_backend = auto_ctx.backend;
    r.provenance.config_dir = layers.config_dir_path;
    r.provenance.loaded_files = layers.loaded_files;

    auto env_bool = [](const char * name) -> std::optional<bool> {
        if (const char * v = nonempty_env(name)) {
            return parse_config_bool(name, v);
        }
        return std::nullopt;
    };
    auto env_u64 = [](const char * name, std::uint64_t lo, std::uint64_t hi) -> std::optional<std::uint64_t> {
        if (const char * v = nonempty_env(name)) {
            return parse_config_u64(name, v, lo, hi);
        }
        return std::nullopt;
    };
    auto env_size = [&](const char * name, std::uint64_t lo, std::uint64_t hi) -> std::optional<std::size_t> {
        if (const auto v = env_u64(name, lo, hi)) {
            return static_cast<std::size_t>(*v);
        }
        return std::nullopt;
    };
    auto env_double = [](const char * name, double lo, double hi) -> std::optional<double> {
        if (const char * v = nonempty_env(name)) {
            return parse_config_double(name, v, lo, hi);
        }
        return std::nullopt;
    };

    const std::unordered_map<std::string, std::string> empty_reasons;

    // 1. Resolve master --auto-opt toggle first (default ON per v1.0 spec §7).
    std::optional<AutoOptMode> env_auto_opt;
    if (const char * v = nonempty_env("PPR_AUTO_OPT")) {
        env_auto_opt = parse_config_auto_opt("PPR_AUTO_OPT", v);
    }
    r.auto_opt = pick_layered_option("auto-opt", cli_opts.auto_opt,
                                     file_opts.auto_opt, layers.files,
                                     dir_opts.auto_opt, layers.config_dir,
                                     env_auto_opt, std::optional<AutoOptMode>{}, empty_reasons,
                                     AutoOptMode::on, r.sources.auto_opt, r.source_files, r.reasons);
    r.provenance.auto_opt = r.auto_opt;

    // 2. Build Type 2a auto-preset layer (only when auto_opt == on && auto_ctx.enabled).
    // Note: Type 2b safety guards (desktop_vram_guard) and Type 3 opt-in items are NEVER placed here.
    RuntimeOptions preset;
    std::unordered_map<std::string, std::string> preset_reasons;
    if (r.auto_opt == AutoOptMode::on && auto_ctx.enabled) {
        preset.io_engine = IoEngine::auto_select;
        preset_reasons["io-engine"] = "auto_preset: probe io_uring with pread fallback";

        const bool model_exceeds_ram =
            auto_ctx.model_expert_bytes > 0 && auto_ctx.host_mem_available_bytes > 0 &&
            auto_ctx.model_expert_bytes > auto_ctx.host_mem_available_bytes;
        if (model_exceeds_ram) {
            preset.io_uring_direct = IoDirectMode::auto_select;
            preset_reasons["direct-io"] = "auto_preset: model_expert_bytes > host_mem_available, probe O_DIRECT";
        }

        if (auto_ctx.topology != DeviceTopologyClass::cpu_only) {
            preset.flash_attn = FlashAttnMode::on;
            preset_reasons["flash-attn"] = "auto_preset: GPU FlashAttention enabled";

            preset.hetero_vram_policy = HeteroVramPolicy::auto_select;
            preset_reasons["hetero-vram-policy"] = "auto_preset: freq_2q if vram_residency >= 0.20 else lru";

            if (auto_ctx.topology == DeviceTopologyClass::strong_uma_gpu) {
                preset.hetero_cold_cpu = HeteroColdCpuMode::off;
                preset_reasons["hetero-cold-cpu"] = "auto_preset: Type B strong_uma_gpu unified single pool";
                preset.hetero_hs_tiering = HeteroHsTieringMode::off;
                preset_reasons["hetero-hs-tiering"] = "auto_preset: Type B strong_uma_gpu disables Host HS tiering";
            } else if (auto_ctx.env_class == EnvClass::type_a) {
                preset.hetero_cold_cpu = HeteroColdCpuMode::off;
                preset_reasons["hetero-cold-cpu"] =
                    "auto_preset: Type A (VRAM-dominant or Host HS < 25% of overflow) disables Cold-CPU";
                preset.hetero_hs_tiering = HeteroHsTieringMode::off;
                preset_reasons["hetero-hs-tiering"] =
                    "auto_preset: Type A disables Host HS cold/warm tiering";
            } else {
                preset.hetero_cold_cpu = HeteroColdCpuMode::auto_select;
                preset_reasons["hetero-cold-cpu"] =
                    "auto_preset: Type C discrete_gpu enables Cold-CPU when has_usable_hs && vram_residency < (n_seq_max > 1 ? 0.55 : 0.25)";
                preset.hetero_hs_tiering = HeteroHsTieringMode::auto_select;
                preset_reasons["hetero-hs-tiering"] =
                    "auto_preset: enable HS cold/warm tiering when Cold-CPU active";
            }
        } else {
            // CPU-only fallback presets (retained unchanged; ample-RAM CPU direct pass explicitly deferred).
            const bool tight_ram =
                (auto_ctx.host_mem_available_bytes > 0 && auto_ctx.host_mem_available_bytes <= (8ULL << 30)) ||
                (auto_ctx.host_mem_available_bytes > 0 && auto_ctx.model_expert_bytes > auto_ctx.host_mem_available_bytes);
            if (tight_ram) {
                preset.p0_io_threads = 2;
                preset_reasons["p0-io-threads"] = "auto_preset: cpu_fallback tight RAM conservative p0-io-threads=2";
                preset.cs_pretouch = false;
                preset_reasons["cs-pretouch"] = "auto_preset: cpu_fallback tight RAM keeps cs-pretouch=0";
            } else {
                preset.p0_io_threads = std::clamp<std::size_t>(auto_ctx.cpu_threads, 2, 4);
                preset_reasons["p0-io-threads"] = "auto_preset: cpu_fallback p0-io-threads=clamp(threads,2,4)";
                if (auto_ctx.host_mem_available_bytes > (8ULL << 30)) {
                    preset.cs_pretouch = true;
                    preset_reasons["cs-pretouch"] = "auto_preset: cpu_fallback ample RAM hugepage pretouch";
                }
            }
            if (auto_ctx.slot_pool_applicable) {
                preset.slot_pool.enabled = true;
                preset_reasons["slot-pool"] = "auto_preset: unified BankClass SlotPool";
            }
            preset.prefill_cs_retain = PrefillCsRetain::last_token;
            preset_reasons["prefill-cs-retain"] = "auto_preset: retain last_token during CPU prefill";
            if (auto_ctx.prefill_double_buffer_safe) {
                preset.prefill_double_buffer = true;
                preset_reasons["prefill-double-buffer"] = "auto_preset: overlap prefill I/O and compute";
            }
            preset.prefill_coalesce_read = true;
            preset_reasons["prefill-coalesce-read"] = "auto_preset: coalesce adjacent prefill expert reads";
        }
    }

    // 3. Backend / device / flash-attn
    std::optional<BackendPreference> env_backend;
    if (const char * v = nonempty_env("PPR_BACKEND")) {
        env_backend = parse_config_backend_preference("PPR_BACKEND", v, /*allow_auto=*/true);
    }
    r.backend = pick_layered_option("backend", cli_opts.backend,
                                    file_opts.backend, layers.files,
                                    dir_opts.backend, layers.config_dir,
                                    env_backend, preset.backend, preset_reasons,
                                    BackendPreference::auto_select, r.sources.backend, r.source_files, r.reasons);

    std::optional<std::vector<int>> env_devices;
    if (const char * v = nonempty_env("PPR_DEVICE")) {
        env_devices = parse_config_device_list("PPR_DEVICE", v);
    }
    r.devices = pick_layered_option("device", cli_opts.devices,
                                    file_opts.devices, layers.files,
                                    dir_opts.devices, layers.config_dir,
                                    env_devices, preset.devices, preset_reasons,
                                    std::vector<int>{}, r.sources.device, r.source_files, r.reasons);

    std::optional<std::vector<float>> env_tensor_split;
    if (const char * v = nonempty_env("PPR_TENSOR_SPLIT")) {
        env_tensor_split = parse_config_tensor_split("PPR_TENSOR_SPLIT", v);
    }
    r.tensor_split = pick_layered_option("tensor-split", cli_opts.tensor_split,
                                         file_opts.tensor_split, layers.files,
                                         dir_opts.tensor_split, layers.config_dir,
                                         env_tensor_split, std::optional<std::vector<float>>{}, empty_reasons,
                                         std::vector<float>{}, r.sources.tensor_split, r.source_files, r.reasons);

    std::optional<FlashAttnMode> env_fa;
    if (const char * v = nonempty_env("PPR_FLASH_ATTN")) {
        env_fa = parse_config_flash_attn_mode("PPR_FLASH_ATTN", v);
    }
    r.flash_attn = pick_layered_option("flash-attn", cli_opts.flash_attn,
                                       file_opts.flash_attn, layers.files,
                                       dir_opts.flash_attn, layers.config_dir,
                                       env_fa, preset.flash_attn, preset_reasons,
                                       FlashAttnMode::auto_select, r.sources.flash_attn, r.source_files, r.reasons);

    // 4. I/O engine & unbound O_DIRECT
    const std::optional<IoEngine> env_io_engine = nonempty_env("PPR_IO_ENGINE")
        ? std::optional<IoEngine>(parse_config_io_engine("PPR_IO_ENGINE", nonempty_env("PPR_IO_ENGINE")))
        : std::nullopt;
    r.io_engine_requested = pick_layered_option("io-engine", cli_opts.io_engine,
                                                file_opts.io_engine, layers.files,
                                                dir_opts.io_engine, layers.config_dir,
                                                env_io_engine, preset.io_engine, preset_reasons,
                                                IoEngine::pread, r.sources.io_engine, r.source_files, r.reasons);

    r.io_uring_qd = pick_layered_option("io-uring-qd", cli_opts.io_uring_qd,
                                        file_opts.io_uring_qd, layers.files,
                                        dir_opts.io_uring_qd, layers.config_dir,
                                        env_size("PPR_IO_URING_QD", 1, 256), preset.io_uring_qd, preset_reasons,
                                        std::size_t{32}, r.sources.io_uring_qd, r.source_files, r.reasons);

    // Fail-closed check for conflicting same-layer env aliases PPR_DIRECT_IO vs PPR_IO_URING_DIRECT
    std::optional<IoDirectMode> env_direct_primary;
    std::optional<IoDirectMode> env_direct_alias;
    if (const char * v = nonempty_env("PPR_DIRECT_IO")) {
        env_direct_primary = parse_config_io_direct_mode("PPR_DIRECT_IO", v);
    }
    if (const char * v2 = nonempty_env("PPR_IO_URING_DIRECT")) {
        env_direct_alias = parse_config_io_direct_mode("PPR_IO_URING_DIRECT", v2);
    }
    if (env_direct_primary.has_value() && env_direct_alias.has_value() &&
        *env_direct_primary != *env_direct_alias) {
        throw Error(Failure::invalid_group,
                    "conflicting environment variables PPR_DIRECT_IO and PPR_IO_URING_DIRECT");
    }
    const std::optional<IoDirectMode> env_direct =
        env_direct_primary.has_value() ? env_direct_primary : env_direct_alias;

    r.io_uring_direct = pick_layered_option("direct-io", cli_opts.io_uring_direct,
                                            file_opts.io_uring_direct, layers.files,
                                            dir_opts.io_uring_direct, layers.config_dir,
                                            env_direct, preset.io_uring_direct, preset_reasons,
                                            IoDirectMode::off, r.sources.io_uring_direct, r.source_files, r.reasons);

    // Higher-source io_engine=pread or direct_io=off suppresses lower-source io-uring-direct-slots
    const bool direct_slots_parent_off =
        (r.io_engine_requested == IoEngine::pread || r.io_uring_direct == IoDirectMode::off);
    ConfigSource direct_slots_parent_src = ConfigSource::default_value;
    if (r.io_engine_requested == IoEngine::pread && r.io_uring_direct == IoDirectMode::off) {
        direct_slots_parent_src = static_cast<int>(r.sources.io_engine) >= static_cast<int>(r.sources.io_uring_direct)
            ? r.sources.io_engine : r.sources.io_uring_direct;
    } else if (r.io_engine_requested == IoEngine::pread) {
        direct_slots_parent_src = r.sources.io_engine;
    } else if (r.io_uring_direct == IoDirectMode::off) {
        direct_slots_parent_src = r.sources.io_uring_direct;
    }

    const auto env_direct_slots = filter_by_parent(
        env_size("PPR_IO_URING_DIRECT_SLOTS", 1, 32),
        direct_slots_parent_off, direct_slots_parent_src, ConfigSource::env);
    const auto dir_direct_slots = filter_by_parent(
        dir_opts.io_uring_direct_slots,
        direct_slots_parent_off, direct_slots_parent_src, ConfigSource::config_dir);
    const auto file_direct_slots = filter_by_parent(
        file_opts.io_uring_direct_slots,
        direct_slots_parent_off, direct_slots_parent_src, ConfigSource::file);

    r.io_uring_direct_slots = pick_layered_option(
        "io-uring-direct-slots", cli_opts.io_uring_direct_slots,
        file_direct_slots, layers.files,
        dir_direct_slots, layers.config_dir,
        env_direct_slots, std::optional<std::size_t>{}, empty_reasons,
        std::size_t{0}, r.sources.io_uring_direct_slots, r.source_files, r.reasons);

    if (r.io_uring_direct_slots != 0 &&
        (r.io_engine_requested == IoEngine::pread || r.io_uring_direct == IoDirectMode::off)) {
        throw Error(Failure::invalid_group,
                    "PPR_IO_URING_DIRECT_SLOTS / io-uring-direct-slots requires io_uring/auto and direct I/O enabled");
    }

    // Buffered I/O page-cache auto-preset (only when direct-io resolved to off)
    if (r.auto_opt == AutoOptMode::on && auto_ctx.enabled && r.io_uring_direct == IoDirectMode::off) {
        preset.expert_fadv_random = true;
        preset_reasons["expert-fadv-random"] = "auto_preset: buffered random expert reads";
    }

    r.cs_pretouch = pick_layered_option("cs-pretouch", cli_opts.cs_pretouch,
                                        file_opts.cs_pretouch, layers.files,
                                        dir_opts.cs_pretouch, layers.config_dir,
                                        env_bool("PPR_CS_PRETOUCH"), preset.cs_pretouch, preset_reasons,
                                        false, r.sources.cs_pretouch, r.source_files, r.reasons);

    r.expert_fadv_random = pick_layered_option("expert-fadv-random", cli_opts.expert_fadv_random,
                                               file_opts.expert_fadv_random, layers.files,
                                               dir_opts.expert_fadv_random, layers.config_dir,
                                               env_bool("PPR_EXPERT_FADV_RANDOM"), preset.expert_fadv_random, preset_reasons,
                                               false, r.sources.expert_fadv_random, r.source_files, r.reasons);
    r.expert_fadv_dontneed = pick_layered_option("expert-fadv-dontneed", cli_opts.expert_fadv_dontneed,
                                                 file_opts.expert_fadv_dontneed, layers.files,
                                                 dir_opts.expert_fadv_dontneed, layers.config_dir,
                                                 env_bool("PPR_EXPERT_FADV_DONTNEED"), std::optional<bool>{}, empty_reasons,
                                                 false, r.sources.expert_fadv_dontneed, r.source_files, r.reasons);

    std::optional<std::string> env_pack;
    if (const char * v = nonempty_env("PPR_NONEXPERT_PACK")) {
        reject_config_placeholder("PPR_NONEXPERT_PACK", v);
        env_pack = std::string(v);
    }
    r.nonexpert_pack = pick_layered_option("nonexpert-pack", cli_opts.nonexpert_pack,
                                           file_opts.nonexpert_pack, layers.files,
                                           dir_opts.nonexpert_pack, layers.config_dir,
                                           env_pack, std::optional<std::string>{}, empty_reasons,
                                           std::string{}, r.sources.nonexpert_pack, r.source_files, r.reasons);
    r.nonexpert_pack_madv_seq = pick_layered_option("nonexpert-pack-madv-seq", cli_opts.nonexpert_pack_madv_seq,
                                                    file_opts.nonexpert_pack_madv_seq, layers.files,
                                                    dir_opts.nonexpert_pack_madv_seq, layers.config_dir,
                                                    env_bool("PPR_NONEXPERT_PACK_MADV_SEQ"), std::optional<bool>{}, empty_reasons,
                                                    false, r.sources.nonexpert_pack_madv_seq, r.source_files, r.reasons);

    std::optional<PrefillCsRetain> env_retain;
    if (const char * v = nonempty_env("PPR_PREFILL_CS_RETAIN")) {
        env_retain = parse_config_prefill_cs_retain("PPR_PREFILL_CS_RETAIN", v);
    }
    r.prefill_cs_retain = pick_layered_option("prefill-cs-retain", cli_opts.prefill_cs_retain,
                                              file_opts.prefill_cs_retain, layers.files,
                                              dir_opts.prefill_cs_retain, layers.config_dir,
                                              env_retain, preset.prefill_cs_retain, preset_reasons,
                                              PrefillCsRetain::all, r.sources.prefill_cs_retain, r.source_files, r.reasons);
    r.prefill_double_buffer = pick_layered_option("prefill-double-buffer", cli_opts.prefill_double_buffer,
                                                  file_opts.prefill_double_buffer, layers.files,
                                                  dir_opts.prefill_double_buffer, layers.config_dir,
                                                  env_bool("PPR_PREFILL_DOUBLE_BUFFER"), preset.prefill_double_buffer, preset_reasons,
                                                  false, r.sources.prefill_double_buffer, r.source_files, r.reasons);
    r.prefill_coalesce_read = pick_layered_option("prefill-coalesce-read", cli_opts.prefill_coalesce_read,
                                                  file_opts.prefill_coalesce_read, layers.files,
                                                  dir_opts.prefill_coalesce_read, layers.config_dir,
                                                  env_bool("PPR_PREFILL_COALESCE_READ"), preset.prefill_coalesce_read, preset_reasons,
                                                  false, r.sources.prefill_coalesce_read, r.source_files, r.reasons);
    r.group_identity_check = pick_layered_option("group-identity-check", cli_opts.group_identity_check,
                                                 file_opts.group_identity_check, layers.files,
                                                 dir_opts.group_identity_check, layers.config_dir,
                                                 env_bool("PPR_GROUP_IDENTITY_CHECK"), std::optional<bool>{}, empty_reasons,
                                                 false, r.sources.group_identity_check, r.source_files, r.reasons);

    r.p0_io_threads = pick_layered_option("p0-io-threads", cli_opts.p0_io_threads,
                                          file_opts.p0_io_threads, layers.files,
                                          dir_opts.p0_io_threads, layers.config_dir,
                                          env_size("PPR_P0_IO_THREADS", 1, 8), preset.p0_io_threads, preset_reasons,
                                          std::size_t{1}, r.sources.p0_io_threads, r.source_files, r.reasons);
    r.p0_max_rounds = pick_layered_option("p0-max-rounds", cli_opts.p0_max_rounds,
                                          file_opts.p0_max_rounds, layers.files,
                                          dir_opts.p0_max_rounds, layers.config_dir,
                                          env_size("PPR_P0_MAX_ROUNDS", 1, 16), std::optional<std::size_t>{}, empty_reasons,
                                          std::size_t{1}, r.sources.p0_max_rounds, r.source_files, r.reasons);
    r.p0_coalesce_us = pick_layered_option("p0-coalesce-us", cli_opts.p0_coalesce_us,
                                           file_opts.p0_coalesce_us, layers.files,
                                           dir_opts.p0_coalesce_us, layers.config_dir,
                                           env_u64("PPR_P0_COALESCE_US", 0, 1000000), std::optional<std::uint64_t>{}, empty_reasons,
                                           std::uint64_t{0}, r.sources.p0_coalesce_us, r.source_files, r.reasons);
    r.p0_coalesce_min = pick_layered_option("p0-coalesce-min", cli_opts.p0_coalesce_min,
                                            file_opts.p0_coalesce_min, layers.files,
                                            dir_opts.p0_coalesce_min, layers.config_dir,
                                            env_size("PPR_P0_COALESCE_MIN", 0, 1024), std::optional<std::size_t>{}, empty_reasons,
                                            std::size_t{0}, r.sources.p0_coalesce_min, r.source_files, r.reasons);
    r.p0_tail_wait_us = pick_layered_option("p0-tail-wait-us", cli_opts.p0_tail_wait_us,
                                            file_opts.p0_tail_wait_us, layers.files,
                                            dir_opts.p0_tail_wait_us, layers.config_dir,
                                            env_u64("PPR_P0_TAIL_WAIT_US", 0, 1000000), std::optional<std::uint64_t>{}, empty_reasons,
                                            std::uint64_t{0}, r.sources.p0_tail_wait_us, r.source_files, r.reasons);

    r.sched_d21 = pick_layered_option("sched-d21", cli_opts.sched_d21,
                                      file_opts.sched_d21, layers.files,
                                      dir_opts.sched_d21, layers.config_dir,
                                      env_bool("PPR_SCHED_D21"), std::optional<bool>{}, empty_reasons,
                                      false, r.sources.sched_d21, r.source_files, r.reasons);
    r.p0_pause_p2 = pick_layered_option("p0-pause-p2", cli_opts.p0_pause_p2,
                                        file_opts.p0_pause_p2, layers.files,
                                        dir_opts.p0_pause_p2, layers.config_dir,
                                        env_bool("PPR_P0_PAUSE_P2"), std::optional<bool>{}, empty_reasons,
                                        false, r.sources.p0_pause_p2, r.source_files, r.reasons);
    r.p2_cancel_roles = pick_layered_option("p2-cancel-roles", cli_opts.p2_cancel_roles,
                                            file_opts.p2_cancel_roles, layers.files,
                                            dir_opts.p2_cancel_roles, layers.config_dir,
                                            env_bool("PPR_P2_CANCEL_ROLES"), std::optional<bool>{}, empty_reasons,
                                            false, r.sources.p2_cancel_roles, r.source_files, r.reasons);
    r.p2_role_ready = pick_layered_option("p2-role-ready", cli_opts.p2_role_ready,
                                          file_opts.p2_role_ready, layers.files,
                                          dir_opts.p2_role_ready, layers.config_dir,
                                          env_bool("PPR_P2_ROLE_READY"), std::optional<bool>{}, empty_reasons,
                                          false, r.sources.p2_role_ready, r.source_files, r.reasons);

    // SlotPool options with higher-source off suppressing strictly lower-source sub-options.
    r.slot_pool_enabled = pick_layered_option("slot-pool", cli_opts.slot_pool.enabled,
                                              file_opts.slot_pool.enabled, layers.files,
                                              dir_opts.slot_pool.enabled, layers.config_dir,
                                              env_bool("PPR_SLOT_POOL"), preset.slot_pool.enabled, preset_reasons,
                                              false, r.sources.slot_pool, r.source_files, r.reasons);
    const bool sp_off = !r.slot_pool_enabled;

    std::optional<std::vector<double>> env_sp_weights;
    if (!parent_suppresses(sp_off, r.sources.slot_pool, ConfigSource::env)) {
        if (const char * raw = nonempty_env("PPR_SLOT_CLASS_WEIGHTS")) {
            try {
                env_sp_weights = parse_slot_class_weights(raw);
            } catch (const Error & err) {
                throw Error(err.failure, std::string("PPR_SLOT_CLASS_WEIGHTS: ") + err.what());
            }
        }
    }
    r.slot_class_weights = pick_layered_option(
        "slot-class-weights", cli_opts.slot_pool.class_weights,
        filter_by_parent(file_opts.slot_pool.class_weights, sp_off, r.sources.slot_pool, ConfigSource::file), layers.files,
        filter_by_parent(dir_opts.slot_pool.class_weights, sp_off, r.sources.slot_pool, ConfigSource::config_dir), layers.config_dir,
        env_sp_weights, std::optional<std::vector<double>>{}, empty_reasons,
        std::vector<double>{}, r.sources.slot_class_weights, r.source_files, r.reasons);
    if (!r.slot_class_weights.empty() && !r.slot_pool_enabled) {
        if (r.sources.slot_class_weights == ConfigSource::env) {
            throw Error(Failure::invalid_group, "PPR_SLOT_CLASS_WEIGHTS requires PPR_SLOT_POOL=1");
        }
        throw Error(Failure::invalid_group, "slot-class-weights requires slot-pool=1");
    }

    std::optional<std::string> env_sp_stats;
    if (!parent_suppresses(sp_off, r.sources.slot_pool, ConfigSource::env)) {
        if (const char * raw = nonempty_env("PPR_SLOT_POOL_STATS_OUT")) {
            reject_config_placeholder("PPR_SLOT_POOL_STATS_OUT", raw);
            env_sp_stats = std::string(raw);
        }
    }
    r.slot_pool_stats_out = pick_layered_option(
        "slot-pool-stats-out", cli_opts.slot_pool.stats_out,
        filter_by_parent(file_opts.slot_pool.stats_out, sp_off, r.sources.slot_pool, ConfigSource::file), layers.files,
        filter_by_parent(dir_opts.slot_pool.stats_out, sp_off, r.sources.slot_pool, ConfigSource::config_dir), layers.config_dir,
        env_sp_stats, std::optional<std::string>{}, empty_reasons,
        std::string{}, r.sources.slot_pool_stats_out, r.source_files, r.reasons);
    if (!r.slot_pool_stats_out.empty() && !r.slot_pool_enabled) {
        if (r.sources.slot_pool_stats_out == ConfigSource::env) {
            throw Error(Failure::invalid_group, "PPR_SLOT_POOL_STATS_OUT requires PPR_SLOT_POOL=1");
        }
        throw Error(Failure::invalid_group, "slot-pool-stats-out requires slot-pool=1");
    }

    // Stage C Type 3 opt-in options (never auto-enabled)
    r.prefetch_direct = pick_layered_option("prefetch-direct", cli_opts.prefetch_direct,
                                            file_opts.prefetch_direct, layers.files,
                                            dir_opts.prefetch_direct, layers.config_dir,
                                            env_bool("PPR_PREFETCH_DIRECT"), std::optional<bool>{}, empty_reasons,
                                            false, r.sources.prefetch_direct, r.source_files, r.reasons);

    std::optional<std::string> env_lp;
    if (const char * v = nonempty_env("PPR_LINEAR_PREDICTOR")) {
        reject_config_placeholder("PPR_LINEAR_PREDICTOR", v);
        env_lp = std::string(v);
    }
    r.linear_predictor = pick_layered_option("linear-predictor", cli_opts.linear_predictor,
                                             file_opts.linear_predictor, layers.files,
                                             dir_opts.linear_predictor, layers.config_dir,
                                             env_lp, std::optional<std::string>{}, empty_reasons,
                                             std::string{}, r.sources.linear_predictor, r.source_files, r.reasons);
    r.linear_predictor_tau = pick_layered_option("linear-predictor-tau", cli_opts.linear_predictor_tau,
                                                 file_opts.linear_predictor_tau, layers.files,
                                                 dir_opts.linear_predictor_tau, layers.config_dir,
                                                 env_double("PPR_LINEAR_PREDICTOR_TAU", 0.05, 0.99),
                                                 std::optional<double>{}, empty_reasons,
                                                 0.80, r.sources.linear_predictor_tau, r.source_files, r.reasons);
    r.linear_predictor_max_per_layer = pick_layered_option("linear-predictor-max-per-layer",
                                                           cli_opts.linear_predictor_max_per_layer,
                                                           file_opts.linear_predictor_max_per_layer, layers.files,
                                                           dir_opts.linear_predictor_max_per_layer, layers.config_dir,
                                                           env_size("PPR_LINEAR_PREDICTOR_MAX_PER_LAYER", 1, 16),
                                                           std::optional<std::size_t>{}, empty_reasons,
                                                           std::size_t{6}, r.sources.linear_predictor_max_per_layer, r.source_files, r.reasons);
    std::optional<LinearPredictorGateMode> env_lp_gate;
    if (const char * v = nonempty_env("PPR_LINEAR_PREDICTOR_GATE")) {
        env_lp_gate = parse_config_gate_mode("PPR_LINEAR_PREDICTOR_GATE", v);
    }
    r.linear_predictor_gate = pick_layered_option("linear-predictor-gate", cli_opts.linear_predictor_gate,
                                                  file_opts.linear_predictor_gate, layers.files,
                                                  dir_opts.linear_predictor_gate, layers.config_dir,
                                                  env_lp_gate, std::optional<LinearPredictorGateMode>{}, empty_reasons,
                                                  LinearPredictorGateMode::auto_gate,
                                                  r.sources.linear_predictor_gate, r.source_files, r.reasons);
    r.linear_predictor_min_ctx = pick_layered_option("linear-predictor-min-ctx", cli_opts.linear_predictor_min_ctx,
                                                     file_opts.linear_predictor_min_ctx, layers.files,
                                                     dir_opts.linear_predictor_min_ctx, layers.config_dir,
                                                     env_size("PPR_LINEAR_PREDICTOR_MIN_CTX", 0, 1048576),
                                                     std::optional<std::size_t>{}, empty_reasons,
                                                     std::size_t{1024}, r.sources.linear_predictor_min_ctx, r.source_files, r.reasons);
    r.linear_predictor_window_ratio = pick_layered_option("linear-predictor-window-ratio",
                                                          cli_opts.linear_predictor_window_ratio,
                                                          file_opts.linear_predictor_window_ratio, layers.files,
                                                          dir_opts.linear_predictor_window_ratio, layers.config_dir,
                                                          env_double("PPR_LINEAR_PREDICTOR_WINDOW_RATIO", 0.5, 10.0),
                                                          std::optional<double>{}, empty_reasons,
                                                          2.2, r.sources.linear_predictor_window_ratio, r.source_files, r.reasons);
    r.linear_predictor_min_io_share = pick_layered_option("linear-predictor-min-io-share",
                                                          cli_opts.linear_predictor_min_io_share,
                                                          file_opts.linear_predictor_min_io_share, layers.files,
                                                          dir_opts.linear_predictor_min_io_share, layers.config_dir,
                                                          env_double("PPR_LINEAR_PREDICTOR_MIN_IO_SHARE", 0.0, 0.95),
                                                          std::optional<double>{}, empty_reasons,
                                                          0.10, r.sources.linear_predictor_min_io_share, r.source_files, r.reasons);
    r.linear_predictor_eval_steps = pick_layered_option("linear-predictor-eval-steps",
                                                        cli_opts.linear_predictor_eval_steps,
                                                        file_opts.linear_predictor_eval_steps, layers.files,
                                                        dir_opts.linear_predictor_eval_steps, layers.config_dir,
                                                        env_size("PPR_LINEAR_PREDICTOR_EVAL_STEPS", 4, 1024),
                                                        std::optional<std::size_t>{}, empty_reasons,
                                                        std::size_t{64}, r.sources.linear_predictor_eval_steps, r.source_files, r.reasons);
    r.linear_predictor_min_hit_rate = pick_layered_option("linear-predictor-min-hit-rate",
                                                          cli_opts.linear_predictor_min_hit_rate,
                                                          file_opts.linear_predictor_min_hit_rate, layers.files,
                                                          dir_opts.linear_predictor_min_hit_rate, layers.config_dir,
                                                          env_double("PPR_LINEAR_PREDICTOR_MIN_HIT_RATE", 0.0, 1.0),
                                                          std::optional<double>{}, empty_reasons,
                                                          0.55, r.sources.linear_predictor_min_hit_rate, r.source_files, r.reasons);
    std::optional<std::string> env_lp_stats;
    if (const char * v = nonempty_env("PPR_LINEAR_PREDICTOR_STATS_OUT")) {
        reject_config_placeholder("PPR_LINEAR_PREDICTOR_STATS_OUT", v);
        env_lp_stats = std::string(v);
    }
    r.linear_predictor_stats_out = pick_layered_option("linear-predictor-stats-out",
                                                       cli_opts.linear_predictor_stats_out,
                                                       file_opts.linear_predictor_stats_out, layers.files,
                                                       dir_opts.linear_predictor_stats_out, layers.config_dir,
                                                       env_lp_stats, std::optional<std::string>{}, empty_reasons,
                                                       std::string{}, r.sources.linear_predictor_stats_out, r.source_files, r.reasons);
    r.ss_prefetch_max_inflight_mib = pick_layered_option("ss-prefetch-max-inflight-mib",
                                                         cli_opts.ss_prefetch_max_inflight_mib,
                                                         file_opts.ss_prefetch_max_inflight_mib, layers.files,
                                                         dir_opts.ss_prefetch_max_inflight_mib, layers.config_dir,
                                                         env_size("PPR_SS_PREFETCH_MAX_INFLIGHT_MIB", 4, 128),
                                                         std::optional<std::size_t>{}, empty_reasons,
                                                         std::size_t{24}, r.sources.ss_prefetch_max_inflight_mib, r.source_files, r.reasons);
    r.ss_prefetch_threads = pick_layered_option("ss-prefetch-threads",
                                                cli_opts.ss_prefetch_threads,
                                                file_opts.ss_prefetch_threads, layers.files,
                                                dir_opts.ss_prefetch_threads, layers.config_dir,
                                                env_size("PPR_SS_PREFETCH_THREADS", 0, 4),
                                                std::optional<std::size_t>{}, empty_reasons,
                                                std::size_t{0}, r.sources.ss_prefetch_threads, r.source_files, r.reasons);

    const bool lp_any_sub =
        r.sources.linear_predictor_tau != ConfigSource::default_value ||
        r.sources.linear_predictor_max_per_layer != ConfigSource::default_value ||
        r.sources.linear_predictor_gate != ConfigSource::default_value ||
        r.sources.linear_predictor_min_ctx != ConfigSource::default_value ||
        r.sources.linear_predictor_window_ratio != ConfigSource::default_value ||
        r.sources.linear_predictor_min_io_share != ConfigSource::default_value ||
        r.sources.linear_predictor_eval_steps != ConfigSource::default_value ||
        r.sources.linear_predictor_min_hit_rate != ConfigSource::default_value ||
        r.sources.ss_prefetch_max_inflight_mib != ConfigSource::default_value ||
        r.sources.ss_prefetch_threads != ConfigSource::default_value ||
        !r.linear_predictor_stats_out.empty();
    if (lp_any_sub && r.linear_predictor.empty()) {
        throw Error(Failure::invalid_group,
                    "linear-predictor-* options require explicit --linear-predictor / PPR_LINEAR_PREDICTOR");
    }

    // Type 2b independent safety guard: ALWAYS defaults to auto_detect even when --auto-opt off!
    std::optional<DesktopVramGuardMode> env_desktop_guard;
    if (const char * v = nonempty_env("PPR_DESKTOP_VRAM_GUARD")) {
        reject_config_placeholder("PPR_DESKTOP_VRAM_GUARD", v);
        env_desktop_guard = parse_desktop_vram_guard_mode(v);
    }
    r.desktop_vram_guard = pick_layered_option("desktop-vram-guard", cli_opts.desktop_vram_guard,
                                               file_opts.desktop_vram_guard, layers.files,
                                               dir_opts.desktop_vram_guard, layers.config_dir,
                                               env_desktop_guard, std::optional<DesktopVramGuardMode>{}, empty_reasons,
                                               DesktopVramGuardMode::auto_detect,
                                               r.sources.desktop_vram_guard, r.source_files, r.reasons);

    // Consolidated Type C heterogeneous options
    r.hetero_io_threads = pick_layered_option("hetero-io-threads", cli_opts.hetero_io_threads,
                                              file_opts.hetero_io_threads, layers.files,
                                              dir_opts.hetero_io_threads, layers.config_dir,
                                              env_size("PPR_HETERO_IO_THREADS", 0, 16),
                                              preset.hetero_io_threads, preset_reasons,
                                              std::size_t{0}, r.sources.hetero_io_threads, r.source_files, r.reasons);

    std::optional<HeteroVramPolicy> env_vram_policy;
    if (const char * v = nonempty_env("PPR_HETERO_VRAM_POLICY")) {
        env_vram_policy = parse_config_hetero_vram_policy("PPR_HETERO_VRAM_POLICY", v);
    }
    r.hetero_vram_policy = pick_layered_option("hetero-vram-policy", cli_opts.hetero_vram_policy,
                                               file_opts.hetero_vram_policy, layers.files,
                                               dir_opts.hetero_vram_policy, layers.config_dir,
                                               env_vram_policy, preset.hetero_vram_policy, preset_reasons,
                                               HeteroVramPolicy::lru, r.sources.hetero_vram_policy, r.source_files, r.reasons);

    std::optional<HeteroColdCpuMode> env_cold_cpu;
    if (const char * v = nonempty_env("PPR_HETERO_COLD_CPU")) {
        env_cold_cpu = parse_config_hetero_cold_cpu("PPR_HETERO_COLD_CPU", v);
    }
    r.hetero_cold_cpu = pick_layered_option("hetero-cold-cpu", cli_opts.hetero_cold_cpu,
                                            file_opts.hetero_cold_cpu, layers.files,
                                            dir_opts.hetero_cold_cpu, layers.config_dir,
                                            env_cold_cpu, preset.hetero_cold_cpu, preset_reasons,
                                            HeteroColdCpuMode::off, r.sources.hetero_cold_cpu, r.source_files, r.reasons);

    std::optional<int> env_cold_threads;
    if (const auto v = env_u64("PPR_HETERO_COLD_THREADS", 0, 64)) {
        env_cold_threads = static_cast<int>(*v);
    }
    r.hetero_cold_threads = pick_layered_option("hetero-cold-threads", cli_opts.hetero_cold_threads,
                                                file_opts.hetero_cold_threads, layers.files,
                                                dir_opts.hetero_cold_threads, layers.config_dir,
                                                env_cold_threads, preset.hetero_cold_threads, preset_reasons,
                                                0, r.sources.hetero_cold_threads, r.source_files, r.reasons);

    std::optional<HeteroHsTieringMode> env_hs_tiering;
    if (const char * v = nonempty_env("PPR_HETERO_HS_TIERING")) {
        env_hs_tiering = parse_config_hetero_hs_tiering("PPR_HETERO_HS_TIERING", v);
    }
    r.hetero_hs_tiering = pick_layered_option("hetero-hs-tiering", cli_opts.hetero_hs_tiering,
                                              file_opts.hetero_hs_tiering, layers.files,
                                              dir_opts.hetero_hs_tiering, layers.config_dir,
                                              env_hs_tiering, preset.hetero_hs_tiering, preset_reasons,
                                              HeteroHsTieringMode::off, r.sources.hetero_hs_tiering, r.source_files, r.reasons);

    // Type 3 hetero knobs (never auto-enabled)
    std::optional<bool> env_hetero_prefetch;
    if (const char * v = nonempty_env("PPR_HETERO_PREFETCH")) {
        reject_config_placeholder("PPR_HETERO_PREFETCH", v);
        if (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "true") == 0) {
            env_hetero_prefetch = true;
        } else if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0) {
            env_hetero_prefetch = false;
        } else {
            throw Error(Failure::invalid_group,
                        std::string("invalid PPR_HETERO_PREFETCH='") + v + "' (expected 0 or 1)");
        }
    }
    r.hetero_prefetch = pick_layered_option("hetero-prefetch", cli_opts.hetero_prefetch,
                                            file_opts.hetero_prefetch, layers.files,
                                            dir_opts.hetero_prefetch, layers.config_dir,
                                            env_hetero_prefetch, std::optional<bool>{}, empty_reasons,
                                            false, r.sources.hetero_prefetch, r.source_files, r.reasons);

    r.hetero_max_promo_per_layer = pick_layered_option(
        "hetero-max-promo-per-layer", cli_opts.hetero_max_promo_per_layer,
        file_opts.hetero_max_promo_per_layer, layers.files,
        dir_opts.hetero_max_promo_per_layer, layers.config_dir,
        env_size("PPR_HETERO_MAX_PROMO_PER_LAYER", 0, 64), std::optional<std::size_t>{}, empty_reasons,
        std::size_t{1}, r.sources.hetero_max_promo_per_layer, r.source_files, r.reasons);

    std::optional<std::uint16_t> env_promo_hyst;
    if (const auto v = env_u64("PPR_HETERO_PROMO_HYSTERESIS", 0, 1024)) {
        env_promo_hyst = static_cast<std::uint16_t>(*v);
    }
    r.hetero_promo_hysteresis = pick_layered_option(
        "hetero-promo-hysteresis", cli_opts.hetero_promo_hysteresis,
        file_opts.hetero_promo_hysteresis, layers.files,
        dir_opts.hetero_promo_hysteresis, layers.config_dir,
        env_promo_hyst, std::optional<std::uint16_t>{}, empty_reasons,
        std::uint16_t{2}, r.sources.hetero_promo_hysteresis, r.source_files, r.reasons);

    r.hetero_promo_grace = pick_layered_option(
        "hetero-promo-grace", cli_opts.hetero_promo_grace,
        file_opts.hetero_promo_grace, layers.files,
        dir_opts.hetero_promo_grace, layers.config_dir,
        env_u64("PPR_HETERO_PROMO_GRACE", 0, 100000), std::optional<std::uint64_t>{}, empty_reasons,
        std::uint64_t{2}, r.sources.hetero_promo_grace, r.source_files, r.reasons);

    r.hetero_evict_cooldown = pick_layered_option(
        "hetero-evict-cooldown", cli_opts.hetero_evict_cooldown,
        file_opts.hetero_evict_cooldown, layers.files,
        dir_opts.hetero_evict_cooldown, layers.config_dir,
        env_u64("PPR_HETERO_EVICT_COOLDOWN", 0, 100000), std::optional<std::uint64_t>{}, empty_reasons,
        std::uint64_t{4}, r.sources.hetero_evict_cooldown, r.source_files, r.reasons);

    r.hetero_uma_host_hs = pick_layered_option(
        "hetero-uma-host-hs", cli_opts.hetero_uma_host_hs,
        file_opts.hetero_uma_host_hs, layers.files,
        dir_opts.hetero_uma_host_hs, layers.config_dir,
        env_bool("PPR_HETERO_UMA_HOST_HS"), std::optional<bool>{}, empty_reasons,
        false, r.sources.hetero_uma_host_hs, r.source_files, r.reasons);

    auto env_on_off = [](const char * name, bool allow_auto) -> std::optional<bool> {
        if (const char * v = nonempty_env(name)) {
            const std::string_view sv(v);
            if (sv == "1" || sv == "on" || (allow_auto && sv == "auto")) return true;
            if (sv == "0" || sv == "off") return false;
            throw Error(Failure::invalid_group, std::string("invalid ") + name + "='" + v + "'");
        }
        return std::nullopt;
    };
    r.hetero_resident_mode = pick_layered_option(
        "hetero-resident-mode", cli_opts.hetero_resident_mode,
        file_opts.hetero_resident_mode, layers.files,
        dir_opts.hetero_resident_mode, layers.config_dir,
        env_on_off("PPR_HETERO_RESIDENT_MODE", true), std::optional<bool>{}, empty_reasons,
        true, r.sources.hetero_resident_mode, r.source_files, r.reasons);
    r.hetero_resident_routes = pick_layered_option(
        "hetero-resident-routes", cli_opts.hetero_resident_routes,
        file_opts.hetero_resident_routes, layers.files,
        dir_opts.hetero_resident_routes, layers.config_dir,
        env_on_off("PPR_HETERO_RESIDENT_ROUTES", false), std::optional<bool>{}, empty_reasons,
        true, r.sources.hetero_resident_routes, r.source_files, r.reasons);
    r.hetero_adaptive_ubatch = pick_layered_option(
        "hetero-adaptive-ubatch", cli_opts.hetero_adaptive_ubatch,
        file_opts.hetero_adaptive_ubatch, layers.files,
        dir_opts.hetero_adaptive_ubatch, layers.config_dir,
        env_on_off("PPR_HETERO_ADAPTIVE_UBATCH", false), std::optional<bool>{}, empty_reasons,
        true, r.sources.hetero_adaptive_ubatch, r.source_files, r.reasons);
    r.hetero_driver_reserve = pick_layered_option(
        "hetero-driver-reserve", cli_opts.hetero_driver_reserve,
        file_opts.hetero_driver_reserve, layers.files,
        dir_opts.hetero_driver_reserve, layers.config_dir,
        env_u64("PPR_HETERO_DRIVER_RESERVE", 0, std::numeric_limits<std::uint64_t>::max()),
        std::optional<std::uint64_t>{}, empty_reasons,
        std::uint64_t{0}, r.sources.hetero_driver_reserve, r.source_files, r.reasons);

    r.store_recovery_ms = pick_layered_option("store-recovery-ms", cli_opts.store_recovery_ms,
                                              file_opts.store_recovery_ms, layers.files,
                                              dir_opts.store_recovery_ms, layers.config_dir,
                                              std::optional<std::uint64_t>{}, std::optional<std::uint64_t>{}, empty_reasons,
                                              std::uint64_t{500}, r.sources.store_recovery_ms, r.source_files, r.reasons);
    r.store_recovery_scan_limit = pick_layered_option("store-recovery-scan-limit", cli_opts.store_recovery_scan_limit,
                                                      file_opts.store_recovery_scan_limit, layers.files,
                                                      dir_opts.store_recovery_scan_limit, layers.config_dir,
                                                      std::optional<std::size_t>{}, std::optional<std::size_t>{}, empty_reasons,
                                                      std::size_t{4096}, r.sources.store_recovery_scan_limit, r.source_files, r.reasons);
    r.capture_queue_shards = pick_layered_option("capture-queue-shards", cli_opts.capture_queue_shards,
                                                 file_opts.capture_queue_shards, layers.files,
                                                 dir_opts.capture_queue_shards, layers.config_dir,
                                                 std::optional<std::size_t>{}, std::optional<std::size_t>{}, empty_reasons,
                                                 std::size_t{8}, r.sources.capture_queue_shards, r.source_files, r.reasons);

    if (resolve_io_backend) {
        IoEngineConfig io_cfg{r.io_engine_requested, r.io_uring_qd, r.io_uring_direct, r.io_uring_direct_slots};
        r.io_engine_effective = BatchIoBackend::resolve_engine(io_cfg);
        if (r.io_engine_requested == IoEngine::auto_select) {
            r.reasons["io-engine"] =
                (r.io_engine_effective == IoEngine::io_uring)
                    ? "probe_io_capabilities: io_uring supported"
                    : "probe_io_capabilities: io_uring unsupported, fallback to pread";
        }
    } else {
        r.io_engine_effective = r.io_engine_requested;
    }

    return r;
}

ResolvedRuntimeConfig resolve_runtime_config(const RuntimeOptions & cli_opts,
                                             const RuntimeOptions & file_opts,
                                             bool resolve_io_backend) {
    RuntimeConfigLayers layers;
    layers.cli = cli_opts;
    layers.files.options = file_opts;
    AutoPresetContext auto_ctx;
    auto_ctx.enabled = false;
    return resolve_runtime_config(layers, auto_ctx, resolve_io_backend);
}

ResolvedRuntimeConfig resolve_runtime_config(const RuntimeOptions & explicit_opts,
                                             bool resolve_io_backend) {
    return resolve_runtime_config(explicit_opts, RuntimeOptions{}, resolve_io_backend);
}

ScopedLocalRuntimeOptions::ScopedLocalRuntimeOptions(RuntimeOptions options) noexcept
    : previous_(std::move(tls_local_runtime_options)) {
    tls_local_runtime_options = std::move(options);
}

ScopedLocalRuntimeOptions::~ScopedLocalRuntimeOptions() noexcept {
    tls_local_runtime_options = std::move(previous_);
}

const RuntimeOptions * active_local_runtime_options() noexcept {
    return tls_local_runtime_options ? &(*tls_local_runtime_options) : nullptr;
}

std::optional<ProcessIoCounters> read_process_io(const char * path) noexcept {
    if (!path || *path == '\0') {
        return std::nullopt;
    }
    try {
        std::ifstream file(path);
        if (!file.is_open()) {
            return std::nullopt;
        }
        std::string key;
        std::uint64_t value = 0;
        ProcessIoCounters io;
        bool seen_rchar = false;
        bool seen_read_bytes = false;
        while (file >> key >> value) {
            if (key == "rchar:") {
                io.rchar = value;
                seen_rchar = true;
            } else if (key == "read_bytes:") {
                io.read_bytes = value;
                seen_read_bytes = true;
            }
        }
        if (!file.eof() || !seen_rchar || !seen_read_bytes) {
            return std::nullopt;
        }
        return io;
    } catch (...) {
        return std::nullopt;
    }
}

} // namespace ppr
