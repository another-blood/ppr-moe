#include "ppr/runtime_config.hpp"
#include "ppr/aos_sidecar.hpp"
#include "ppr/pass_composition.hpp"
#include "ppr/pass_planner.hpp"
#include "ppr/pass_registry.hpp"
#include "ppr/toml_config.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <set>
#include <sstream>
#include <utility>

#ifdef __APPLE__
#include <crt_externs.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#elif !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
extern char ** environ;
#endif

namespace ppr {
namespace {

thread_local std::optional<RuntimeOptions> tls_local_runtime_options;
thread_local const std::map<std::string, std::string> * tls_resolve_env_override = nullptr;

struct ScopedResolveEnvOverride {
    const std::map<std::string, std::string> * prev = nullptr;
    explicit ScopedResolveEnvOverride(const std::map<std::string, std::string> * map_ptr) noexcept
        : prev(tls_resolve_env_override) {
        tls_resolve_env_override = map_ptr;
    }
    ~ScopedResolveEnvOverride() noexcept {
        tls_resolve_env_override = prev;
    }
    ScopedResolveEnvOverride(const ScopedResolveEnvOverride &) = delete;
    ScopedResolveEnvOverride & operator=(const ScopedResolveEnvOverride &) = delete;
};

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
    if (tls_resolve_env_override != nullptr) {
        if (!name) {
            return nullptr;
        }
        const auto it = tls_resolve_env_override->find(name);
        if (it == tls_resolve_env_override->end() || it->second.empty()) {
            return nullptr;
        }
        return it->second.c_str();
    }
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
                      const std::optional<T> & rule_val,
                      const LayeredRuntimeOptions & rule_layer,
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
    if (rule_val.has_value()) {
        src_out = ConfigSource::rule_load;
        if (const auto * sf = lookup_source_file(rule_layer, key)) {
            out_files[key] = *sf;
        }
        return *rule_val;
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
        case ConfigSource::rule_load: return "rule_load";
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

const char * kv_offload_mode_name(KvOffloadMode mode) noexcept {
    switch (mode) {
        case KvOffloadMode::off: return "off";
        case KvOffloadMode::tier_a: return "tier_a";
        case KvOffloadMode::b1_hybrid: return "b1_hybrid";
        case KvOffloadMode::b2_paged: return "b2_paged";
        case KvOffloadMode::auto_select: return "auto";
    }
    return "tier_a";
}

const char * kv_b2_exec_mode_name(KvB2ExecMode mode) noexcept {
    switch (mode) {
        case KvB2ExecMode::auto_select: return "auto";
        case KvB2ExecMode::ext_rows: return "ext_rows";
        case KvB2ExecMode::scratch_gather: return "scratch_gather";
    }
    return "auto";
}

const char * kv_b3_cold_dtype_name(KvB3ColdDtype dtype) noexcept {
    switch (dtype) {
        case KvB3ColdDtype::off: return "off";
        case KvB3ColdDtype::q4_0: return "q4_0";
        case KvB3ColdDtype::q3_ppr: return "q3_ppr";
        case KvB3ColdDtype::q2_ppr: return "q2_ppr";
        case KvB3ColdDtype::q3_k: return "q3_k";
    }
    return "off";
}

const char * kv_b3_summary_dtype_name(KvB3SummaryDtype dtype) noexcept {
    switch (dtype) {
        case KvB3SummaryDtype::f16: return "f16";
        case KvB3SummaryDtype::q8_0: return "q8_0";
    }
    return "f16";
}

const char * kv_b3_warm_dtype_name(KvB3WarmDtype dtype) noexcept {
    switch (dtype) {
        case KvB3WarmDtype::auto_select: return "auto";
        case KvB3WarmDtype::f16:         return "f16";
        case KvB3WarmDtype::q8_0:        return "q8_0";
        case KvB3WarmDtype::quant_ext:   return "quant_ext";
    }
    return "f16";
}

KvB3WarmDtype parse_kv_b3_warm_dtype(const char * value, bool * valid_out) noexcept {
    if (valid_out) {
        *valid_out = true;
    }
    if (!value || value[0] == '\0') {
        return KvB3WarmDtype::auto_select;
    }
    std::string s;
    for (const unsigned char * p = reinterpret_cast<const unsigned char *>(value); *p != '\0'; ++p) {
        if (!std::isspace(*p)) {
            s.push_back(static_cast<char>(std::tolower(*p)));
        }
    }
    if (s.empty() || s == "auto") {
        return KvB3WarmDtype::auto_select;
    }
    if (s == "f16" || s == "fp16") {
        return KvB3WarmDtype::f16;
    }
    if (s == "q8_0" || s == "q8") {
        return KvB3WarmDtype::q8_0;
    }
    if (s == "quant_ext" || s == "quant") {
        return KvB3WarmDtype::quant_ext;
    }
    if (valid_out) {
        *valid_out = false;
    }
    return KvB3WarmDtype::auto_select;
}

const char * kv_streaming_granularity_name(KvStreamingGranularity g) noexcept {
    switch (g) {
        case KvStreamingGranularity::low:    return "low";
        case KvStreamingGranularity::medium: return "medium";
        case KvStreamingGranularity::high:   return "high";
    }
    return "low";
}

std::uint32_t kv_streaming_granularity_tokens(KvStreamingGranularity g) noexcept {
    switch (g) {
        case KvStreamingGranularity::low:    return 4u;
        case KvStreamingGranularity::medium: return 16u;
        case KvStreamingGranularity::high:   return 32u;
    }
    return 4u;
}

KvStreamingGranularity parse_kv_streaming_granularity(const char * value, bool * valid_out) noexcept {
    if (valid_out) {
        *valid_out = true;
    }
    if (!value || value[0] == '\0') {
        return KvStreamingGranularity::low;
    }
    std::string low;
    for (const unsigned char * p = reinterpret_cast<const unsigned char *>(value); *p != '\0'; ++p) {
        if (!std::isspace(*p)) {
            low.push_back(static_cast<char>(std::tolower(*p)));
        }
    }
    if (low == "low" || low == "fine" || low == "default" || low == "4") {
        return KvStreamingGranularity::low;
    }
    if (low == "medium" || low == "med" || low == "balanced" || low == "16") {
        return KvStreamingGranularity::medium;
    }
    if (low == "high" || low == "coarse" || low == "32") {
        return KvStreamingGranularity::high;
    }
    if (valid_out) {
        *valid_out = false;
    }
    return KvStreamingGranularity::low;
}

const char * async_overlap_mode_name(AsyncOverlapMode mode) noexcept {
    switch (mode) {
        case AsyncOverlapMode::auto_select: return "auto";
        case AsyncOverlapMode::on: return "on";
        case AsyncOverlapMode::off: return "off";
    }
    return "auto";
}

const char * ppr_preset_mode_name(PprPresetMode mode) noexcept {
    switch (mode) {
        case PprPresetMode::none:       return "none";
        case PprPresetMode::exact:      return "exact";
        case PprPresetMode::balanced:   return "balanced";
        case PprPresetMode::throughput: return "throughput";
    }
    return "none";
}

namespace {

bool starts_with(std::string_view text, std::string_view prefix) noexcept {
    return text.size() >= prefix.size() && text.substr(0, prefix.size()) == prefix;
}

std::string format_retired_ss_error(const char * kind, std::string_view name) {
    return std::string("retired ") + kind + " '" + std::string(name) +
           "': the linear SS -> HS predictor and router signal capture stack was retired in PPR v0.6.4; "
           "migrate to PPRHOT01 (hotspot profile), PPR_HS_WARMER, and PPR_COLD_NVME_ASYNC_PATH=auto";
}

bool is_retired_env_name(std::string_view name) noexcept {
    return name == "PPR_LINEAR_PREDICTOR" ||
           starts_with(name, "PPR_LINEAR_PREDICTOR_") ||
           name == "PPR_SS_CAPTURE" ||
           starts_with(name, "PPR_SS_CAPTURE_") ||
           starts_with(name, "PPR_SS_") ||
           name == "PPR_DUMP_ROUTER_SIGNALS" ||
           name == "PPR_HETERO_DUMP_ROUTER_SIGNALS";
}

} // namespace

bool is_retired_runtime_option(std::string_view key) noexcept {
    const auto eq = key.find('=');
    if (eq != std::string_view::npos) {
        key = key.substr(0, eq);
    }
    if (starts_with(key, "--")) {
        key.remove_prefix(2);
    }
    if (starts_with(key, "ppr-")) {
        const auto tail = key.substr(4);
        if (tail == "linear-predictor" || starts_with(tail, "linear-predictor-") ||
            tail == "ss-capture" || starts_with(tail, "ss-capture-") ||
            tail == "ss-prefetch" || starts_with(tail, "ss-prefetch-") ||
            tail == "dump-router-signals") {
            return true;
        }
    }
    return key == "linear-predictor" ||
           starts_with(key, "linear-predictor-") ||
           key == "ss-capture" ||
           starts_with(key, "ss-capture-") ||
           key == "ss-prefetch" ||
           starts_with(key, "ss-prefetch-") ||
           key == "dump-router-signals";
}

void reject_retired_runtime_option(std::string_view key) {
    if (is_retired_runtime_option(key)) {
        const auto eq = key.find('=');
        const std::string_view name = (eq != std::string_view::npos) ? key.substr(0, eq) : key;
        throw Error(Failure::invalid_group, format_retired_ss_error("configuration option", name));
    }
}

namespace {

bool cli_option_takes_separate_value(std::string_view opt) noexcept {
    // Common llama-cli / llama-server / PPR flags whose next argv token is an arbitrary value
    // (e.g., --prompt ss-prefetch, --alias --ss-prefetch, -m ..., --config ...).
    return opt == "-p" || opt == "--prompt" ||
           opt == "-sp" || opt == "--system-prompt" ||
           opt == "-f" || opt == "--file" ||
           opt == "-bf" || opt == "--binary-file" ||
           opt == "-a" || opt == "--alias" ||
           opt == "-m" || opt == "--model" ||
           opt == "-md" || opt == "--model-draft" ||
           opt == "-hf" || opt == "--hf-repo" ||
           opt == "-hfd" || opt == "--hf-repo-draft" ||
           opt == "-hff" || opt == "--hf-file" ||
           opt == "-r" || opt == "--reverse-prompt" ||
           opt == "--grammar" || opt == "--grammar-file" ||
           opt == "-j" || opt == "--json-schema" ||
           opt == "-jf" || opt == "--json-schema-file" ||
           opt == "--chat-template" || opt == "--chat-template-file" ||
           opt == "--host" || opt == "--port" || opt == "--path" ||
           opt == "--api-key" || opt == "--api-key-file" ||
           opt == "--ssl-key-file" || opt == "--ssl-cert-file" ||
           opt == "--log-file" || opt == "--slot-save-path" ||
           opt == "--lora" || opt == "--lora-scaled" || opt == "--mmproj" ||
           opt == "--config" || opt == "--config-dir" || opt == "--ppr-preset" ||
           opt == "--slot-sched-expert-aware" || opt == "--pinned-sync" ||
           opt == "-c" || opt == "--ctx-size" || opt == "--kv-unified-per-slot" ||
           opt == "-b" || opt == "--batch-size" ||
           opt == "-ub" || opt == "--ubatch-size" ||
           opt == "-n" || opt == "--predict" || opt == "--n-predict" ||
           opt == "-ngl" || opt == "--n-gpu-layers" || opt == "--gpu-layers" ||
           opt == "-ngld" || opt == "--n-gpu-layers-draft" ||
           opt == "-ts" || opt == "--tensor-split" ||
           opt == "-np" || opt == "--parallel" ||
           opt == "-t" || opt == "--threads" || opt == "-tb" || opt == "--threads-batch" ||
           opt == "-fa" || opt == "--flash-attn" ||
           opt == "-fit" || opt == "--fit" ||
           opt == "-ctk" || opt == "--cache-type-k" ||
           opt == "-ctv" || opt == "--cache-type-v" ||
           opt == "--spec-type" || opt == "--spec-auto" || opt == "--spec-draft-n-max" ||
           opt == "--spec-ngram-mod-n-min" || opt == "--spec-ngram-mod-n-max" ||
           opt == "--spec-concurrency-gate" || opt == "--mixed-batch-prefill-cap" ||
           opt == "-lv" || opt == "--verbosity" ||
           opt == "-s" || opt == "--seed" ||
           opt == "--temp" || opt == "--top-k" || opt == "--top-p" ||
           opt == "--override-tensor" || opt == "-ot" ||
           opt == "--override-kv" || opt == "-kv" ||
           opt == "--desktop-vram-max-pct" ||
           opt == "--desktop-vram-headroom-tier" ||
           opt == "--profile-match-os" ||
           opt == "--aos-cache" || opt == "--aos-verify" ||
           opt == "--aos-cache-dir" || opt == "--aos-pack-scope" ||
           opt == "--aos-pack-min-free-bytes" ||
           opt == "--kv-spill-direct-io" || opt == "--kv-b3-warm-dtype" ||
           opt == "--kv-streaming" || opt == "--kv-streaming-granularity" ||
           opt == "--kv-streaming-cs-tokens" || opt == "--kv-streaming-cs-ratio" ||
           opt == "--stream-kv-profile";
}

} // namespace

void reject_retired_runtime_cli_args(int argc, const char * const * argv) {
    for (int i = 1; i < argc; ++i) {
        if (!argv[i]) {
            continue;
        }
        const std::string_view arg(argv[i]);
        if (arg == "--") {
            break;
        }
        // Only flag tokens starting with "--" can be retired CLI options; bare values like
        // "ss-prefetch" are never CLI flags.
        if (starts_with(arg, "--") && is_retired_runtime_option(arg)) {
            reject_retired_runtime_option(arg);
        }
        // Skip the value token of known value-taking options (e.g. "--prompt --ss-prefetch").
        if (arg.find('=') == std::string_view::npos && cli_option_takes_separate_value(arg)) {
            ++i;
        }
    }
}

void reject_retired_runtime_env() {
#if defined(_WIN32)
    char ** envp = _environ;
#elif defined(__APPLE__)
    char ** envp = *_NSGetEnviron();
#else
    char ** envp = environ;
#endif
    if (envp != nullptr) {
        for (char ** cur = envp; *cur != nullptr; ++cur) {
            const std::string_view entry(*cur);
            const auto eq = entry.find('=');
            if (eq == std::string_view::npos) {
                continue;
            }
            const std::string_view name = entry.substr(0, eq);
            const std::string_view value = entry.substr(eq + 1);
            if (!value.empty() && is_retired_env_name(name)) {
                throw Error(Failure::invalid_group, format_retired_ss_error("environment variable", name));
            }
        }
    }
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

std::uint64_t parse_config_byte_size(std::string_view key, std::string_view value,
                                     std::uint64_t min_val, std::uint64_t max_val) {
    const std::string_view trimmed = trim_ascii(value);
    reject_config_placeholder(key, trimmed);
    std::string s(trimmed);
    std::string lower = s;
    for (char & c : lower) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    std::uint64_t mult = 1;
    auto strip_suffix = [&](std::string_view suf, std::uint64_t m) -> bool {
        if (lower.size() > suf.size() &&
            lower.compare(lower.size() - suf.size(), suf.size(), suf) == 0) {
            s.resize(s.size() - suf.size());
            mult = m;
            return true;
        }
        return false;
    };
    if (!strip_suffix("gib", 1ULL << 30) &&
        !strip_suffix("mib", 1ULL << 20) &&
        !strip_suffix("kib", 1ULL << 10) &&
        !strip_suffix("gb", 1ULL << 30) &&
        !strip_suffix("mb", 1ULL << 20) &&
        !strip_suffix("kb", 1ULL << 10) &&
        !strip_suffix("g", 1ULL << 30) &&
        !strip_suffix("m", 1ULL << 20) &&
        !strip_suffix("k", 1ULL << 10) &&
        !strip_suffix("b", 1ULL)) {
        // plain bytes
    }
    const std::uint64_t base = parse_config_u64(
        key, s, 0, std::numeric_limits<std::uint64_t>::max() / mult);
    const std::uint64_t bytes = base * mult;
    if (bytes < min_val || bytes > max_val) {
        throw Error(Failure::invalid_group,
                    "invalid " + std::string(key) + "='" + std::string(value) +
                    "' (bytes out of range " + std::to_string(min_val) + ".." + std::to_string(max_val) + ")");
    }
    return bytes;
}

KvOffloadMode parse_config_kv_offload_mode(std::string_view key, std::string_view value) {
    const std::string_view v = trim_ascii(value);
    reject_config_placeholder(key, v);
    if (equals_ci(v, "off") || v == "0") {
        return KvOffloadMode::off;
    }
    if (equals_ci(v, "auto")) {
        return KvOffloadMode::auto_select;
    }
    if (equals_ci(v, "tier_a") || equals_ci(v, "a")) {
        return KvOffloadMode::tier_a;
    }
    if (equals_ci(v, "b1_hybrid") || equals_ci(v, "b1")) {
        return KvOffloadMode::b1_hybrid;
    }
    if (equals_ci(v, "b2_paged") || equals_ci(v, "b2")) {
        return KvOffloadMode::b2_paged;
    }
    throw Error(Failure::invalid_group,
                "invalid " + std::string(key) + "='" + std::string(value) +
                "' (expected auto|off|tier_a|b1_hybrid|b2_paged)");
}

KvB2ExecMode parse_config_kv_b2_exec_mode(std::string_view key, std::string_view value) {
    const std::string_view v = trim_ascii(value);
    reject_config_placeholder(key, v);
    if (equals_ci(v, "auto")) {
        return KvB2ExecMode::auto_select;
    }
    if (equals_ci(v, "ext_rows") || equals_ci(v, "ext-rows")) {
        return KvB2ExecMode::ext_rows;
    }
    if (equals_ci(v, "scratch_gather") || equals_ci(v, "scratch-gather") || equals_ci(v, "gather")) {
        return KvB2ExecMode::scratch_gather;
    }
    throw Error(Failure::invalid_group,
                "invalid " + std::string(key) + "='" + std::string(value) +
                "' (expected auto|ext_rows|scratch_gather)");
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
    bool any_positive = false;
    std::string_view rem = value;
    while (true) {
        const auto comma = rem.find(',');
        const auto token = trim_ascii(rem.substr(0, comma));
        if (token.empty()) {
            throw Error(Failure::invalid_group,
                        "invalid " + std::string(key) + "='" + std::string(value) +
                        "' (empty weight)");
        }
        const double w = parse_config_double(key, token, 0.0, 1e6);
        if (w >= 1e-6) {
            any_positive = true;
        }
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
    if (!any_positive) {
        throw Error(Failure::invalid_group,
                    "invalid " + std::string(key) + "='" + std::string(value) +
                    "' (at least one weight must be positive)");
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

KvB3ColdDtype parse_config_kv_b3_cold_dtype(std::string_view key, std::string_view value) {
    const std::string_view v = trim_ascii(value);
    reject_config_placeholder(key, v);
    if (equals_ci(v, "off") || equals_ci(v, "none") || v == "0") {
        return KvB3ColdDtype::off;
    }
    if (equals_ci(v, "q4_0") || equals_ci(v, "q4")) {
        return KvB3ColdDtype::q4_0;
    }
    if (equals_ci(v, "q3_ppr") || equals_ci(v, "q3")) {
        return KvB3ColdDtype::q3_ppr;
    }
    if (equals_ci(v, "q2_ppr") || equals_ci(v, "q2")) {
        return KvB3ColdDtype::q2_ppr;
    }
    if (equals_ci(v, "q3_k")) {
        return KvB3ColdDtype::q3_k;
    }
    throw Error(Failure::invalid_group,
                "invalid " + std::string(key) + "='" + std::string(value) +
                "' (expected off, q4_0, q3_k, q3_ppr, or q2_ppr)");
}

KvB3SummaryDtype parse_config_kv_b3_summary_dtype(std::string_view key, std::string_view value) {
    const std::string_view v = trim_ascii(value);
    reject_config_placeholder(key, v);
    if (equals_ci(v, "f16") || equals_ci(v, "fp16")) {
        return KvB3SummaryDtype::f16;
    }
    if (equals_ci(v, "q8_0") || equals_ci(v, "q8") || equals_ci(v, "int8")) {
        return KvB3SummaryDtype::q8_0;
    }
    throw Error(Failure::invalid_group,
                "invalid " + std::string(key) + "='" + std::string(value) +
                "' (expected f16 or q8_0)");
}

KvB3WarmDtype parse_config_kv_b3_warm_dtype(std::string_view key, std::string_view value) {
    const std::string_view v = trim_ascii(value);
    reject_config_placeholder(key, v);
    bool valid = false;
    const std::string copy(v);
    const KvB3WarmDtype out = parse_kv_b3_warm_dtype(copy.c_str(), &valid);
    if (!valid) {
        throw Error(Failure::invalid_group,
                    "invalid " + std::string(key) + "='" + std::string(value) +
                    "' (expected auto, f16, q8_0, or quant_ext)");
    }
    return out;
}

KvStreamingGranularity parse_config_kv_streaming_granularity(std::string_view key, std::string_view value) {
    const std::string_view v = trim_ascii(value);
    reject_config_placeholder(key, v);
    bool valid = false;
    const std::string copy(v);
    const KvStreamingGranularity out = parse_kv_streaming_granularity(copy.c_str(), &valid);
    if (!valid) {
        throw Error(Failure::invalid_group,
                    "invalid " + std::string(key) + "='" + std::string(value) +
                    "' (expected low|medium|high|4|16|32)");
    }
    return out;
}

namespace {

double parse_config_desktop_vram_max_pct(std::string_view key, std::string_view value) {
    const std::string_view v = trim_ascii(value);
    reject_config_placeholder(key, v);
    if (v == "0" || equals_ci(v, "off") || equals_ci(v, "auto") || equals_ci(v, "none")) {
        return 0.0;
    }
    return parse_config_double(key, v, 50.0, 99.5);
}

std::string parse_config_desktop_vram_headroom_tier(std::string_view key, std::string_view value) {
    const std::string_view v = trim_ascii(value);
    reject_config_placeholder(key, v);
    UmaHeadroomTier tier = UmaHeadroomTier::Auto;
    if (!parse_uma_headroom_tier(v, tier)) {
        throw Error(Failure::invalid_group,
                    "invalid " + std::string(key) + "='" + std::string(value) +
                    "' (expected auto|low|medium|high)");
    }
    return std::string(uma_headroom_tier_name(tier));
}

std::string parse_config_match_os(std::string_view key, std::string_view value) {
    const std::string_view v = trim_ascii(value);
    reject_config_placeholder(key, v);
    if (equals_ci(v, "linux"))   return "linux";
    if (equals_ci(v, "macos"))   return "macos";
    if (equals_ci(v, "android")) return "android";
    if (equals_ci(v, "windows")) return "windows";
    if (equals_ci(v, "other"))   return "other";
    throw Error(Failure::invalid_group,
                "invalid " + std::string(key) + "='" + std::string(value) +
                "' (expected linux|macos|android|windows|other)");
}

bool parse_config_flex_bool(std::string_view key, std::string_view value, bool allow_auto_true = false) {
    const std::string_view v = trim_ascii(value);
    reject_config_placeholder(key, v);
    if (v == "1" || equals_ci(v, "on") || equals_ci(v, "true") || equals_ci(v, "yes") ||
        (allow_auto_true && equals_ci(v, "auto"))) {
        return true;
    }
    if (v == "0" || equals_ci(v, "off") || equals_ci(v, "false") || equals_ci(v, "no")) {
        return false;
    }
    throw Error(Failure::invalid_group,
                "invalid " + std::string(key) + "='" + std::string(value) +
                (allow_auto_true ? "' (expected 0|1|on|off|true|false|auto)"
                                 : "' (expected 0|1|on|off|true|false)"));
}

std::string parse_config_aos_cache(std::string_view key, std::string_view value) {
    const std::string_view v = trim_ascii(value);
    reject_config_placeholder(key, v);
    if (equals_ci(v, "auto")) {
        return "auto";
    }
    if (equals_ci(v, "auto_pack") || equals_ci(v, "auto-pack")) {
        return "auto_pack";
    }
    if (equals_ci(v, "off") || v == "0" || equals_ci(v, "none") || equals_ci(v, "false")) {
        return "off";
    }
    return std::string(v);
}

std::string parse_config_aos_pack_scope(std::string_view key, std::string_view value) {
    const std::string_view v = trim_ascii(value);
    reject_config_placeholder(key, v);
    if (equals_ci(v, "all_moe") || equals_ci(v, "all-moe")) {
        return "all_moe";
    }
    if (equals_ci(v, "paged_only") || equals_ci(v, "paged-only")) {
        return "paged_only";
    }
    throw Error(Failure::invalid_group,
                "invalid " + std::string(key) + "='" + std::string(value) +
                "' (expected all_moe or paged_only)");
}

std::string parse_config_aos_verify(std::string_view key, std::string_view value) {
    const std::string_view v = trim_ascii(value);
    reject_config_placeholder(key, v);
    if (equals_ci(v, "auto") || v == "0" || equals_ci(v, "off") || equals_ci(v, "false")) {
        return "auto";
    }
    if (equals_ci(v, "full") || equals_ci(v, "strict") || v == "1" || equals_ci(v, "true")) {
        return "full";
    }
    throw Error(Failure::invalid_group,
                "invalid " + std::string(key) + "='" + std::string(value) +
                "' (expected auto or full)");
}

} // namespace

AsyncOverlapMode parse_config_async_overlap_mode(std::string_view key, std::string_view value) {
    const std::string_view v = trim_ascii(value);
    reject_config_placeholder(key, v);
    if (equals_ci(v, "auto")) {
        return AsyncOverlapMode::auto_select;
    }
    if (equals_ci(v, "on") || equals_ci(v, "true") || v == "1") {
        return AsyncOverlapMode::on;
    }
    if (equals_ci(v, "off") || equals_ci(v, "false") || v == "0") {
        return AsyncOverlapMode::off;
    }
    throw Error(Failure::invalid_group,
                "invalid " + std::string(key) + "='" + std::string(value) +
                "' (expected auto, on, or off)");
}

PprPresetMode parse_config_ppr_preset(std::string_view key, std::string_view value) {
    const std::string_view v = trim_ascii(value);
    reject_config_placeholder(key, v);
    if (equals_ci(v, "exact")) {
        return PprPresetMode::exact;
    }
    if (equals_ci(v, "balanced")) {
        return PprPresetMode::balanced;
    }
    if (equals_ci(v, "throughput")) {
        return PprPresetMode::throughput;
    }
    throw Error(Failure::invalid_group,
                "invalid " + std::string(key) + "='" + std::string(value) +
                "' (expected exact, balanced, or throughput)");
}

static std::string parse_config_tri_mode_str(std::string_view key, std::string_view value) {
    const std::string_view v = trim_ascii(value);
    reject_config_placeholder(key, v);
    if (equals_ci(v, "auto")) {
        return "auto";
    }
    if (equals_ci(v, "on") || v == "1" || equals_ci(v, "true")) {
        return "on";
    }
    if (equals_ci(v, "off") || v == "0" || equals_ci(v, "false")) {
        return "off";
    }
    throw Error(Failure::invalid_group,
                "invalid " + std::string(key) + "='" + std::string(value) +
                "' (expected auto, on, or off)");
}

static std::string parse_config_mixed_prefill_cap_str(std::string_view key, std::string_view value) {
    const std::string_view v = trim_ascii(value);
    reject_config_placeholder(key, v);
    if (equals_ci(v, "auto")) {
        return "auto";
    }
    if (equals_ci(v, "off") || v == "0" || equals_ci(v, "false")) {
        return "off";
    }
    std::uint64_t parsed = 0;
    if (v.empty()) {
        throw Error(Failure::invalid_group,
                    "invalid " + std::string(key) + "='' (expected auto, off, 0, or positive integer 1..1048576)");
    }
    for (char c : v) {
        if (c < '0' || c > '9') {
            throw Error(Failure::invalid_group,
                        "invalid " + std::string(key) + "='" + std::string(value) +
                        "' (expected auto, off, 0, or positive integer 1..1048576)");
        }
        parsed = parsed * 10ULL + static_cast<std::uint64_t>(c - '0');
        if (parsed > 1048576ULL) {
            throw Error(Failure::invalid_group,
                        "invalid " + std::string(key) + "='" + std::string(value) +
                        "' (exceeds maximum 1048576)");
        }
    }
    if (parsed == 0ULL) {
        return "off";
    }
    return std::to_string(parsed);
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
           !topology.has_value() && !os.has_value();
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
    } else if (key == "--profile-match-os") {
        spec.os = parse_config_match_os(key, value);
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
    const std::string actual_os = (ctx.os.has_value() && !ctx.os->empty())
        ? *ctx.os
        : std::string(classify_host_os_name());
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
        if (spec.os.has_value() && *spec.os != actual_os) {
            fail_mismatch(spec.source_file, "profile-match-os", *spec.os,
                          "host OS", actual_os);
        }
    }
}

std::vector<std::filesystem::path> list_config_dir_files(const std::filesystem::path & dir_path) {
    std::error_code lstat_ec;
    const auto dlstat = std::filesystem::symlink_status(dir_path, lstat_ec);
    if (lstat_ec) {
        const bool is_loop = (lstat_ec == std::errc::too_many_symbolic_link_levels);
        throw Error(Failure::invalid_group,
                    std::string(is_loop ? "config_limit_exceeded: " : "") +
                    "cannot stat config-dir path '" + dir_path.string() + "': " + lstat_ec.message());
    }
    const bool dir_is_sym = std::filesystem::is_symlink(dlstat);
    std::error_code ec;
    const auto dst = std::filesystem::status(dir_path, ec);
    if (ec || !std::filesystem::is_directory(dst)) {
        const bool is_sym_fail =
            (ec == std::errc::too_many_symbolic_link_levels) ||
            (dir_is_sym && (ec == std::errc::no_such_file_or_directory || !std::filesystem::is_directory(dst)));
        throw Error(Failure::invalid_group,
                    std::string(is_sym_fail ? "config_limit_exceeded: " : "") +
                    "config-dir path does not exist or is not a readable directory: '" + dir_path.string() + "'");
    }
    std::vector<std::pair<std::string, std::filesystem::path>> entries;
    std::filesystem::directory_iterator it(dir_path, ec);
    if (ec) {
        throw Error(Failure::invalid_group,
                    "config_limit_exceeded: cannot read config-dir '" + dir_path.string() + "': " + ec.message());
    }
    std::filesystem::directory_iterator end_it;
    while (!ec && it != end_it) {
        const auto entry_path = it->path();
        const std::string name = entry_path.filename().string();
        if (!name.empty() && name.front() != '.') {
            const bool is_toml = (name.size() >= 5u && name.compare(name.size() - 5u, 5u, ".toml") == 0);
            const bool is_cfg = (name.size() >= 4u && name.compare(name.size() - 4u, 4u, ".cfg") == 0);
            if (is_toml || is_cfg) {
                std::error_code entry_lstat_ec;
                const auto lst = std::filesystem::symlink_status(entry_path, entry_lstat_ec);
                if (entry_lstat_ec) {
                    throw Error(Failure::invalid_group,
                                "config_limit_exceeded: cannot stat config-dir entry '" +
                                entry_path.string() + "': " + entry_lstat_ec.message());
                }
                const bool is_sym = std::filesystem::is_symlink(lst);
                std::error_code file_ec;
                const auto st = std::filesystem::status(entry_path, file_ec);
                if (file_ec) {
                    throw Error(Failure::invalid_group,
                                "config_limit_exceeded: broken or cyclic symlink in config-dir: '" +
                                entry_path.string() + "' (" + file_ec.message() + ")");
                }
                if (std::filesystem::is_directory(st)) {
                    if (is_sym) {
                        throw Error(Failure::invalid_group,
                                    "config_limit_exceeded: symlink in config-dir does not target a regular file: '" +
                                    entry_path.string() + "'");
                    }
                } else if (!std::filesystem::is_regular_file(st)) {
                    throw Error(Failure::invalid_group,
                                "config_limit_exceeded: non-regular file in config-dir: '" +
                                entry_path.string() + "'");
                } else {
                    if (entries.size() >= kMaxConfigDirFiles) {
                        throw Error(Failure::invalid_group,
                                    "config_limit_exceeded: config-dir '" + dir_path.string() +
                                    "' exceeds maximum of " + std::to_string(kMaxConfigDirFiles) +
                                    " config files");
                    }
                    entries.emplace_back(name, entry_path);
                }
            }
        }
        it.increment(ec);
    }
    if (ec) {
        throw Error(Failure::invalid_group,
                    "config_limit_exceeded: error iterating config-dir '" + dir_path.string() + "': " + ec.message());
    }
    std::sort(entries.begin(), entries.end(),
              [](const auto & a, const auto & b) { return a.first < b.first; });
    std::set<std::string> cfg_stems;
    std::set<std::string> toml_stems;
    for (const auto & item : entries) {
        if (item.first.size() >= 4u && item.first.compare(item.first.size() - 4u, 4u, ".cfg") == 0) {
            cfg_stems.insert(item.first.substr(0u, item.first.size() - 4u));
        } else if (item.first.size() >= 5u && item.first.compare(item.first.size() - 5u, 5u, ".toml") == 0) {
            toml_stems.insert(item.first.substr(0u, item.first.size() - 5u));
        }
    }
    for (const auto & stem : cfg_stems) {
        if (toml_stems.count(stem) > 0u) {
            std::fprintf(stderr,
                         "[ppr-cfg] WARN %s: config-dir contains both '%s.cfg' and '%s.toml'; both will be evaluated in ASCII lex order\n",
                         dir_path.string().c_str(), stem.c_str(), stem.c_str());
        }
    }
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
    reject_retired_runtime_option(key);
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
    } else if (key == "--desktop-vram-guard") {
        reject_config_placeholder(key, value);
        desktop_vram_guard = parse_desktop_vram_guard_mode(value);
    } else if (key == "--desktop-vram-headroom-tier") {
        desktop_vram_headroom_tier = parse_config_desktop_vram_headroom_tier(key, value);
    } else if (key == "--desktop-vram-max-pct") {
        desktop_vram_max_pct = parse_config_desktop_vram_max_pct(key, value);
    } else if (key == "--aos-cache") {
        aos_cache = parse_config_aos_cache(key, value);
    } else if (key == "--aos-verify") {
        aos_verify = parse_config_aos_verify(key, value);
    } else if (key == "--aos-cache-dir") {
        reject_config_placeholder(key, value);
        if (value.find('\0') != std::string_view::npos) {
            throw Error(Failure::invalid_group, "aos-cache-dir must not contain embedded NUL");
        }
        aos_cache_dir = std::string(trim_ascii(value));
    } else if (key == "--aos-pack-scope") {
        aos_pack_scope = parse_config_aos_pack_scope(key, value);
    } else if (key == "--aos-pack-min-free-bytes") {
        aos_pack_min_free_bytes = parse_config_byte_size(key, value, 0ULL, 4ULL << 40);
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
    } else if (key == "--hetero-prefill-protect-decode-hot" || key == "--prefill-protect-decode-hot") {
        hetero_prefill_protect_decode_hot = parse_config_bool(key, value);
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
    } else if (key == "--kv-offload-mode") {
        kv_offload_mode = parse_config_kv_offload_mode(key, value);
    } else if (key == "--kv-auto-exact") {
        const std::string_view v = trim_ascii(value);
        reject_config_placeholder(key, v);
        if (v == "1" || equals_ci(v, "on") || equals_ci(v, "true") || equals_ci(v, "yes")) {
            kv_auto_exact = true;
        } else if (v == "0" || equals_ci(v, "off") || equals_ci(v, "false") || equals_ci(v, "no")) {
            kv_auto_exact = false;
        } else {
            throw Error(Failure::invalid_group,
                        "invalid --kv-auto-exact '" + std::string(value) + "' (expected 0|1|on|off|true|false)");
        }
    } else if (key == "--kv-ram-budget") {
        kv_ram_budget = parse_config_byte_size(key, value, 0, std::numeric_limits<std::uint64_t>::max());
    } else if (key == "--kv-disk-dir") {
        reject_config_placeholder(key, value);
        kv_disk_dir = std::string(value);
    } else if (key == "--kv-disk-budget") {
        kv_disk_budget = parse_config_byte_size(key, value, kMinKvDiskBudgetBytes, 4ULL << 40);
    } else if (key == "--kv-disk-coalesce-mib") {
        kv_disk_coalesce_mib = static_cast<std::size_t>(parse_config_u64(key, value, 1, 4096));
    } else if (key == "--kv-disk-min-tokens") {
        kv_disk_min_tokens = static_cast<std::size_t>(parse_config_u64(key, value, 1, 1048576));
    } else if (key == "--kv-disk-flush-on-exit") {
        kv_disk_flush_on_exit = parse_config_flex_bool(key, value);
    } else if (key == "--kv-spill-direct-io") {
        kv_spill_direct_io = parse_config_flex_bool(key, value, /*allow_auto_true=*/true);
    } else if (key == "--kv-b1-cpu-layers") {
        kv_b1_cpu_layers = static_cast<std::size_t>(parse_config_u64(key, value, 0, 4096));
    } else if (key == "--kv-b2-exec") {
        kv_b2_exec_mode = parse_config_kv_b2_exec_mode(key, value);
    } else if (key == "--kv-b2-page-tokens") {
        const std::uint64_t pt = parse_config_u64(key, value, 16, 256);
        if (pt != 16 && pt != 32 && pt != 64 && pt != 128 && pt != 256) {
            throw Error(Failure::invalid_group,
                        "invalid --kv-b2-page-tokens '" + std::string(value) + "' (expected 16|32|64|128|256)");
        }
        kv_b2_page_tokens = static_cast<std::uint32_t>(pt);
    } else if (key == "--kv-b2-bypass-tokens") {
        const std::uint64_t v = parse_config_u64(key, value, 0, 262144);
        if (v != 0 && v < 128) {
            throw Error(Failure::invalid_group,
                        "invalid --kv-b2-bypass-tokens '" + std::string(value) + "' (expected 0 or 128..262144)");
        }
        kv_b2_bypass_tokens = static_cast<std::size_t>(v);
    } else if (key == "--kv-b2-sparse") {
        const std::string_view v = trim_ascii(value);
        reject_config_placeholder(key, v);
        if (v == "1" || equals_ci(v, "on") || equals_ci(v, "true") || equals_ci(v, "yes")) {
            kv_b2_sparse = true;
        } else if (v == "0" || equals_ci(v, "off") || equals_ci(v, "false") || equals_ci(v, "no")) {
            kv_b2_sparse = false;
        } else {
            throw Error(Failure::invalid_group,
                        "invalid --kv-b2-sparse '" + std::string(value) + "' (expected 0|1|on|off|true|false)");
        }
    } else if (key == "--kv-b2-topk-pages") {
        kv_b2_topk_pages = static_cast<std::uint32_t>(parse_config_u64(key, value, 1, 4096));
    } else if (key == "--kv-b2-sink-pages") {
        kv_b2_sink_pages = static_cast<std::uint32_t>(parse_config_u64(key, value, 0, 64));
    } else if (key == "--kv-b2-recent-pages") {
        kv_b2_recent_pages = static_cast<std::uint32_t>(parse_config_u64(key, value, 1, 256));
    } else if (key == "--kv-b3-cold-dtype") {
        kv_b3_cold_dtype = parse_config_kv_b3_cold_dtype(key, value);
    } else if (key == "--kv-b3-hot-pages") {
        kv_b3_hot_pages = static_cast<std::uint32_t>(parse_config_u64(key, value, 0, 16384));
    } else if (key == "--kv-b3-summary-dtype") {
        kv_b3_summary_dtype = parse_config_kv_b3_summary_dtype(key, value);
    } else if (key == "--kv-b3-warm-pages") {
        kv_b3_warm_pages = static_cast<std::uint32_t>(parse_config_u64(key, value, 0, 1024));
    } else if (key == "--kv-b3-warm-lag1") {
        kv_b3_warm_lag1 = parse_config_flex_bool(key, value);
    } else if (key == "--kv-b3-warm-dtype") {
        kv_b3_warm_dtype = parse_config_kv_b3_warm_dtype(key, value);
    } else if (key == "--kv-streaming") {
        kv_streaming = parse_config_flex_bool(key, value, /*allow_auto_true=*/true);
    } else if (key == "--kv-streaming-granularity") {
        kv_streaming_granularity = parse_config_kv_streaming_granularity(key, value);
    } else if (key == "--kv-streaming-cs-tokens") {
        kv_streaming_cs_tokens = static_cast<std::uint32_t>(parse_config_u64(key, value, 0, UINT32_MAX));
    } else if (key == "--kv-streaming-cs-ratio") {
        const double r_val = parse_config_double(key, value, 0.0, 1.0);
        if (!(r_val > 0.0 && r_val <= 1.0)) {
            throw Error(Failure::invalid_group,
                        "invalid --kv-streaming-cs-ratio '" + std::string(value) + "' (expected (0.0, 1.0])");
        }
        kv_streaming_cs_ratio = r_val;
    } else if (key == "--stream-kv-profile") {
        stream_kv_profile = parse_config_flex_bool(key, value);
    } else if (key == "--kv-elastic-borrow") {
        const std::string_view v = trim_ascii(value);
        reject_config_placeholder(key, v);
        if (equals_ci(v, "off") || v == "0" || equals_ci(v, "false")) {
            kv_elastic_borrow = ElasticKvBorrowMode::off;
        } else if (equals_ci(v, "auto")) {
            kv_elastic_borrow = ElasticKvBorrowMode::auto_select;
        } else if (equals_ci(v, "on") || v == "1" || equals_ci(v, "true")) {
            kv_elastic_borrow = ElasticKvBorrowMode::on;
        } else {
            throw Error(Failure::invalid_group,
                        "invalid --kv-elastic-borrow '" + std::string(value) + "' (expected off|auto|on)");
        }
    } else if (key == "--kv-elastic-floor-pct") {
        kv_elastic_floor_pct = static_cast<std::uint32_t>(parse_config_u64(key, value, 5, 95));
    } else if (key == "--kv-elastic-step-pct") {
        kv_elastic_step_pct = static_cast<std::uint32_t>(parse_config_u64(key, value, 1, 50));
    } else if (key == "--kv-elastic-headroom-pct") {
        kv_elastic_headroom_pct = static_cast<std::uint32_t>(parse_config_u64(key, value, 0, 50));
    } else if (key == "--kv-elastic-reclaim-hyst-pct") {
        kv_elastic_reclaim_hyst_pct = static_cast<std::uint32_t>(parse_config_u64(key, value, 1, 80));
    } else if (key == "--kv-elastic-reclaim-hold-ms") {
        kv_elastic_reclaim_hold_ms = static_cast<std::uint32_t>(parse_config_u64(key, value, 0, 600000));
    } else if (key == "--async-overlap") {
        async_overlap = parse_config_async_overlap_mode(key, value);
    } else if (key == "--async-h2d") {
        async_h2d = parse_config_async_overlap_mode(key, value);
    } else if (key == "--ppr-preset") {
        ppr_preset = parse_config_ppr_preset(key, value);
    } else if (key == "--l1l2-antipingpong") {
        const std::string_view sv = trim_ascii(value);
        reject_config_placeholder(key, sv);
        if (sv == "1" || equals_ci(sv, "on") || equals_ci(sv, "true") || equals_ci(sv, "yes")) {
            l1l2_antipingpong = true;
        } else if (sv == "0" || equals_ci(sv, "off") || equals_ci(sv, "false") || equals_ci(sv, "no")) {
            l1l2_antipingpong = false;
        } else {
            throw Error(Failure::invalid_group,
                        "invalid boolean option " + std::string(key) + "='" + std::string(value) +
                        "' (expected 0|1|on|off|true|false)");
        }
    } else if (key == "--spec-adaptive-d") {
        spec_adaptive_d = parse_config_tri_mode_str(key, value);
    } else if (key == "--spec-auto") {
        spec_auto = parse_config_tri_mode_str(key, value);
    } else if (key == "--spec-concurrency-gate") {
        spec_concurrency_gate = parse_config_tri_mode_str(key, value);
    } else if (key == "--mixed-batch-prefill-cap") {
        mixed_batch_prefill_cap = parse_config_mixed_prefill_cap_str(key, value);
    } else if (key == "--slot-sched-expert-aware") {
        slot_sched_expert_aware = parse_config_tri_mode_str(key, value);
    } else if (key == "--pinned-sync") {
        const std::string_view sv = trim_ascii(value);
        reject_config_placeholder(key, sv);
        if (sv == "1" || equals_ci(sv, "on") || equals_ci(sv, "true") || equals_ci(sv, "yes")) {
            pinned_sync = true;
        } else if (sv == "0" || equals_ci(sv, "off") || equals_ci(sv, "false") || equals_ci(sv, "no")) {
            pinned_sync = false;
        } else {
            throw Error(Failure::invalid_group,
                        "invalid boolean option " + std::string(key) + "='" + std::string(value) +
                        "' (expected 0|1|on|off|true|false)");
        }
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
    if (n_gpu_layers.has_value()) {
        out.n_gpu_layers = n_gpu_layers;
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
    out.desktop_vram_guard = desktop_vram_guard;
    if (sources.desktop_vram_headroom_tier != ConfigSource::default_value ||
        desktop_vram_headroom_tier != "auto") {
        out.desktop_vram_headroom_tier = desktop_vram_headroom_tier;
    }
    if (sources.desktop_vram_max_pct != ConfigSource::default_value ||
        (desktop_vram_max_pct >= 50.0 && desktop_vram_max_pct <= 99.5)) {
        out.desktop_vram_max_pct = desktop_vram_max_pct;
    }
    out.aos_cache = aos_cache;
    out.aos_verify = aos_verify;
    if (!aos_cache_dir.empty() || sources.aos_cache_dir != ConfigSource::default_value) {
        out.aos_cache_dir = aos_cache_dir;
    }
    if (aos_pack_scope != "all_moe" || sources.aos_pack_scope != ConfigSource::default_value) {
        out.aos_pack_scope = aos_pack_scope;
    }
    if (aos_pack_min_free_bytes != (2ULL << 30) || sources.aos_pack_min_free_bytes != ConfigSource::default_value) {
        out.aos_pack_min_free_bytes = aos_pack_min_free_bytes;
    }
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
    if (hetero_prefill_protect_decode_hot ||
        sources.hetero_prefill_protect_decode_hot != ConfigSource::default_value) {
        out.hetero_prefill_protect_decode_hot = hetero_prefill_protect_decode_hot;
    }
    out.hetero_uma_host_hs = hetero_uma_host_hs;
    out.hetero_resident_mode = hetero_resident_mode;
    if (hetero_paged_floor_pct > 0u) {
        out.hetero_paged_floor_pct = hetero_paged_floor_pct;
    }
    out.hetero_resident_routes = hetero_resident_routes;
    out.hetero_adaptive_ubatch = hetero_adaptive_ubatch;
    out.hetero_driver_reserve = hetero_driver_reserve;
    out.kv_offload_mode = kv_offload_mode;
    out.kv_auto_exact = kv_auto_exact;
    if (kv_ram_budget.has_value()) {
        out.kv_ram_budget = kv_ram_budget;
    }
    if (!kv_disk_dir.empty()) {
        out.kv_disk_dir = kv_disk_dir;
    }
    out.kv_disk_budget = kv_disk_budget;
    out.kv_disk_coalesce_mib = kv_disk_coalesce_mib;
    out.kv_disk_min_tokens = kv_disk_min_tokens;
    out.kv_disk_flush_on_exit = kv_disk_flush_on_exit;
    out.kv_spill_direct_io = kv_spill_direct_io;
    if (kv_b1_cpu_layers.has_value()) {
        out.kv_b1_cpu_layers = kv_b1_cpu_layers;
    }
    out.kv_b2_exec_mode = kv_b2_exec_mode;
    out.kv_b2_page_tokens = kv_b2_page_tokens;
    out.kv_b2_bypass_tokens = kv_b2_bypass_tokens;
    out.kv_b2_sparse = kv_b2_sparse;
    out.kv_b2_topk_pages = kv_b2_topk_pages;
    out.kv_b2_sink_pages = kv_b2_sink_pages;
    out.kv_b2_recent_pages = kv_b2_recent_pages;
    out.kv_b3_cold_dtype = kv_b3_cold_dtype;
    out.kv_b3_hot_pages = kv_b3_hot_pages;
    out.kv_b3_summary_dtype = kv_b3_summary_dtype;
    out.kv_b3_warm_pages = kv_b3_warm_pages;
    out.kv_b3_warm_lag1 = kv_b3_warm_lag1;
    out.kv_b3_warm_dtype = kv_b3_warm_dtype;
    out.kv_streaming = kv_streaming;
    out.kv_streaming_granularity = kv_streaming_granularity;
    {
        const bool cs_tok_set = (sources.kv_streaming_cs_tokens != ConfigSource::default_value);
        const bool cs_rat_set = (sources.kv_streaming_cs_ratio != ConfigSource::default_value);
        if (cs_tok_set && cs_rat_set &&
            static_cast<int>(sources.kv_streaming_cs_ratio) > static_cast<int>(sources.kv_streaming_cs_tokens)) {
            // Preserve cross-layer precedence when higher-layer cs_ratio overrode lower-layer cs_tokens.
            out.kv_streaming_cs_tokens = 0u;
            out.kv_streaming_cs_ratio = kv_streaming_cs_ratio;
        } else {
            if (cs_tok_set) {
                out.kv_streaming_cs_tokens = kv_streaming_cs_tokens;
            }
            if (cs_rat_set &&
                (!cs_tok_set || kv_streaming_cs_tokens == 0u ||
                 static_cast<int>(sources.kv_streaming_cs_ratio) >= static_cast<int>(sources.kv_streaming_cs_tokens))) {
                out.kv_streaming_cs_ratio = kv_streaming_cs_ratio;
            }
        }
    }
    out.stream_kv_profile = stream_kv_profile;
    out.kv_elastic_borrow = kv_elastic_borrow;
    out.kv_elastic_floor_pct = kv_elastic_floor_pct;
    out.kv_elastic_step_pct = kv_elastic_step_pct;
    out.kv_elastic_headroom_pct = kv_elastic_headroom_pct;
    out.kv_elastic_reclaim_hyst_pct = kv_elastic_reclaim_hyst_pct;
    out.kv_elastic_reclaim_hold_ms = kv_elastic_reclaim_hold_ms;
    out.async_overlap = async_overlap;
    out.async_h2d = async_h2d;
    if (ppr_preset != PprPresetMode::none) {
        out.ppr_preset = ppr_preset;
    }
    if (!plan_base_token.empty()) {
        out.plan_base_token = plan_base_token;
    }
    if (!entry_mode.empty()) {
        out.entry_mode = entry_mode;
    }
    if (!entry_pass.empty()) {
        out.entry_pass = entry_pass;
    }
    out.l1l2_antipingpong = l1l2_antipingpong;
    out.spec_adaptive_d = spec_adaptive_d;
    out.spec_auto = spec_auto;
    if (!spec_strategy.empty()) {
        out.spec_strategy = spec_strategy;
    }
    out.spec_concurrency_gate = spec_concurrency_gate;
    out.mixed_batch_prefill_cap = mixed_batch_prefill_cap;
    out.slot_sched_expert_aware = slot_sched_expert_aware;
    out.pinned_sync = pinned_sync;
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
        if (src == ConfigSource::rule_load || src == ConfigSource::config_dir || src == ConfigSource::file) {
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
    emit_str("desktop-vram-guard", desktop_vram_guard_mode_name(desktop_vram_guard),
             desktop_vram_guard_mode_name(desktop_vram_guard), sources.desktop_vram_guard);
    emit_str("desktop-vram-headroom-tier", desktop_vram_headroom_tier,
             desktop_vram_headroom_tier, sources.desktop_vram_headroom_tier);
    emit_double("desktop-vram-max-pct", desktop_vram_max_pct, desktop_vram_max_pct, sources.desktop_vram_max_pct);
    emit_str("aos-cache", aos_cache, aos_cache, sources.aos_cache);
    emit_str("aos-verify", aos_verify, aos_verify, sources.aos_verify);
    emit_str("aos-cache-dir", aos_cache_dir, aos_cache_dir, sources.aos_cache_dir);
    emit_str("aos-pack-scope", aos_pack_scope, aos_pack_scope, sources.aos_pack_scope);
    emit_u64("aos-pack-min-free-bytes", aos_pack_min_free_bytes, aos_pack_min_free_bytes, sources.aos_pack_min_free_bytes);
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
    emit_bool("hetero-prefill-protect-decode-hot", hetero_prefill_protect_decode_hot,
              hetero_prefill_protect_decode_hot, sources.hetero_prefill_protect_decode_hot);
    emit_bool("hetero-uma-host-hs", hetero_uma_host_hs, hetero_uma_host_hs, sources.hetero_uma_host_hs);
    emit_str("hetero-resident-mode", hetero_resident_mode ? "auto" : "off",
             hetero_resident_mode ? "auto" : "off", sources.hetero_resident_mode);
    emit_u64("hetero-paged-floor-pct", hetero_paged_floor_pct, hetero_paged_floor_pct,
             sources.hetero_paged_floor_pct);
    emit_str("hetero-resident-routes", hetero_resident_routes ? "on" : "off",
             hetero_resident_routes ? "on" : "off", sources.hetero_resident_routes);
    emit_bool("hetero-adaptive-ubatch", hetero_adaptive_ubatch, hetero_adaptive_ubatch, sources.hetero_adaptive_ubatch);
    emit_u64("hetero-driver-reserve", hetero_driver_reserve, hetero_driver_reserve, sources.hetero_driver_reserve);
    emit_str("kv-offload-mode", kv_offload_mode_name(kv_offload_mode),
             kv_offload_mode_name(kv_offload_mode), sources.kv_offload_mode);
    emit_bool("kv-auto-exact", kv_auto_exact, kv_auto_exact, sources.kv_auto_exact);
    if (kv_ram_budget.has_value()) {
        emit_u64("kv-ram-budget", *kv_ram_budget, *kv_ram_budget, sources.kv_ram_budget);
    }
    emit_str("kv-disk-dir", kv_disk_dir, kv_disk_dir, sources.kv_disk_dir);
    emit_u64("kv-disk-budget", kv_disk_budget, kv_disk_budget, sources.kv_disk_budget);
    emit_u64("kv-disk-coalesce-mib", kv_disk_coalesce_mib, kv_disk_coalesce_mib, sources.kv_disk_coalesce_mib);
    emit_u64("kv-disk-min-tokens", kv_disk_min_tokens, kv_disk_min_tokens, sources.kv_disk_min_tokens);
    emit_bool("kv-disk-flush-on-exit", kv_disk_flush_on_exit, kv_disk_flush_on_exit, sources.kv_disk_flush_on_exit);
    emit_bool("kv-spill-direct-io", kv_spill_direct_io, kv_spill_direct_io, sources.kv_spill_direct_io);
    if (kv_b1_cpu_layers.has_value()) {
        emit_u64("kv-b1-cpu-layers", *kv_b1_cpu_layers, *kv_b1_cpu_layers, sources.kv_b1_cpu_layers);
    }
    emit_str("kv-b2-exec", kv_b2_exec_mode_name(kv_b2_exec_mode),
             kv_b2_exec_mode_name(kv_b2_exec_mode), sources.kv_b2_exec_mode);
    emit_u64("kv-b2-page-tokens", kv_b2_page_tokens, kv_b2_page_tokens, sources.kv_b2_page_tokens);
    emit_u64("kv-b2-bypass-tokens", kv_b2_bypass_tokens, kv_b2_bypass_tokens, sources.kv_b2_bypass_tokens);
    emit_bool("kv-b2-sparse", kv_b2_sparse, kv_b2_sparse, sources.kv_b2_sparse);
    emit_u64("kv-b2-topk-pages", kv_b2_topk_pages, kv_b2_topk_pages, sources.kv_b2_topk_pages);
    emit_u64("kv-b2-sink-pages", kv_b2_sink_pages, kv_b2_sink_pages, sources.kv_b2_sink_pages);
    emit_u64("kv-b2-recent-pages", kv_b2_recent_pages, kv_b2_recent_pages, sources.kv_b2_recent_pages);
    emit_str("kv-b3-cold-dtype", kv_b3_cold_dtype_name(kv_b3_cold_dtype),
             kv_b3_cold_dtype_name(kv_b3_cold_dtype), sources.kv_b3_cold_dtype);
    emit_u64("kv-b3-hot-pages", kv_b3_hot_pages, kv_b3_hot_pages, sources.kv_b3_hot_pages);
    emit_str("kv-b3-summary-dtype", kv_b3_summary_dtype_name(kv_b3_summary_dtype),
             kv_b3_summary_dtype_name(kv_b3_summary_dtype), sources.kv_b3_summary_dtype);
    emit_u64("kv-b3-warm-pages", kv_b3_warm_pages, kv_b3_warm_pages, sources.kv_b3_warm_pages);
    emit_bool("kv-b3-warm-lag1", kv_b3_warm_lag1, kv_b3_warm_lag1, sources.kv_b3_warm_lag1);
    emit_str("kv-b3-warm-dtype", kv_b3_warm_dtype_name(kv_b3_warm_dtype),
             kv_b3_warm_dtype_name(kv_b3_warm_dtype), sources.kv_b3_warm_dtype);
    emit_bool("kv-streaming", kv_streaming, kv_streaming, sources.kv_streaming);
    emit_str("kv-streaming-granularity", kv_streaming_granularity_name(kv_streaming_granularity),
             kv_streaming_granularity_name(kv_streaming_granularity), sources.kv_streaming_granularity);
    emit_u64("kv-streaming-cs-tokens", kv_streaming_cs_tokens, kv_streaming_cs_tokens, sources.kv_streaming_cs_tokens);
    emit_double("kv-streaming-cs-ratio", kv_streaming_cs_ratio, kv_streaming_cs_ratio, sources.kv_streaming_cs_ratio);
    emit_bool("stream-kv-profile", stream_kv_profile, stream_kv_profile, sources.stream_kv_profile);
    emit_str("kv-elastic-borrow", elastic_kv_borrow_mode_name(kv_elastic_borrow),
             elastic_kv_borrow_mode_name(kv_elastic_borrow), sources.kv_elastic_borrow);
    emit_u64("kv-elastic-floor-pct", kv_elastic_floor_pct, kv_elastic_floor_pct, sources.kv_elastic_floor_pct);
    emit_u64("kv-elastic-step-pct", kv_elastic_step_pct, kv_elastic_step_pct, sources.kv_elastic_step_pct);
    emit_u64("kv-elastic-headroom-pct", kv_elastic_headroom_pct, kv_elastic_headroom_pct, sources.kv_elastic_headroom_pct);
    emit_u64("kv-elastic-reclaim-hyst-pct", kv_elastic_reclaim_hyst_pct, kv_elastic_reclaim_hyst_pct, sources.kv_elastic_reclaim_hyst_pct);
    emit_u64("kv-elastic-reclaim-hold-ms", kv_elastic_reclaim_hold_ms, kv_elastic_reclaim_hold_ms, sources.kv_elastic_reclaim_hold_ms);
    emit_str("async-overlap", async_overlap_mode_name(async_overlap),
             async_overlap_mode_name(async_overlap), sources.async_overlap);
    emit_str("async-h2d", async_overlap_mode_name(async_h2d),
             async_overlap_mode_name(async_h2d), sources.async_h2d);
    emit_str("ppr-preset", ppr_preset_mode_name(ppr_preset),
             ppr_preset_mode_name(ppr_preset), sources.ppr_preset);
    emit_bool("l1l2-antipingpong", l1l2_antipingpong, l1l2_antipingpong, sources.l1l2_antipingpong);
    emit_str("spec-adaptive-d", spec_adaptive_d, spec_adaptive_d, sources.spec_adaptive_d);
    emit_str("spec-auto", spec_auto, spec_auto, sources.spec_auto);
    emit_str("spec-concurrency-gate", spec_concurrency_gate, spec_concurrency_gate, sources.spec_concurrency_gate);
    emit_str("mixed-batch-prefill-cap", mixed_batch_prefill_cap, mixed_batch_prefill_cap, sources.mixed_batch_prefill_cap);
    emit_str("slot-sched-expert-aware", slot_sched_expert_aware, slot_sched_expert_aware, sources.slot_sched_expert_aware);
    emit_bool("pinned-sync", pinned_sync, pinned_sync, sources.pinned_sync);
    out << '}';
}

ResolvedRuntimeConfig resolve_runtime_config(const RuntimeConfigLayers & layers,
                                             const AutoPresetContext & auto_ctx,
                                             bool resolve_io_backend) {
    reject_retired_runtime_env();

    ResolvedRuntimeConfig r;
    const RuntimeOptions & cli_opts = layers.cli;
    const RuntimeOptions & file_opts = layers.files.options;
    const RuntimeOptions & dir_opts = layers.config_dir.options;
    const RuntimeOptions & rule_opts = layers.rule_load.options;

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

    const std::unordered_map<std::string, std::string> empty_reasons;

    // 0. Resolve dual-entry mode (entry_mode / entry_pass) and explicit plan_base_token
    // before auto_opt / preset expansion so strict manual mode suppresses lower-tier soft defaults.
    // When layers.requested_config was already merged via the authoritative sequence-tracked
    // TOML/CLI pipeline, reuse its normalized entry resolution as the single source of truth so
    // same-tier multi-file overrides (e.g. File A entry_pass="entry.auto", File B entry_mode="manual")
    // stay 100% consistent with PlanSession.
    const std::optional<std::string> eff_cli_entry_mode =
        layers.cli_entry_mode.has_value() ? layers.cli_entry_mode : cli_opts.entry_mode;
    const std::optional<std::string> eff_cli_entry_pass =
        layers.cli_entry_pass.has_value() ? layers.cli_entry_pass : cli_opts.entry_pass;
    auto value_source_to_config_source = [](ValueSource vs) noexcept -> ConfigSource {
        switch (vs) {
            case ValueSource::Cli:               return ConfigSource::cli;
            case ValueSource::ConfigFile:        return ConfigSource::file;
            case ValueSource::ConfigDir:         return ConfigSource::config_dir;
            case ValueSource::RuleLoad:          return ConfigSource::rule_load;
            case ValueSource::Env:               return ConfigSource::env;
            case ValueSource::AutoOptLayer:
            case ValueSource::MetaPresetLayer:   return ConfigSource::auto_preset;
            case ValueSource::Default:
            case ValueSource::HotSwitchOperator: return ConfigSource::default_value;
        }
        return ConfigSource::default_value;
    };
    ConfigSource entry_mode_src = ConfigSource::default_value;
    if (layers.requested_config != nullptr) {
        const auto & rc = *layers.requested_config;
        r.entry_mode = entry_mode_name(rc.entry_mode);
        r.entry_pass = rc.entry_pass.empty()
            ? (rc.entry_mode == EntryMode::Manual ? std::string("entry.manual") : std::string("entry.auto"))
            : rc.entry_pass;
        if (rc.entry_mode_explicit || rc.entry_pass_explicit) {
            const ValueSource win_vs = rc.entry_mode_explicit ? rc.entry_mode_source : rc.entry_pass_source;
            entry_mode_src = value_source_to_config_source(win_vs);
            const std::string & win_file =
                !rc.entry_mode_source_file.empty() ? rc.entry_mode_source_file : rc.entry_pass_source_file;
            if (!win_file.empty()) {
                r.source_files["entry-mode"] = win_file;
                r.source_files["entry-pass"] = win_file;
            }
        }
        const bool rc_has_cli_entry =
            (rc.entry_mode_explicit && rc.entry_mode_source == ValueSource::Cli) ||
            (rc.entry_pass_explicit && rc.entry_pass_source == ValueSource::Cli);
        if (!rc_has_cli_entry) {
            if (eff_cli_entry_mode.has_value() && !eff_cli_entry_mode->empty()) {
                r.entry_mode = *eff_cli_entry_mode;
                r.entry_pass = (r.entry_mode == "manual") ? "entry.manual" : "entry.auto";
                entry_mode_src = ConfigSource::cli;
                r.source_files.erase("entry-mode");
                r.source_files.erase("entry-pass");
            }
            if (eff_cli_entry_pass.has_value() && !eff_cli_entry_pass->empty()) {
                r.entry_pass = *eff_cli_entry_pass;
                if (r.entry_pass == "entry.manual") {
                    r.entry_mode = "manual";
                } else if (r.entry_pass == "entry.auto") {
                    r.entry_mode = "auto";
                }
                entry_mode_src = ConfigSource::cli;
                r.source_files.erase("entry-mode");
                r.source_files.erase("entry-pass");
            }
        }
        r.plan_base_token = rc.meta_preset_base;
        if (!rc.meta_preset_source_file.empty()) {
            r.source_files["plan-base"] = rc.meta_preset_source_file;
        }
    } else {
        r.entry_mode = pick_layered_option("entry-mode", eff_cli_entry_mode,
                                           file_opts.entry_mode, layers.files,
                                           dir_opts.entry_mode, layers.config_dir,
                                           rule_opts.entry_mode, layers.rule_load,
                                           std::optional<std::string>{}, std::optional<std::string>{}, empty_reasons,
                                           std::string{"auto"}, entry_mode_src, r.source_files, r.reasons);
        ConfigSource entry_pass_src = ConfigSource::default_value;
        r.entry_pass = pick_layered_option("entry-pass", eff_cli_entry_pass,
                                           file_opts.entry_pass, layers.files,
                                           dir_opts.entry_pass, layers.config_dir,
                                           rule_opts.entry_pass, layers.rule_load,
                                           std::optional<std::string>{}, std::optional<std::string>{}, empty_reasons,
                                           std::string{}, entry_pass_src, r.source_files, r.reasons);
        if (!r.entry_pass.empty() && static_cast<int>(entry_pass_src) >= static_cast<int>(entry_mode_src)) {
            if (r.entry_pass == "entry.manual") {
                r.entry_mode = "manual";
                entry_mode_src = entry_pass_src;
            } else if (r.entry_pass == "entry.auto") {
                r.entry_mode = "auto";
                entry_mode_src = entry_pass_src;
            }
        } else if (static_cast<int>(entry_mode_src) > static_cast<int>(entry_pass_src)) {
            r.entry_pass = (r.entry_mode == "manual") ? "entry.manual" : "entry.auto";
        }
        if (r.entry_pass.empty()) {
            r.entry_pass = (r.entry_mode == "manual") ? "entry.manual" : "entry.auto";
        }
        ConfigSource plan_base_src = ConfigSource::default_value;
        r.plan_base_token = pick_layered_option("plan-base", cli_opts.plan_base_token,
                                                file_opts.plan_base_token, layers.files,
                                                dir_opts.plan_base_token, layers.config_dir,
                                                rule_opts.plan_base_token, layers.rule_load,
                                                std::optional<std::string>{}, std::optional<std::string>{}, empty_reasons,
                                                std::string{}, plan_base_src, r.source_files, r.reasons);
    }
    const bool strict_manual_mode = (r.entry_mode == "manual");

    // 1. Resolve master --auto-opt toggle first (default ON per v1.0 spec).
    std::optional<AutoOptMode> env_auto_opt;
    if (const char * v = nonempty_env("PPR_AUTO_OPT")) {
        env_auto_opt = parse_config_auto_opt("PPR_AUTO_OPT", v);
    }
    r.auto_opt = pick_layered_option("auto-opt", cli_opts.auto_opt,
                                     file_opts.auto_opt, layers.files,
                                     dir_opts.auto_opt, layers.config_dir,
                                     rule_opts.auto_opt, layers.rule_load,
                                     env_auto_opt, std::optional<AutoOptMode>{}, empty_reasons,
                                     AutoOptMode::on, r.sources.auto_opt, r.source_files, r.reasons);
    if (strict_manual_mode &&
        (r.sources.auto_opt == ConfigSource::default_value ||
         static_cast<int>(r.sources.auto_opt) < static_cast<int>(entry_mode_src))) {
        r.auto_opt = AutoOptMode::off;
        r.reasons["auto-opt"] = "suppressed_by_manual_entry_mode";
    }
    r.provenance.auto_opt = r.auto_opt;

    // 2. Build Type 2a auto-preset layer (only when !strict_manual_mode && auto_opt == on && auto_ctx.enabled).
    // Note: Type 2b safety guards (desktop_vram_guard) and Type 3 opt-in items are NEVER placed here.
    RuntimeOptions preset;
    std::unordered_map<std::string, std::string> preset_reasons;
    if (!strict_manual_mode && r.auto_opt == AutoOptMode::on && auto_ctx.enabled) {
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

    // 2b. Resolve high-level one-shot --ppr-preset (exact | balanced | throughput) and populate
    // the preset layer so strict precedence (CLI > --config > --config-dir > env > preset > default)
    // is uniformly preserved for every single underlying option.
    std::optional<PprPresetMode> env_ppr_preset;
    if (const char * v = nonempty_env("PPR_PRESET")) {
        env_ppr_preset = parse_config_ppr_preset("PPR_PRESET", v);
    }
    r.ppr_preset = pick_layered_option(
        "ppr-preset", cli_opts.ppr_preset,
        file_opts.ppr_preset, layers.files,
        dir_opts.ppr_preset, layers.config_dir,
        rule_opts.ppr_preset, layers.rule_load,
        env_ppr_preset, std::optional<PprPresetMode>{}, empty_reasons,
        PprPresetMode::none, r.sources.ppr_preset, r.source_files, r.reasons);
    if (strict_manual_mode &&
        (r.ppr_preset == PprPresetMode::balanced || r.ppr_preset == PprPresetMode::throughput) &&
        static_cast<int>(r.sources.ppr_preset) <= static_cast<int>(entry_mode_src)) {
        r.ppr_preset = PprPresetMode::none;
        r.reasons["ppr-preset"] = "suppressed_by_manual_entry_mode";
    }
    const bool vram_policy_excluded_in_request =
        layers.requested_config != nullptr &&
        std::find(layers.requested_config->explicit_disable_passes.begin(),
                  layers.requested_config->explicit_disable_passes.end(),
                  PassId::MoeVramPolicy) != layers.requested_config->explicit_disable_passes.end();

    if (r.ppr_preset == PprPresetMode::exact ||
        r.ppr_preset == PprPresetMode::balanced ||
        r.ppr_preset == PprPresetMode::throughput) {
        const std::string_view preset_name =
            (r.ppr_preset == PprPresetMode::exact)
                ? "exact"
                : ((r.ppr_preset == PprPresetMode::balanced) ? "balanced" : "throughput");
        for (const auto & e : preset_preference_table(preset_name)) {
            const std::string reason(e.reason);
            if (e.qualified_key == "pass.cap.joint_solver.kv_offload_mode") {
                preset.kv_offload_mode = parse_config_kv_offload_mode("ppr-preset", e.literal);
                preset_reasons["kv-offload-mode"] = reason;
            } else if (e.qualified_key == "pass.cap.joint_solver.kv_auto_exact") {
                preset.kv_auto_exact = (e.literal == "true");
                preset_reasons["kv-auto-exact"] = reason;
            } else if (e.qualified_key == "pass.kv.tiered_m3.sparse") {
                preset.kv_b2_sparse = (e.literal == "true");
                preset_reasons["kv-b2-sparse"] = reason;
            } else if (e.qualified_key == "pass.kv.elastic_tail.borrow") {
                preset.kv_elastic_borrow = (e.literal == "on")
                    ? ElasticKvBorrowMode::on
                    : ((e.literal == "auto") ? ElasticKvBorrowMode::auto_select
                                             : ElasticKvBorrowMode::off);
                preset_reasons["kv-elastic-borrow"] = reason;
            } else if (e.qualified_key == "pass.moe.cold_cpu.mode") {
                preset.hetero_cold_cpu = parse_config_hetero_cold_cpu("ppr-preset", e.literal);
                preset_reasons["hetero-cold-cpu"] = reason;
            } else if (e.qualified_key == "pass.moe.vram_policy.policy") {
                if (!vram_policy_excluded_in_request) {
                    preset.hetero_vram_policy = parse_config_hetero_vram_policy("ppr-preset", e.literal);
                    preset_reasons["hetero-vram-policy"] = reason;
                }
            } else if (e.qualified_key == "pass.moe.async_pipeline.overlap") {
                preset.async_overlap = parse_config_async_overlap_mode("ppr-preset", e.literal);
                preset_reasons["async-overlap"] = reason;
            } else if (e.qualified_key == "pass.moe.async_pipeline.h2d") {
                preset.async_h2d = parse_config_async_overlap_mode("ppr-preset", e.literal);
                preset_reasons["async-h2d"] = reason;
            } else if (e.qualified_key == "pass.moe.vram_policy.l1l2_antipingpong") {
                if (!vram_policy_excluded_in_request) {
                    preset.l1l2_antipingpong = (e.literal == "true");
                    preset_reasons["l1l2-antipingpong"] = reason;
                }
            } else if (e.qualified_key == "pass.spec.runtime_control.adaptive_d") {
                preset.spec_adaptive_d = std::string(e.literal);
                preset_reasons["spec-adaptive-d"] = reason;
            } else if (e.qualified_key == "pass.spec.auto_select.mode") {
                preset.spec_auto = std::string(e.literal);
                preset_reasons["spec-auto"] = reason;
            } else if (e.qualified_key == "pass.spec.runtime_control.concurrency_gate") {
                preset.spec_concurrency_gate = std::string(e.literal);
                preset_reasons["spec-concurrency-gate"] = reason;
            } else if (e.qualified_key == "pass.sched.slot_batching.mixed_prefill_cap") {
                preset.mixed_batch_prefill_cap = std::string(e.literal);
                preset_reasons["mixed-batch-prefill-cap"] = reason;
            } else if (e.qualified_key == "pass.sched.slot_batching.expert_aware") {
                preset.slot_sched_expert_aware = std::string(e.literal);
                preset_reasons["slot-sched-expert-aware"] = reason;
            } else if (e.qualified_key == "pass.moe.async_pipeline.pinned_sync") {
                preset.pinned_sync = (e.literal == "true");
                preset_reasons["pinned-sync"] = reason;
            }
        }
    } else if (r.plan_base_token == "auto" &&
               !strict_manual_mode &&
               r.auto_opt == AutoOptMode::on &&
               !vram_policy_excluded_in_request &&
               !preset.hetero_vram_policy.has_value()) {
        // Explicit bare "auto" delegates expert VRAM policy resolution to per-device slot residency
        // rather than collapsing to fixed LRU during pre-plan projection.
        preset.hetero_vram_policy = HeteroVramPolicy::auto_select;
        preset_reasons["hetero-vram-policy"] = "auto_preset: delegate per-device residency ratio";
    }
    if (vram_policy_excluded_in_request) {
        preset.hetero_vram_policy.reset();
        preset.l1l2_antipingpong.reset();
    }

    // 3. Backend / device / flash-attn
    std::optional<BackendPreference> env_backend;
    if (const char * v = nonempty_env("PPR_BACKEND")) {
        env_backend = parse_config_backend_preference("PPR_BACKEND", v, /*allow_auto=*/true);
    }
    r.backend = pick_layered_option("backend", cli_opts.backend,
                                    file_opts.backend, layers.files,
                                    dir_opts.backend, layers.config_dir,
                                    rule_opts.backend, layers.rule_load,
                                    env_backend, preset.backend, preset_reasons,
                                    BackendPreference::auto_select, r.sources.backend, r.source_files, r.reasons);

    std::optional<std::vector<int>> env_devices;
    if (const char * v = nonempty_env("PPR_DEVICE")) {
        env_devices = parse_config_device_list("PPR_DEVICE", v);
    }
    r.devices = pick_layered_option("device", cli_opts.devices,
                                    file_opts.devices, layers.files,
                                    dir_opts.devices, layers.config_dir,
                                    rule_opts.devices, layers.rule_load,
                                    env_devices, preset.devices, preset_reasons,
                                    std::vector<int>{}, r.sources.device, r.source_files, r.reasons);

    std::optional<std::vector<float>> env_tensor_split;
    if (const char * v = nonempty_env("PPR_TENSOR_SPLIT")) {
        env_tensor_split = parse_config_tensor_split("PPR_TENSOR_SPLIT", v);
    }
    r.tensor_split = pick_layered_option("tensor-split", cli_opts.tensor_split,
                                         file_opts.tensor_split, layers.files,
                                         dir_opts.tensor_split, layers.config_dir,
                                         rule_opts.tensor_split, layers.rule_load,
                                         env_tensor_split, std::optional<std::vector<float>>{}, empty_reasons,
                                         std::vector<float>{}, r.sources.tensor_split, r.source_files, r.reasons);

    if (cli_opts.n_gpu_layers.has_value()) {
        r.n_gpu_layers = cli_opts.n_gpu_layers;
        r.sources.n_gpu_layers = ConfigSource::cli;
    } else if (file_opts.n_gpu_layers.has_value()) {
        r.n_gpu_layers = file_opts.n_gpu_layers;
        r.sources.n_gpu_layers = ConfigSource::file;
        if (const auto * sf = lookup_source_file(layers.files, "n-gpu-layers")) {
            r.source_files["n-gpu-layers"] = *sf;
        }
    } else if (dir_opts.n_gpu_layers.has_value()) {
        r.n_gpu_layers = dir_opts.n_gpu_layers;
        r.sources.n_gpu_layers = ConfigSource::config_dir;
        if (const auto * sf = lookup_source_file(layers.config_dir, "n-gpu-layers")) {
            r.source_files["n-gpu-layers"] = *sf;
        }
    } else if (rule_opts.n_gpu_layers.has_value()) {
        r.n_gpu_layers = rule_opts.n_gpu_layers;
        r.sources.n_gpu_layers = ConfigSource::rule_load;
        if (const auto * sf = lookup_source_file(layers.rule_load, "n-gpu-layers")) {
            r.source_files["n-gpu-layers"] = *sf;
        }
    }

    std::optional<FlashAttnMode> env_fa;
    if (const char * v = nonempty_env("PPR_FLASH_ATTN")) {
        env_fa = parse_config_flash_attn_mode("PPR_FLASH_ATTN", v);
    }
    r.flash_attn = pick_layered_option("flash-attn", cli_opts.flash_attn,
                                       file_opts.flash_attn, layers.files,
                                       dir_opts.flash_attn, layers.config_dir,
                                       rule_opts.flash_attn, layers.rule_load,
                                       env_fa, preset.flash_attn, preset_reasons,
                                       FlashAttnMode::auto_select, r.sources.flash_attn, r.source_files, r.reasons);

    // 4. I/O engine & unbound O_DIRECT
    const std::optional<IoEngine> env_io_engine = nonempty_env("PPR_IO_ENGINE")
        ? std::optional<IoEngine>(parse_config_io_engine("PPR_IO_ENGINE", nonempty_env("PPR_IO_ENGINE")))
        : std::nullopt;
    r.io_engine_requested = pick_layered_option("io-engine", cli_opts.io_engine,
                                                file_opts.io_engine, layers.files,
                                                dir_opts.io_engine, layers.config_dir,
                                                rule_opts.io_engine, layers.rule_load,
                                                env_io_engine, preset.io_engine, preset_reasons,
                                                IoEngine::pread, r.sources.io_engine, r.source_files, r.reasons);

    r.io_uring_qd = pick_layered_option("io-uring-qd", cli_opts.io_uring_qd,
                                        file_opts.io_uring_qd, layers.files,
                                        dir_opts.io_uring_qd, layers.config_dir,
                                        rule_opts.io_uring_qd, layers.rule_load,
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
                                            rule_opts.io_uring_direct, layers.rule_load,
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
    const auto rule_direct_slots = filter_by_parent(
        rule_opts.io_uring_direct_slots,
        direct_slots_parent_off, direct_slots_parent_src, ConfigSource::rule_load);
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
        rule_direct_slots, layers.rule_load,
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
                                        rule_opts.cs_pretouch, layers.rule_load,
                                        env_bool("PPR_CS_PRETOUCH"), preset.cs_pretouch, preset_reasons,
                                        false, r.sources.cs_pretouch, r.source_files, r.reasons);

    r.expert_fadv_random = pick_layered_option("expert-fadv-random", cli_opts.expert_fadv_random,
                                               file_opts.expert_fadv_random, layers.files,
                                               dir_opts.expert_fadv_random, layers.config_dir,
                                               rule_opts.expert_fadv_random, layers.rule_load,
                                               env_bool("PPR_EXPERT_FADV_RANDOM"), preset.expert_fadv_random, preset_reasons,
                                               false, r.sources.expert_fadv_random, r.source_files, r.reasons);
    r.expert_fadv_dontneed = pick_layered_option("expert-fadv-dontneed", cli_opts.expert_fadv_dontneed,
                                                 file_opts.expert_fadv_dontneed, layers.files,
                                                 dir_opts.expert_fadv_dontneed, layers.config_dir,
                                                 rule_opts.expert_fadv_dontneed, layers.rule_load,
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
                                           rule_opts.nonexpert_pack, layers.rule_load,
                                           env_pack, std::optional<std::string>{}, empty_reasons,
                                           std::string{}, r.sources.nonexpert_pack, r.source_files, r.reasons);
    r.nonexpert_pack_madv_seq = pick_layered_option("nonexpert-pack-madv-seq", cli_opts.nonexpert_pack_madv_seq,
                                                    file_opts.nonexpert_pack_madv_seq, layers.files,
                                                    dir_opts.nonexpert_pack_madv_seq, layers.config_dir,
                                                    rule_opts.nonexpert_pack_madv_seq, layers.rule_load,
                                                    env_bool("PPR_NONEXPERT_PACK_MADV_SEQ"), std::optional<bool>{}, empty_reasons,
                                                    false, r.sources.nonexpert_pack_madv_seq, r.source_files, r.reasons);

    std::optional<PrefillCsRetain> env_retain;
    if (const char * v = nonempty_env("PPR_PREFILL_CS_RETAIN")) {
        env_retain = parse_config_prefill_cs_retain("PPR_PREFILL_CS_RETAIN", v);
    }
    r.prefill_cs_retain = pick_layered_option("prefill-cs-retain", cli_opts.prefill_cs_retain,
                                              file_opts.prefill_cs_retain, layers.files,
                                              dir_opts.prefill_cs_retain, layers.config_dir,
                                              rule_opts.prefill_cs_retain, layers.rule_load,
                                              env_retain, preset.prefill_cs_retain, preset_reasons,
                                              PrefillCsRetain::all, r.sources.prefill_cs_retain, r.source_files, r.reasons);
    r.prefill_double_buffer = pick_layered_option("prefill-double-buffer", cli_opts.prefill_double_buffer,
                                                  file_opts.prefill_double_buffer, layers.files,
                                                  dir_opts.prefill_double_buffer, layers.config_dir,
                                                  rule_opts.prefill_double_buffer, layers.rule_load,
                                                  env_bool("PPR_PREFILL_DOUBLE_BUFFER"), preset.prefill_double_buffer, preset_reasons,
                                                  false, r.sources.prefill_double_buffer, r.source_files, r.reasons);
    r.prefill_coalesce_read = pick_layered_option("prefill-coalesce-read", cli_opts.prefill_coalesce_read,
                                                  file_opts.prefill_coalesce_read, layers.files,
                                                  dir_opts.prefill_coalesce_read, layers.config_dir,
                                                  rule_opts.prefill_coalesce_read, layers.rule_load,
                                                  env_bool("PPR_PREFILL_COALESCE_READ"), preset.prefill_coalesce_read, preset_reasons,
                                                  false, r.sources.prefill_coalesce_read, r.source_files, r.reasons);
    r.group_identity_check = pick_layered_option("group-identity-check", cli_opts.group_identity_check,
                                                 file_opts.group_identity_check, layers.files,
                                                 dir_opts.group_identity_check, layers.config_dir,
                                                 rule_opts.group_identity_check, layers.rule_load,
                                                 env_bool("PPR_GROUP_IDENTITY_CHECK"), std::optional<bool>{}, empty_reasons,
                                                 false, r.sources.group_identity_check, r.source_files, r.reasons);

    r.p0_io_threads = pick_layered_option("p0-io-threads", cli_opts.p0_io_threads,
                                          file_opts.p0_io_threads, layers.files,
                                          dir_opts.p0_io_threads, layers.config_dir,
                                          rule_opts.p0_io_threads, layers.rule_load,
                                          env_size("PPR_P0_IO_THREADS", 1, 8), preset.p0_io_threads, preset_reasons,
                                          std::size_t{1}, r.sources.p0_io_threads, r.source_files, r.reasons);
    r.p0_max_rounds = pick_layered_option("p0-max-rounds", cli_opts.p0_max_rounds,
                                          file_opts.p0_max_rounds, layers.files,
                                          dir_opts.p0_max_rounds, layers.config_dir,
                                          rule_opts.p0_max_rounds, layers.rule_load,
                                          env_size("PPR_P0_MAX_ROUNDS", 1, 16), std::optional<std::size_t>{}, empty_reasons,
                                          std::size_t{1}, r.sources.p0_max_rounds, r.source_files, r.reasons);
    r.p0_coalesce_us = pick_layered_option("p0-coalesce-us", cli_opts.p0_coalesce_us,
                                           file_opts.p0_coalesce_us, layers.files,
                                           dir_opts.p0_coalesce_us, layers.config_dir,
                                           rule_opts.p0_coalesce_us, layers.rule_load,
                                           env_u64("PPR_P0_COALESCE_US", 0, 1000000), std::optional<std::uint64_t>{}, empty_reasons,
                                           std::uint64_t{0}, r.sources.p0_coalesce_us, r.source_files, r.reasons);
    r.p0_coalesce_min = pick_layered_option("p0-coalesce-min", cli_opts.p0_coalesce_min,
                                            file_opts.p0_coalesce_min, layers.files,
                                            dir_opts.p0_coalesce_min, layers.config_dir,
                                            rule_opts.p0_coalesce_min, layers.rule_load,
                                            env_size("PPR_P0_COALESCE_MIN", 0, 1024), std::optional<std::size_t>{}, empty_reasons,
                                            std::size_t{0}, r.sources.p0_coalesce_min, r.source_files, r.reasons);
    r.p0_tail_wait_us = pick_layered_option("p0-tail-wait-us", cli_opts.p0_tail_wait_us,
                                            file_opts.p0_tail_wait_us, layers.files,
                                            dir_opts.p0_tail_wait_us, layers.config_dir,
                                            rule_opts.p0_tail_wait_us, layers.rule_load,
                                            env_u64("PPR_P0_TAIL_WAIT_US", 0, 1000000), std::optional<std::uint64_t>{}, empty_reasons,
                                            std::uint64_t{0}, r.sources.p0_tail_wait_us, r.source_files, r.reasons);

    r.sched_d21 = pick_layered_option("sched-d21", cli_opts.sched_d21,
                                      file_opts.sched_d21, layers.files,
                                      dir_opts.sched_d21, layers.config_dir,
                                      rule_opts.sched_d21, layers.rule_load,
                                      env_bool("PPR_SCHED_D21"), std::optional<bool>{}, empty_reasons,
                                      false, r.sources.sched_d21, r.source_files, r.reasons);
    r.p0_pause_p2 = pick_layered_option("p0-pause-p2", cli_opts.p0_pause_p2,
                                        file_opts.p0_pause_p2, layers.files,
                                        dir_opts.p0_pause_p2, layers.config_dir,
                                        rule_opts.p0_pause_p2, layers.rule_load,
                                        env_bool("PPR_P0_PAUSE_P2"), std::optional<bool>{}, empty_reasons,
                                        false, r.sources.p0_pause_p2, r.source_files, r.reasons);
    r.p2_cancel_roles = pick_layered_option("p2-cancel-roles", cli_opts.p2_cancel_roles,
                                            file_opts.p2_cancel_roles, layers.files,
                                            dir_opts.p2_cancel_roles, layers.config_dir,
                                            rule_opts.p2_cancel_roles, layers.rule_load,
                                            env_bool("PPR_P2_CANCEL_ROLES"), std::optional<bool>{}, empty_reasons,
                                            false, r.sources.p2_cancel_roles, r.source_files, r.reasons);
    r.p2_role_ready = pick_layered_option("p2-role-ready", cli_opts.p2_role_ready,
                                          file_opts.p2_role_ready, layers.files,
                                          dir_opts.p2_role_ready, layers.config_dir,
                                          rule_opts.p2_role_ready, layers.rule_load,
                                          env_bool("PPR_P2_ROLE_READY"), std::optional<bool>{}, empty_reasons,
                                          false, r.sources.p2_role_ready, r.source_files, r.reasons);

    // SlotPool options with higher-source off suppressing strictly lower-source sub-options.
    const bool sp_cli_auto = cli_opts.slot_pool_auto && !cli_opts.slot_pool.enabled.has_value();
    const bool sp_file_auto = !cli_opts.slot_pool.enabled.has_value() && !sp_cli_auto &&
                              file_opts.slot_pool_auto && !file_opts.slot_pool.enabled.has_value();
    const bool sp_dir_auto = !cli_opts.slot_pool.enabled.has_value() && !sp_cli_auto &&
                             !file_opts.slot_pool.enabled.has_value() && !sp_file_auto &&
                             dir_opts.slot_pool_auto && !dir_opts.slot_pool.enabled.has_value();
    const bool sp_rule_auto = !cli_opts.slot_pool.enabled.has_value() && !sp_cli_auto &&
                              !file_opts.slot_pool.enabled.has_value() && !sp_file_auto &&
                              !dir_opts.slot_pool.enabled.has_value() && !sp_dir_auto &&
                              rule_opts.slot_pool_auto && !rule_opts.slot_pool.enabled.has_value();
    const bool sp_block_env = sp_cli_auto || sp_file_auto || sp_dir_auto || sp_rule_auto;
    const auto sp_file_opt = sp_cli_auto ? std::optional<bool>{} : file_opts.slot_pool.enabled;
    const auto sp_dir_opt = (sp_cli_auto || sp_file_auto) ? std::optional<bool>{} : dir_opts.slot_pool.enabled;
    const auto sp_rule_opt = (sp_cli_auto || sp_file_auto || sp_dir_auto) ? std::optional<bool>{} : rule_opts.slot_pool.enabled;
    r.slot_pool_enabled = pick_layered_option("slot-pool", cli_opts.slot_pool.enabled,
                                              sp_file_opt, layers.files,
                                              sp_dir_opt, layers.config_dir,
                                              sp_rule_opt, layers.rule_load,
                                              sp_block_env ? std::optional<bool>{} : env_bool("PPR_SLOT_POOL"),
                                              preset.slot_pool.enabled, preset_reasons,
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
        filter_by_parent(rule_opts.slot_pool.class_weights, sp_off, r.sources.slot_pool, ConfigSource::rule_load), layers.rule_load,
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
        filter_by_parent(rule_opts.slot_pool.stats_out, sp_off, r.sources.slot_pool, ConfigSource::rule_load), layers.rule_load,
        env_sp_stats, std::optional<std::string>{}, empty_reasons,
        std::string{}, r.sources.slot_pool_stats_out, r.source_files, r.reasons);
    if (!r.slot_pool_stats_out.empty() && !r.slot_pool_enabled) {
        if (r.sources.slot_pool_stats_out == ConfigSource::env) {
            throw Error(Failure::invalid_group, "PPR_SLOT_POOL_STATS_OUT requires PPR_SLOT_POOL=1");
        }
        throw Error(Failure::invalid_group, "slot-pool-stats-out requires slot-pool=1");
    }

    // Type 3 opt-in options (never auto-enabled)
    const bool pd_cli_auto = cli_opts.prefetch_direct_auto && !cli_opts.prefetch_direct.has_value();
    const bool pd_file_auto = !cli_opts.prefetch_direct.has_value() && !pd_cli_auto &&
                              file_opts.prefetch_direct_auto && !file_opts.prefetch_direct.has_value();
    const bool pd_dir_auto = !cli_opts.prefetch_direct.has_value() && !pd_cli_auto &&
                             !file_opts.prefetch_direct.has_value() && !pd_file_auto &&
                             dir_opts.prefetch_direct_auto && !dir_opts.prefetch_direct.has_value();
    const bool pd_rule_auto = !cli_opts.prefetch_direct.has_value() && !pd_cli_auto &&
                              !file_opts.prefetch_direct.has_value() && !pd_file_auto &&
                              !dir_opts.prefetch_direct.has_value() && !pd_dir_auto &&
                              rule_opts.prefetch_direct_auto && !rule_opts.prefetch_direct.has_value();
    const bool pd_block_env = pd_cli_auto || pd_file_auto || pd_dir_auto || pd_rule_auto;
    r.prefetch_direct = pick_layered_option("prefetch-direct", cli_opts.prefetch_direct,
                                            pd_cli_auto ? std::optional<bool>{} : file_opts.prefetch_direct, layers.files,
                                            (pd_cli_auto || pd_file_auto) ? std::optional<bool>{} : dir_opts.prefetch_direct, layers.config_dir,
                                            (pd_cli_auto || pd_file_auto || pd_dir_auto) ? std::optional<bool>{} : rule_opts.prefetch_direct, layers.rule_load,
                                            pd_block_env ? std::optional<bool>{} : env_bool("PPR_PREFETCH_DIRECT"),
                                            std::optional<bool>{}, empty_reasons,
                                            false, r.sources.prefetch_direct, r.source_files, r.reasons);

    // Type 2b independent safety guard: ALWAYS defaults to auto_detect even when --auto-opt off!
    std::optional<DesktopVramGuardMode> env_desktop_guard;
    if (const char * v = nonempty_env("PPR_DESKTOP_VRAM_GUARD")) {
        reject_config_placeholder("PPR_DESKTOP_VRAM_GUARD", v);
        env_desktop_guard = parse_desktop_vram_guard_mode(v);
    }
    r.desktop_vram_guard = pick_layered_option("desktop-vram-guard", cli_opts.desktop_vram_guard,
                                               file_opts.desktop_vram_guard, layers.files,
                                               dir_opts.desktop_vram_guard, layers.config_dir,
                                               rule_opts.desktop_vram_guard, layers.rule_load,
                                               env_desktop_guard, std::optional<DesktopVramGuardMode>{}, empty_reasons,
                                               DesktopVramGuardMode::auto_detect,
                                               r.sources.desktop_vram_guard, r.source_files, r.reasons);

    std::optional<std::string> env_desktop_headroom_tier;
    if (!cli_opts.desktop_vram_headroom_tier.has_value() &&
        !file_opts.desktop_vram_headroom_tier.has_value() &&
        !dir_opts.desktop_vram_headroom_tier.has_value() &&
        !rule_opts.desktop_vram_headroom_tier.has_value()) {
        if (const char * v = nonempty_env("PPR_DESKTOP_VRAM_HEADROOM_TIER")) {
            env_desktop_headroom_tier =
                parse_config_desktop_vram_headroom_tier("PPR_DESKTOP_VRAM_HEADROOM_TIER", v);
        }
    }
    r.desktop_vram_headroom_tier = pick_layered_option(
        "desktop-vram-headroom-tier", cli_opts.desktop_vram_headroom_tier,
        file_opts.desktop_vram_headroom_tier, layers.files,
        dir_opts.desktop_vram_headroom_tier, layers.config_dir,
        rule_opts.desktop_vram_headroom_tier, layers.rule_load,
        env_desktop_headroom_tier, std::optional<std::string>{}, empty_reasons,
        std::string{"auto"}, r.sources.desktop_vram_headroom_tier, r.source_files, r.reasons);

    std::optional<double> env_desktop_max_pct;
    if (!cli_opts.desktop_vram_max_pct.has_value() &&
        !file_opts.desktop_vram_max_pct.has_value() &&
        !dir_opts.desktop_vram_max_pct.has_value() &&
        !rule_opts.desktop_vram_max_pct.has_value()) {
        if (const char * v = nonempty_env("PPR_DESKTOP_VRAM_MAX_PCT")) {
            env_desktop_max_pct = parse_config_desktop_vram_max_pct("PPR_DESKTOP_VRAM_MAX_PCT", v);
        }
    }
    r.desktop_vram_max_pct = pick_layered_option("desktop-vram-max-pct", cli_opts.desktop_vram_max_pct,
                                                 file_opts.desktop_vram_max_pct, layers.files,
                                                 dir_opts.desktop_vram_max_pct, layers.config_dir,
                                                 rule_opts.desktop_vram_max_pct, layers.rule_load,
                                                 env_desktop_max_pct, std::optional<double>{}, empty_reasons,
                                                 0.0, r.sources.desktop_vram_max_pct, r.source_files, r.reasons);

    std::optional<std::string> env_aos_cache;
    if (!cli_opts.aos_cache.has_value() &&
        !file_opts.aos_cache.has_value() &&
        !dir_opts.aos_cache.has_value() &&
        !rule_opts.aos_cache.has_value()) {
        if (const char * v = nonempty_env("PPR_AOS_CACHE")) {
            env_aos_cache = parse_config_aos_cache("PPR_AOS_CACHE", v);
        }
    }
    r.aos_cache = pick_layered_option("aos-cache", cli_opts.aos_cache,
                                      file_opts.aos_cache, layers.files,
                                      dir_opts.aos_cache, layers.config_dir,
                                      rule_opts.aos_cache, layers.rule_load,
                                      env_aos_cache, std::optional<std::string>{}, empty_reasons,
                                      std::string{"auto"}, r.sources.aos_cache, r.source_files, r.reasons);

    std::optional<std::string> env_aos_verify;
    if (!cli_opts.aos_verify.has_value() &&
        !file_opts.aos_verify.has_value() &&
        !dir_opts.aos_verify.has_value() &&
        !rule_opts.aos_verify.has_value()) {
        if (const char * v = nonempty_env("PPR_AOS_VERIFY")) {
            env_aos_verify = parse_config_aos_verify("PPR_AOS_VERIFY", v);
        }
    }
    r.aos_verify = pick_layered_option("aos-verify", cli_opts.aos_verify,
                                       file_opts.aos_verify, layers.files,
                                       dir_opts.aos_verify, layers.config_dir,
                                       rule_opts.aos_verify, layers.rule_load,
                                       env_aos_verify, std::optional<std::string>{}, empty_reasons,
                                       std::string{"auto"}, r.sources.aos_verify, r.source_files, r.reasons);

    std::optional<std::string> env_aos_cache_dir;
    if (!cli_opts.aos_cache_dir.has_value() &&
        !file_opts.aos_cache_dir.has_value() &&
        !dir_opts.aos_cache_dir.has_value() &&
        !rule_opts.aos_cache_dir.has_value()) {
        if (const char * v = nonempty_env("PPR_AOS_CACHE_DIR")) {
            env_aos_cache_dir = std::string(trim_ascii(v));
        }
    }
    r.aos_cache_dir = pick_layered_option("aos-cache-dir", cli_opts.aos_cache_dir,
                                          file_opts.aos_cache_dir, layers.files,
                                          dir_opts.aos_cache_dir, layers.config_dir,
                                          rule_opts.aos_cache_dir, layers.rule_load,
                                          env_aos_cache_dir, std::optional<std::string>{}, empty_reasons,
                                          std::string{}, r.sources.aos_cache_dir, r.source_files, r.reasons);

    std::optional<std::string> env_aos_pack_scope;
    if (!cli_opts.aos_pack_scope.has_value() &&
        !file_opts.aos_pack_scope.has_value() &&
        !dir_opts.aos_pack_scope.has_value() &&
        !rule_opts.aos_pack_scope.has_value()) {
        if (const char * v = nonempty_env("PPR_AOS_PACK_SCOPE")) {
            env_aos_pack_scope = parse_config_aos_pack_scope("PPR_AOS_PACK_SCOPE", v);
        }
    }
    r.aos_pack_scope = pick_layered_option("aos-pack-scope", cli_opts.aos_pack_scope,
                                           file_opts.aos_pack_scope, layers.files,
                                           dir_opts.aos_pack_scope, layers.config_dir,
                                           rule_opts.aos_pack_scope, layers.rule_load,
                                           env_aos_pack_scope, std::optional<std::string>{}, empty_reasons,
                                           std::string{"all_moe"}, r.sources.aos_pack_scope, r.source_files, r.reasons);

    std::optional<std::uint64_t> env_aos_pack_min_free;
    if (!cli_opts.aos_pack_min_free_bytes.has_value() &&
        !file_opts.aos_pack_min_free_bytes.has_value() &&
        !dir_opts.aos_pack_min_free_bytes.has_value() &&
        !rule_opts.aos_pack_min_free_bytes.has_value()) {
        if (const char * v = nonempty_env("PPR_AOS_PACK_MIN_FREE_BYTES")) {
            env_aos_pack_min_free = parse_config_byte_size("PPR_AOS_PACK_MIN_FREE_BYTES", v, 0ULL, 4ULL << 40);
        }
    }
    r.aos_pack_min_free_bytes = pick_layered_option("aos-pack-min-free-bytes", cli_opts.aos_pack_min_free_bytes,
                                                    file_opts.aos_pack_min_free_bytes, layers.files,
                                                    dir_opts.aos_pack_min_free_bytes, layers.config_dir,
                                                    rule_opts.aos_pack_min_free_bytes, layers.rule_load,
                                                    env_aos_pack_min_free, std::optional<std::uint64_t>{}, empty_reasons,
                                                    std::uint64_t{2ULL << 30}, r.sources.aos_pack_min_free_bytes, r.source_files, r.reasons);

    // Consolidated Type C heterogeneous options
    r.hetero_io_threads = pick_layered_option("hetero-io-threads", cli_opts.hetero_io_threads,
                                              file_opts.hetero_io_threads, layers.files,
                                              dir_opts.hetero_io_threads, layers.config_dir,
                                              rule_opts.hetero_io_threads, layers.rule_load,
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
                                               rule_opts.hetero_vram_policy, layers.rule_load,
                                               env_vram_policy, preset.hetero_vram_policy, preset_reasons,
                                               HeteroVramPolicy::lru, r.sources.hetero_vram_policy, r.source_files, r.reasons);
    if (vram_policy_excluded_in_request) {
        r.hetero_vram_policy = HeteroVramPolicy::lru;
        r.sources.hetero_vram_policy = ConfigSource::cli;
        r.reasons["hetero-vram-policy"] = "excluded_fallback_base_lru";
    }

    std::optional<HeteroColdCpuMode> env_cold_cpu;
    if (const char * v = nonempty_env("PPR_HETERO_COLD_CPU")) {
        env_cold_cpu = parse_config_hetero_cold_cpu("PPR_HETERO_COLD_CPU", v);
    }
    r.hetero_cold_cpu = pick_layered_option("hetero-cold-cpu", cli_opts.hetero_cold_cpu,
                                            file_opts.hetero_cold_cpu, layers.files,
                                            dir_opts.hetero_cold_cpu, layers.config_dir,
                                            rule_opts.hetero_cold_cpu, layers.rule_load,
                                            env_cold_cpu, preset.hetero_cold_cpu, preset_reasons,
                                            HeteroColdCpuMode::off, r.sources.hetero_cold_cpu, r.source_files, r.reasons);

    std::optional<int> env_cold_threads;
    if (const auto v = env_u64("PPR_HETERO_COLD_THREADS", 0, 64)) {
        env_cold_threads = static_cast<int>(*v);
    }
    r.hetero_cold_threads = pick_layered_option("hetero-cold-threads", cli_opts.hetero_cold_threads,
                                                file_opts.hetero_cold_threads, layers.files,
                                                dir_opts.hetero_cold_threads, layers.config_dir,
                                                rule_opts.hetero_cold_threads, layers.rule_load,
                                                env_cold_threads, preset.hetero_cold_threads, preset_reasons,
                                                0, r.sources.hetero_cold_threads, r.source_files, r.reasons);

    std::optional<HeteroHsTieringMode> env_hs_tiering;
    if (const char * v = nonempty_env("PPR_HETERO_HS_TIERING")) {
        env_hs_tiering = parse_config_hetero_hs_tiering("PPR_HETERO_HS_TIERING", v);
    }
    r.hetero_hs_tiering = pick_layered_option("hetero-hs-tiering", cli_opts.hetero_hs_tiering,
                                              file_opts.hetero_hs_tiering, layers.files,
                                              dir_opts.hetero_hs_tiering, layers.config_dir,
                                              rule_opts.hetero_hs_tiering, layers.rule_load,
                                              env_hs_tiering, preset.hetero_hs_tiering, preset_reasons,
                                              HeteroHsTieringMode::off, r.sources.hetero_hs_tiering, r.source_files, r.reasons);

    // Deprecated legacy L+1 heuristic prefetch (retired after ablation).
    // Accept legacy CLI/env values without breaking existing configs, emit a clear migration notice
    // when enabled, and keep effective value false.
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
    const bool requested_hetero_prefetch = pick_layered_option(
        "hetero-prefetch", cli_opts.hetero_prefetch,
        file_opts.hetero_prefetch, layers.files,
        dir_opts.hetero_prefetch, layers.config_dir,
        rule_opts.hetero_prefetch, layers.rule_load,
        env_hetero_prefetch, std::optional<bool>{}, empty_reasons,
        false, r.sources.hetero_prefetch, r.source_files, r.reasons);
    if (requested_hetero_prefetch) {
        std::fprintf(stderr,
                     "[ppr-config] WARNING: --hetero-prefetch / PPR_HETERO_PREFETCH is deprecated and removed "
                     "in v0.6.1 (0%% hit rate on Qwen3-30B, 0%% net speedup on GLM-4.5-Air); ignoring. "
                     "For cold-path optimization, use PPRHOT01 (hotspot profile), PPR_HS_WARMER, and "
                     "PPR_COLD_NVME_ASYNC_PATH=auto.\n");
    }
    r.hetero_prefetch = false;

    r.hetero_max_promo_per_layer = pick_layered_option(
        "hetero-max-promo-per-layer", cli_opts.hetero_max_promo_per_layer,
        file_opts.hetero_max_promo_per_layer, layers.files,
        dir_opts.hetero_max_promo_per_layer, layers.config_dir,
        rule_opts.hetero_max_promo_per_layer, layers.rule_load,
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
        rule_opts.hetero_promo_hysteresis, layers.rule_load,
        env_promo_hyst, std::optional<std::uint16_t>{}, empty_reasons,
        std::uint16_t{2}, r.sources.hetero_promo_hysteresis, r.source_files, r.reasons);

    r.hetero_promo_grace = pick_layered_option(
        "hetero-promo-grace", cli_opts.hetero_promo_grace,
        file_opts.hetero_promo_grace, layers.files,
        dir_opts.hetero_promo_grace, layers.config_dir,
        rule_opts.hetero_promo_grace, layers.rule_load,
        env_u64("PPR_HETERO_PROMO_GRACE", 0, 100000), std::optional<std::uint64_t>{}, empty_reasons,
        std::uint64_t{2}, r.sources.hetero_promo_grace, r.source_files, r.reasons);

    r.hetero_evict_cooldown = pick_layered_option(
        "hetero-evict-cooldown", cli_opts.hetero_evict_cooldown,
        file_opts.hetero_evict_cooldown, layers.files,
        dir_opts.hetero_evict_cooldown, layers.config_dir,
        rule_opts.hetero_evict_cooldown, layers.rule_load,
        env_u64("PPR_HETERO_EVICT_COOLDOWN", 0, 100000), std::optional<std::uint64_t>{}, empty_reasons,
        std::uint64_t{4}, r.sources.hetero_evict_cooldown, r.source_files, r.reasons);

    std::optional<bool> env_prefill_protect;
    if (const char * v = nonempty_env("PPR_HETERO_PREFILL_PROTECT_DECODE_HOT")) {
        env_prefill_protect = parse_config_bool("PPR_HETERO_PREFILL_PROTECT_DECODE_HOT", v);
    }
    r.hetero_prefill_protect_decode_hot = pick_layered_option(
        "hetero-prefill-protect-decode-hot", cli_opts.hetero_prefill_protect_decode_hot,
        file_opts.hetero_prefill_protect_decode_hot, layers.files,
        dir_opts.hetero_prefill_protect_decode_hot, layers.config_dir,
        rule_opts.hetero_prefill_protect_decode_hot, layers.rule_load,
        env_prefill_protect, std::optional<bool>{}, empty_reasons,
        false, r.sources.hetero_prefill_protect_decode_hot, r.source_files, r.reasons);

    const bool uma_cli_auto = cli_opts.hetero_uma_host_hs_auto && !cli_opts.hetero_uma_host_hs.has_value();
    const bool uma_file_auto = !cli_opts.hetero_uma_host_hs.has_value() && !uma_cli_auto &&
                               file_opts.hetero_uma_host_hs_auto && !file_opts.hetero_uma_host_hs.has_value();
    const bool uma_dir_auto = !cli_opts.hetero_uma_host_hs.has_value() && !uma_cli_auto &&
                              !file_opts.hetero_uma_host_hs.has_value() && !uma_file_auto &&
                              dir_opts.hetero_uma_host_hs_auto && !dir_opts.hetero_uma_host_hs.has_value();
    const bool uma_rule_auto = !cli_opts.hetero_uma_host_hs.has_value() && !uma_cli_auto &&
                               !file_opts.hetero_uma_host_hs.has_value() && !uma_file_auto &&
                               !dir_opts.hetero_uma_host_hs.has_value() && !uma_dir_auto &&
                               rule_opts.hetero_uma_host_hs_auto && !rule_opts.hetero_uma_host_hs.has_value();
    const bool uma_block_env = uma_cli_auto || uma_file_auto || uma_dir_auto || uma_rule_auto;
    r.hetero_uma_host_hs = pick_layered_option(
        "hetero-uma-host-hs", cli_opts.hetero_uma_host_hs,
        uma_cli_auto ? std::optional<bool>{} : file_opts.hetero_uma_host_hs, layers.files,
        (uma_cli_auto || uma_file_auto) ? std::optional<bool>{} : dir_opts.hetero_uma_host_hs, layers.config_dir,
        (uma_cli_auto || uma_file_auto || uma_dir_auto) ? std::optional<bool>{} : rule_opts.hetero_uma_host_hs, layers.rule_load,
        uma_block_env ? std::optional<bool>{} : env_bool("PPR_HETERO_UMA_HOST_HS"),
        std::optional<bool>{}, empty_reasons,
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
        rule_opts.hetero_resident_mode, layers.rule_load,
        env_on_off("PPR_HETERO_RESIDENT_MODE", true), std::optional<bool>{}, empty_reasons,
        true, r.sources.hetero_resident_mode, r.source_files, r.reasons);
    r.hetero_paged_floor_pct = pick_layered_option(
        "hetero-paged-floor-pct", cli_opts.hetero_paged_floor_pct,
        file_opts.hetero_paged_floor_pct, layers.files,
        dir_opts.hetero_paged_floor_pct, layers.config_dir,
        rule_opts.hetero_paged_floor_pct, layers.rule_load,
        std::optional<std::uint32_t>{}, std::optional<std::uint32_t>{}, empty_reasons,
        static_cast<std::uint32_t>(0u), r.sources.hetero_paged_floor_pct, r.source_files, r.reasons);
    r.hetero_resident_routes = pick_layered_option(
        "hetero-resident-routes", cli_opts.hetero_resident_routes,
        file_opts.hetero_resident_routes, layers.files,
        dir_opts.hetero_resident_routes, layers.config_dir,
        rule_opts.hetero_resident_routes, layers.rule_load,
        env_on_off("PPR_HETERO_RESIDENT_ROUTES", false), std::optional<bool>{}, empty_reasons,
        true, r.sources.hetero_resident_routes, r.source_files, r.reasons);
    r.hetero_adaptive_ubatch = pick_layered_option(
        "hetero-adaptive-ubatch", cli_opts.hetero_adaptive_ubatch,
        file_opts.hetero_adaptive_ubatch, layers.files,
        dir_opts.hetero_adaptive_ubatch, layers.config_dir,
        rule_opts.hetero_adaptive_ubatch, layers.rule_load,
        env_on_off("PPR_HETERO_ADAPTIVE_UBATCH", false), std::optional<bool>{}, empty_reasons,
        true, r.sources.hetero_adaptive_ubatch, r.source_files, r.reasons);
    r.hetero_driver_reserve = pick_layered_option(
        "hetero-driver-reserve", cli_opts.hetero_driver_reserve,
        file_opts.hetero_driver_reserve, layers.files,
        dir_opts.hetero_driver_reserve, layers.config_dir,
        rule_opts.hetero_driver_reserve, layers.rule_load,
        env_u64("PPR_HETERO_DRIVER_RESERVE", 0, std::numeric_limits<std::uint64_t>::max()),
        std::optional<std::uint64_t>{}, empty_reasons,
        std::uint64_t{0}, r.sources.hetero_driver_reserve, r.source_files, r.reasons);

    // Single-source KV cache offload & spill configuration (consolidates PPR_KV_* env vars).
    std::optional<KvOffloadMode> env_kv_mode;
    if (const char * v = nonempty_env("PPR_KV_OFFLOAD_MODE")) {
        env_kv_mode = parse_config_kv_offload_mode("PPR_KV_OFFLOAD_MODE", v);
    }
    r.kv_offload_mode = pick_layered_option(
        "kv-offload-mode", cli_opts.kv_offload_mode,
        file_opts.kv_offload_mode, layers.files,
        dir_opts.kv_offload_mode, layers.config_dir,
        rule_opts.kv_offload_mode, layers.rule_load,
        env_kv_mode, preset.kv_offload_mode, preset_reasons,
        KvOffloadMode::tier_a, r.sources.kv_offload_mode, r.source_files, r.reasons);

    std::optional<bool> env_kv_auto_exact;
    if (const char * v = nonempty_env("PPR_KV_AUTO_EXACT")) {
        const std::string_view sv = trim_ascii(v);
        if (sv == "1" || equals_ci(sv, "on") || equals_ci(sv, "true") || equals_ci(sv, "yes")) {
            env_kv_auto_exact = true;
        } else if (sv == "0" || equals_ci(sv, "off") || equals_ci(sv, "false") || equals_ci(sv, "no")) {
            env_kv_auto_exact = false;
        } else {
            throw Error(Failure::invalid_group,
                        std::string("invalid PPR_KV_AUTO_EXACT='") + v + "' (expected 0|1|on|off|true|false)");
        }
    }
    r.kv_auto_exact = pick_layered_option(
        "kv-auto-exact", cli_opts.kv_auto_exact,
        file_opts.kv_auto_exact, layers.files,
        dir_opts.kv_auto_exact, layers.config_dir,
        rule_opts.kv_auto_exact, layers.rule_load,
        env_kv_auto_exact, preset.kv_auto_exact, preset_reasons,
        false, r.sources.kv_auto_exact, r.source_files, r.reasons);

    std::optional<std::uint64_t> env_kv_ram;
    if (const char * v = nonempty_env("PPR_KV_RAM_BUDGET")) {
        env_kv_ram = parse_config_byte_size("PPR_KV_RAM_BUDGET", v, 0, std::numeric_limits<std::uint64_t>::max());
    }
    if (cli_opts.kv_ram_budget.has_value()) {
        r.kv_ram_budget = cli_opts.kv_ram_budget;
        r.sources.kv_ram_budget = ConfigSource::cli;
    } else if (file_opts.kv_ram_budget.has_value()) {
        r.kv_ram_budget = file_opts.kv_ram_budget;
        r.sources.kv_ram_budget = ConfigSource::file;
        if (const auto * sf = lookup_source_file(layers.files, "kv-ram-budget")) {
            r.source_files["kv-ram-budget"] = *sf;
        }
    } else if (dir_opts.kv_ram_budget.has_value()) {
        r.kv_ram_budget = dir_opts.kv_ram_budget;
        r.sources.kv_ram_budget = ConfigSource::config_dir;
        if (const auto * sf = lookup_source_file(layers.config_dir, "kv-ram-budget")) {
            r.source_files["kv-ram-budget"] = *sf;
        }
    } else if (rule_opts.kv_ram_budget.has_value()) {
        r.kv_ram_budget = rule_opts.kv_ram_budget;
        r.sources.kv_ram_budget = ConfigSource::rule_load;
        if (const auto * sf = lookup_source_file(layers.rule_load, "kv-ram-budget")) {
            r.source_files["kv-ram-budget"] = *sf;
        }
    } else if (env_kv_ram.has_value()) {
        r.kv_ram_budget = env_kv_ram;
        r.sources.kv_ram_budget = ConfigSource::env;
    } else {
        r.kv_ram_budget = std::nullopt;
        r.sources.kv_ram_budget = ConfigSource::default_value;
    }

    std::optional<std::string> env_kv_disk_dir;
    if (const char * v = nonempty_env("PPR_KV_DISK_DIR")) {
        reject_config_placeholder("PPR_KV_DISK_DIR", v);
        env_kv_disk_dir = std::string(v);
    }
    r.kv_disk_dir = pick_layered_option(
        "kv-disk-dir", cli_opts.kv_disk_dir,
        file_opts.kv_disk_dir, layers.files,
        dir_opts.kv_disk_dir, layers.config_dir,
        rule_opts.kv_disk_dir, layers.rule_load,
        env_kv_disk_dir, std::optional<std::string>{}, empty_reasons,
        std::string{}, r.sources.kv_disk_dir, r.source_files, r.reasons);

    std::optional<std::uint64_t> env_kv_disk_budget;
    if (const char * v = nonempty_env("PPR_KV_DISK_BUDGET")) {
        env_kv_disk_budget = parse_config_byte_size("PPR_KV_DISK_BUDGET", v, kMinKvDiskBudgetBytes, 4ULL << 40);
    }
    r.kv_disk_budget = pick_layered_option(
        "kv-disk-budget", cli_opts.kv_disk_budget,
        file_opts.kv_disk_budget, layers.files,
        dir_opts.kv_disk_budget, layers.config_dir,
        rule_opts.kv_disk_budget, layers.rule_load,
        env_kv_disk_budget, std::optional<std::uint64_t>{}, empty_reasons,
        std::uint64_t{4ULL << 30}, r.sources.kv_disk_budget, r.source_files, r.reasons);

    r.kv_disk_coalesce_mib = pick_layered_option(
        "kv-disk-coalesce-mib", cli_opts.kv_disk_coalesce_mib,
        file_opts.kv_disk_coalesce_mib, layers.files,
        dir_opts.kv_disk_coalesce_mib, layers.config_dir,
        rule_opts.kv_disk_coalesce_mib, layers.rule_load,
        env_size("PPR_KV_DISK_COALESCE_MIB", 1, 4096), std::optional<std::size_t>{}, empty_reasons,
        std::size_t{64}, r.sources.kv_disk_coalesce_mib, r.source_files, r.reasons);

    r.kv_disk_min_tokens = pick_layered_option(
        "kv-disk-min-tokens", cli_opts.kv_disk_min_tokens,
        file_opts.kv_disk_min_tokens, layers.files,
        dir_opts.kv_disk_min_tokens, layers.config_dir,
        rule_opts.kv_disk_min_tokens, layers.rule_load,
        env_size("PPR_KV_DISK_MIN_TOKENS", 1, 1048576), std::optional<std::size_t>{}, empty_reasons,
        std::size_t{256}, r.sources.kv_disk_min_tokens, r.source_files, r.reasons);

    std::optional<bool> env_kv_flush_exit;
    if (const char * v = nonempty_env("PPR_KV_DISK_FLUSH_ON_EXIT")) {
        const std::string_view sv = trim_ascii(v);
        reject_config_placeholder("PPR_KV_DISK_FLUSH_ON_EXIT", sv);
        if (sv == "1" || equals_ci(sv, "on") || equals_ci(sv, "true") || equals_ci(sv, "yes")) {
            env_kv_flush_exit = true;
        } else if (sv == "0" || equals_ci(sv, "off") || equals_ci(sv, "false") || equals_ci(sv, "no")) {
            env_kv_flush_exit = false;
        } else {
            throw Error(Failure::invalid_group,
                        std::string("invalid PPR_KV_DISK_FLUSH_ON_EXIT='") + v + "'");
        }
    }
    r.kv_disk_flush_on_exit = pick_layered_option(
        "kv-disk-flush-on-exit", cli_opts.kv_disk_flush_on_exit,
        file_opts.kv_disk_flush_on_exit, layers.files,
        dir_opts.kv_disk_flush_on_exit, layers.config_dir,
        rule_opts.kv_disk_flush_on_exit, layers.rule_load,
        env_kv_flush_exit, std::optional<bool>{}, empty_reasons,
        false, r.sources.kv_disk_flush_on_exit, r.source_files, r.reasons);

    const bool dio_cli_auto = cli_opts.kv_spill_direct_io_auto && !cli_opts.kv_spill_direct_io.has_value();
    const bool dio_file_auto = !cli_opts.kv_spill_direct_io.has_value() && !dio_cli_auto &&
                               file_opts.kv_spill_direct_io_auto && !file_opts.kv_spill_direct_io.has_value();
    const bool dio_dir_auto = !cli_opts.kv_spill_direct_io.has_value() && !dio_cli_auto &&
                              !file_opts.kv_spill_direct_io.has_value() && !dio_file_auto &&
                              dir_opts.kv_spill_direct_io_auto && !dir_opts.kv_spill_direct_io.has_value();
    const bool dio_rule_auto = !cli_opts.kv_spill_direct_io.has_value() && !dio_cli_auto &&
                               !file_opts.kv_spill_direct_io.has_value() && !dio_file_auto &&
                               !dir_opts.kv_spill_direct_io.has_value() && !dio_dir_auto &&
                               rule_opts.kv_spill_direct_io_auto && !rule_opts.kv_spill_direct_io.has_value();
    const bool dio_block_env = dio_cli_auto || dio_file_auto || dio_dir_auto || dio_rule_auto;
    std::optional<bool> env_kv_spill_dio;
    if (!cli_opts.kv_spill_direct_io.has_value() &&
        !file_opts.kv_spill_direct_io.has_value() &&
        !dir_opts.kv_spill_direct_io.has_value() &&
        !rule_opts.kv_spill_direct_io.has_value() &&
        !dio_block_env) {
        if (const char * v = nonempty_env("PPR_KV_SPILL_DIRECT_IO")) {
            env_kv_spill_dio = parse_config_flex_bool("PPR_KV_SPILL_DIRECT_IO", v, /*allow_auto_true=*/true);
        }
    }
    r.kv_spill_direct_io = pick_layered_option(
        "kv-spill-direct-io", cli_opts.kv_spill_direct_io,
        dio_cli_auto ? std::optional<bool>{} : file_opts.kv_spill_direct_io, layers.files,
        (dio_cli_auto || dio_file_auto) ? std::optional<bool>{} : dir_opts.kv_spill_direct_io, layers.config_dir,
        (dio_cli_auto || dio_file_auto || dio_dir_auto) ? std::optional<bool>{} : rule_opts.kv_spill_direct_io, layers.rule_load,
        dio_block_env ? std::optional<bool>{} : env_kv_spill_dio, std::optional<bool>{}, empty_reasons,
        false, r.sources.kv_spill_direct_io, r.source_files, r.reasons);

    const bool b1_cli_auto = cli_opts.kv_b1_cpu_layers_auto && !cli_opts.kv_b1_cpu_layers.has_value();
    const bool b1_file_auto = !cli_opts.kv_b1_cpu_layers.has_value() && !b1_cli_auto &&
                              file_opts.kv_b1_cpu_layers_auto && !file_opts.kv_b1_cpu_layers.has_value();
    const bool b1_dir_auto = !cli_opts.kv_b1_cpu_layers.has_value() && !b1_cli_auto &&
                             !file_opts.kv_b1_cpu_layers.has_value() && !b1_file_auto &&
                             dir_opts.kv_b1_cpu_layers_auto && !dir_opts.kv_b1_cpu_layers.has_value();
    const bool b1_rule_auto = !cli_opts.kv_b1_cpu_layers.has_value() && !b1_cli_auto &&
                              !file_opts.kv_b1_cpu_layers.has_value() && !b1_file_auto &&
                              !dir_opts.kv_b1_cpu_layers.has_value() && !b1_dir_auto &&
                              rule_opts.kv_b1_cpu_layers_auto && !rule_opts.kv_b1_cpu_layers.has_value();
    std::optional<std::size_t> env_kv_b1_cpu_layers;
    if (!(b1_cli_auto || b1_file_auto || b1_dir_auto || b1_rule_auto)) {
        if (const char * v = nonempty_env("PPR_KV_B1_CPU_LAYERS")) {
            env_kv_b1_cpu_layers = static_cast<std::size_t>(parse_config_u64("PPR_KV_B1_CPU_LAYERS", v, 0, 4096));
        }
    }
    if (cli_opts.kv_b1_cpu_layers.has_value()) {
        r.kv_b1_cpu_layers = cli_opts.kv_b1_cpu_layers;
        r.sources.kv_b1_cpu_layers = ConfigSource::cli;
    } else if (!b1_cli_auto && file_opts.kv_b1_cpu_layers.has_value()) {
        r.kv_b1_cpu_layers = file_opts.kv_b1_cpu_layers;
        r.sources.kv_b1_cpu_layers = ConfigSource::file;
        if (const auto * sf = lookup_source_file(layers.files, "kv-b1-cpu-layers")) {
            r.source_files["kv-b1-cpu-layers"] = *sf;
        }
    } else if (!b1_cli_auto && !b1_file_auto && dir_opts.kv_b1_cpu_layers.has_value()) {
        r.kv_b1_cpu_layers = dir_opts.kv_b1_cpu_layers;
        r.sources.kv_b1_cpu_layers = ConfigSource::config_dir;
        if (const auto * sf = lookup_source_file(layers.config_dir, "kv-b1-cpu-layers")) {
            r.source_files["kv-b1-cpu-layers"] = *sf;
        }
    } else if (!b1_cli_auto && !b1_file_auto && !b1_dir_auto && rule_opts.kv_b1_cpu_layers.has_value()) {
        r.kv_b1_cpu_layers = rule_opts.kv_b1_cpu_layers;
        r.sources.kv_b1_cpu_layers = ConfigSource::rule_load;
        if (const auto * sf = lookup_source_file(layers.rule_load, "kv-b1-cpu-layers")) {
            r.source_files["kv-b1-cpu-layers"] = *sf;
        }
    } else if (env_kv_b1_cpu_layers.has_value()) {
        r.kv_b1_cpu_layers = env_kv_b1_cpu_layers;
        r.sources.kv_b1_cpu_layers = ConfigSource::env;
    }

    std::optional<KvB2ExecMode> env_kv_b2_exec;
    if (const char * v = nonempty_env("PPR_KV_B2_EXEC")) {
        env_kv_b2_exec = parse_config_kv_b2_exec_mode("PPR_KV_B2_EXEC", v);
    }
    r.kv_b2_exec_mode = pick_layered_option(
        "kv-b2-exec", cli_opts.kv_b2_exec_mode,
        file_opts.kv_b2_exec_mode, layers.files,
        dir_opts.kv_b2_exec_mode, layers.config_dir,
        rule_opts.kv_b2_exec_mode, layers.rule_load,
        env_kv_b2_exec, std::optional<KvB2ExecMode>{}, empty_reasons,
        KvB2ExecMode::auto_select, r.sources.kv_b2_exec_mode, r.source_files, r.reasons);

    std::optional<std::uint32_t> env_kv_b2_page_tokens;
    if (const char * v = nonempty_env("PPR_KV_B2_PAGE_TOKENS")) {
        const std::uint64_t pt = parse_config_u64("PPR_KV_B2_PAGE_TOKENS", v, 16, 256);
        if (pt != 16 && pt != 32 && pt != 64 && pt != 128 && pt != 256) {
            throw Error(Failure::invalid_group,
                        std::string("invalid PPR_KV_B2_PAGE_TOKENS='") + v + "' (expected 16|32|64|128|256)");
        }
        env_kv_b2_page_tokens = static_cast<std::uint32_t>(pt);
    }
    r.kv_b2_page_tokens = pick_layered_option(
        "kv-b2-page-tokens", cli_opts.kv_b2_page_tokens,
        file_opts.kv_b2_page_tokens, layers.files,
        dir_opts.kv_b2_page_tokens, layers.config_dir,
        rule_opts.kv_b2_page_tokens, layers.rule_load,
        env_kv_b2_page_tokens, std::optional<std::uint32_t>{}, empty_reasons,
        std::uint32_t{64}, r.sources.kv_b2_page_tokens, r.source_files, r.reasons);

    std::optional<std::size_t> env_kv_b2_bypass;
    if (const char * v = nonempty_env("PPR_KV_B2_BYPASS_TOKENS")) {
        const std::uint64_t parsed = parse_config_u64("PPR_KV_B2_BYPASS_TOKENS", v, 0, 262144);
        if (parsed != 0 && parsed < 128) {
            throw Error(Failure::invalid_group,
                        std::string("invalid PPR_KV_B2_BYPASS_TOKENS='") + v + "' (expected 0 or 128..262144)");
        }
        env_kv_b2_bypass = static_cast<std::size_t>(parsed);
    }
    r.kv_b2_bypass_tokens = pick_layered_option(
        "kv-b2-bypass-tokens", cli_opts.kv_b2_bypass_tokens,
        file_opts.kv_b2_bypass_tokens, layers.files,
        dir_opts.kv_b2_bypass_tokens, layers.config_dir,
        rule_opts.kv_b2_bypass_tokens, layers.rule_load,
        env_kv_b2_bypass, std::optional<std::size_t>{}, empty_reasons,
        std::size_t{0}, r.sources.kv_b2_bypass_tokens, r.source_files, r.reasons);

    std::optional<bool> env_kv_b2_sparse;
    if (const char * v = nonempty_env("PPR_KV_B2_SPARSE")) {
        const std::string_view sv = trim_ascii(v);
        if (sv == "1" || equals_ci(sv, "on") || equals_ci(sv, "true") || equals_ci(sv, "yes")) {
            env_kv_b2_sparse = true;
        } else if (sv == "0" || equals_ci(sv, "off") || equals_ci(sv, "false") || equals_ci(sv, "no")) {
            env_kv_b2_sparse = false;
        } else {
            throw Error(Failure::invalid_group,
                        std::string("invalid PPR_KV_B2_SPARSE='") + v + "' (expected 0|1|on|off|true|false)");
        }
    }
    r.kv_b2_sparse = pick_layered_option(
        "kv-b2-sparse", cli_opts.kv_b2_sparse,
        file_opts.kv_b2_sparse, layers.files,
        dir_opts.kv_b2_sparse, layers.config_dir,
        rule_opts.kv_b2_sparse, layers.rule_load,
        env_kv_b2_sparse, preset.kv_b2_sparse, preset_reasons,
        false, r.sources.kv_b2_sparse, r.source_files, r.reasons);

    std::optional<std::uint32_t> env_kv_b2_topk;
    if (const char * v = nonempty_env("PPR_KV_B2_TOPK_PAGES")) {
        env_kv_b2_topk = static_cast<std::uint32_t>(parse_config_u64("PPR_KV_B2_TOPK_PAGES", v, 1, 4096));
    }
    r.kv_b2_topk_pages = pick_layered_option(
        "kv-b2-topk-pages", cli_opts.kv_b2_topk_pages,
        file_opts.kv_b2_topk_pages, layers.files,
        dir_opts.kv_b2_topk_pages, layers.config_dir,
        rule_opts.kv_b2_topk_pages, layers.rule_load,
        env_kv_b2_topk, std::optional<std::uint32_t>{}, empty_reasons,
        std::uint32_t{32}, r.sources.kv_b2_topk_pages, r.source_files, r.reasons);

    std::optional<std::uint32_t> env_kv_b2_sink;
    if (const char * v = nonempty_env("PPR_KV_B2_SINK_PAGES")) {
        env_kv_b2_sink = static_cast<std::uint32_t>(parse_config_u64("PPR_KV_B2_SINK_PAGES", v, 0, 64));
    }
    r.kv_b2_sink_pages = pick_layered_option(
        "kv-b2-sink-pages", cli_opts.kv_b2_sink_pages,
        file_opts.kv_b2_sink_pages, layers.files,
        dir_opts.kv_b2_sink_pages, layers.config_dir,
        rule_opts.kv_b2_sink_pages, layers.rule_load,
        env_kv_b2_sink, std::optional<std::uint32_t>{}, empty_reasons,
        std::uint32_t{2}, r.sources.kv_b2_sink_pages, r.source_files, r.reasons);

    std::optional<std::uint32_t> env_kv_b2_recent;
    if (const char * v = nonempty_env("PPR_KV_B2_RECENT_PAGES")) {
        env_kv_b2_recent = static_cast<std::uint32_t>(parse_config_u64("PPR_KV_B2_RECENT_PAGES", v, 1, 256));
    }
    r.kv_b2_recent_pages = pick_layered_option(
        "kv-b2-recent-pages", cli_opts.kv_b2_recent_pages,
        file_opts.kv_b2_recent_pages, layers.files,
        dir_opts.kv_b2_recent_pages, layers.config_dir,
        rule_opts.kv_b2_recent_pages, layers.rule_load,
        env_kv_b2_recent, std::optional<std::uint32_t>{}, empty_reasons,
        std::uint32_t{4}, r.sources.kv_b2_recent_pages, r.source_files, r.reasons);

    std::optional<KvB3ColdDtype> env_kv_b3_cold_dtype;
    if (const char * v = nonempty_env("PPR_KV_B3_COLD_DTYPE")) {
        env_kv_b3_cold_dtype = parse_config_kv_b3_cold_dtype("PPR_KV_B3_COLD_DTYPE", v);
    }
    r.kv_b3_cold_dtype = pick_layered_option(
        "kv-b3-cold-dtype", cli_opts.kv_b3_cold_dtype,
        file_opts.kv_b3_cold_dtype, layers.files,
        dir_opts.kv_b3_cold_dtype, layers.config_dir,
        rule_opts.kv_b3_cold_dtype, layers.rule_load,
        env_kv_b3_cold_dtype, std::optional<KvB3ColdDtype>{}, empty_reasons,
        KvB3ColdDtype::off, r.sources.kv_b3_cold_dtype, r.source_files, r.reasons);

    const bool hp_cli_auto = cli_opts.kv_b3_hot_pages_auto && !cli_opts.kv_b3_hot_pages.has_value();
    const bool hp_file_auto = !cli_opts.kv_b3_hot_pages.has_value() && !hp_cli_auto &&
                              file_opts.kv_b3_hot_pages_auto && !file_opts.kv_b3_hot_pages.has_value();
    const bool hp_dir_auto = !cli_opts.kv_b3_hot_pages.has_value() && !hp_cli_auto &&
                             !file_opts.kv_b3_hot_pages.has_value() && !hp_file_auto &&
                             dir_opts.kv_b3_hot_pages_auto && !dir_opts.kv_b3_hot_pages.has_value();
    const bool hp_rule_auto = !cli_opts.kv_b3_hot_pages.has_value() && !hp_cli_auto &&
                              !file_opts.kv_b3_hot_pages.has_value() && !hp_file_auto &&
                              !dir_opts.kv_b3_hot_pages.has_value() && !hp_dir_auto &&
                              rule_opts.kv_b3_hot_pages_auto && !rule_opts.kv_b3_hot_pages.has_value();
    std::optional<std::uint32_t> env_kv_b3_hot_pages;
    if (!(hp_cli_auto || hp_file_auto || hp_dir_auto || hp_rule_auto)) {
        if (const char * v = nonempty_env("PPR_KV_B3_HOT_PAGES")) {
            env_kv_b3_hot_pages = static_cast<std::uint32_t>(parse_config_u64("PPR_KV_B3_HOT_PAGES", v, 0, 16384));
        }
    }
    r.kv_b3_hot_pages = pick_layered_option(
        "kv-b3-hot-pages", cli_opts.kv_b3_hot_pages,
        hp_cli_auto ? std::optional<std::uint32_t>{} : file_opts.kv_b3_hot_pages, layers.files,
        (hp_cli_auto || hp_file_auto) ? std::optional<std::uint32_t>{} : dir_opts.kv_b3_hot_pages, layers.config_dir,
        (hp_cli_auto || hp_file_auto || hp_dir_auto) ? std::optional<std::uint32_t>{} : rule_opts.kv_b3_hot_pages, layers.rule_load,
        env_kv_b3_hot_pages, std::optional<std::uint32_t>{}, empty_reasons,
        std::uint32_t{0}, r.sources.kv_b3_hot_pages, r.source_files, r.reasons);

    std::optional<KvB3SummaryDtype> env_kv_b3_summary_dtype;
    if (const char * v = nonempty_env("PPR_KV_B3_SUMMARY_DTYPE")) {
        env_kv_b3_summary_dtype = parse_config_kv_b3_summary_dtype("PPR_KV_B3_SUMMARY_DTYPE", v);
    }
    r.kv_b3_summary_dtype = pick_layered_option(
        "kv-b3-summary-dtype", cli_opts.kv_b3_summary_dtype,
        file_opts.kv_b3_summary_dtype, layers.files,
        dir_opts.kv_b3_summary_dtype, layers.config_dir,
        rule_opts.kv_b3_summary_dtype, layers.rule_load,
        env_kv_b3_summary_dtype, std::optional<KvB3SummaryDtype>{}, empty_reasons,
        KvB3SummaryDtype::f16, r.sources.kv_b3_summary_dtype, r.source_files, r.reasons);

    const bool wp_cli_auto = cli_opts.kv_b3_warm_pages_auto && !cli_opts.kv_b3_warm_pages.has_value();
    const bool wp_file_auto = !cli_opts.kv_b3_warm_pages.has_value() && !wp_cli_auto &&
                              file_opts.kv_b3_warm_pages_auto && !file_opts.kv_b3_warm_pages.has_value();
    const bool wp_dir_auto = !cli_opts.kv_b3_warm_pages.has_value() && !wp_cli_auto &&
                             !file_opts.kv_b3_warm_pages.has_value() && !wp_file_auto &&
                             dir_opts.kv_b3_warm_pages_auto && !dir_opts.kv_b3_warm_pages.has_value();
    const bool wp_rule_auto = !cli_opts.kv_b3_warm_pages.has_value() && !wp_cli_auto &&
                              !file_opts.kv_b3_warm_pages.has_value() && !wp_file_auto &&
                              !dir_opts.kv_b3_warm_pages.has_value() && !wp_dir_auto &&
                              rule_opts.kv_b3_warm_pages_auto && !rule_opts.kv_b3_warm_pages.has_value();
    std::optional<std::uint32_t> env_kv_b3_warm_pages;
    if (!(wp_cli_auto || wp_file_auto || wp_dir_auto || wp_rule_auto)) {
        if (const char * v = nonempty_env("PPR_KV_B3_WARM_PAGES")) {
            env_kv_b3_warm_pages = static_cast<std::uint32_t>(parse_config_u64("PPR_KV_B3_WARM_PAGES", v, 0, 1024));
        }
    }
    r.kv_b3_warm_pages = pick_layered_option(
        "kv-b3-warm-pages", cli_opts.kv_b3_warm_pages,
        wp_cli_auto ? std::optional<std::uint32_t>{} : file_opts.kv_b3_warm_pages, layers.files,
        (wp_cli_auto || wp_file_auto) ? std::optional<std::uint32_t>{} : dir_opts.kv_b3_warm_pages, layers.config_dir,
        (wp_cli_auto || wp_file_auto || wp_dir_auto) ? std::optional<std::uint32_t>{} : rule_opts.kv_b3_warm_pages, layers.rule_load,
        env_kv_b3_warm_pages, std::optional<std::uint32_t>{}, empty_reasons,
        std::uint32_t{0}, r.sources.kv_b3_warm_pages, r.source_files, r.reasons);

    std::optional<bool> env_kv_b3_warm_lag1;
    if (const char * v = nonempty_env("PPR_KV_B3_WARM_LAG1")) {
        const std::string_view sv = trim_ascii(v);
        reject_config_placeholder("PPR_KV_B3_WARM_LAG1", sv);
        if (sv == "1" || equals_ci(sv, "on") || equals_ci(sv, "true") || equals_ci(sv, "yes")) {
            env_kv_b3_warm_lag1 = true;
        } else if (sv == "0" || equals_ci(sv, "off") || equals_ci(sv, "false") || equals_ci(sv, "no")) {
            env_kv_b3_warm_lag1 = false;
        } else {
            throw Error(Failure::invalid_group,
                        std::string("invalid PPR_KV_B3_WARM_LAG1='") + v + "' (expected 0|1|on|off|true|false)");
        }
    }
    r.kv_b3_warm_lag1 = pick_layered_option(
        "kv-b3-warm-lag1", cli_opts.kv_b3_warm_lag1,
        file_opts.kv_b3_warm_lag1, layers.files,
        dir_opts.kv_b3_warm_lag1, layers.config_dir,
        rule_opts.kv_b3_warm_lag1, layers.rule_load,
        env_kv_b3_warm_lag1, std::optional<bool>{}, empty_reasons,
        false, r.sources.kv_b3_warm_lag1, r.source_files, r.reasons);

    std::optional<KvB3WarmDtype> env_kv_b3_warm_dtype;
    if (!cli_opts.kv_b3_warm_dtype.has_value() &&
        !file_opts.kv_b3_warm_dtype.has_value() &&
        !dir_opts.kv_b3_warm_dtype.has_value() &&
        !rule_opts.kv_b3_warm_dtype.has_value()) {
        if (const char * v = nonempty_env("PPR_KV_B3_WARM_DTYPE")) {
            env_kv_b3_warm_dtype = parse_config_kv_b3_warm_dtype("PPR_KV_B3_WARM_DTYPE", v);
        }
    }
    r.kv_b3_warm_dtype = pick_layered_option(
        "kv-b3-warm-dtype", cli_opts.kv_b3_warm_dtype,
        file_opts.kv_b3_warm_dtype, layers.files,
        dir_opts.kv_b3_warm_dtype, layers.config_dir,
        rule_opts.kv_b3_warm_dtype, layers.rule_load,
        env_kv_b3_warm_dtype, std::optional<KvB3WarmDtype>{}, empty_reasons,
        KvB3WarmDtype::auto_select, r.sources.kv_b3_warm_dtype, r.source_files, r.reasons);

    // Higher-precedence explicit non-paged kv-offload-mode (off/tier_a/b1_hybrid) suppresses
    // lower-precedence tiered/cold/sparse/warm KV parameters consistently with planner resolution.
    if (r.kv_offload_mode == KvOffloadMode::tier_a ||
        r.kv_offload_mode == KvOffloadMode::off ||
        r.kv_offload_mode == KvOffloadMode::b1_hybrid) {
        const int km_rank = static_cast<int>(r.sources.kv_offload_mode);
        if (r.kv_b3_cold_dtype != KvB3ColdDtype::off &&
            km_rank > static_cast<int>(r.sources.kv_b3_cold_dtype)) {
            r.kv_b3_cold_dtype = KvB3ColdDtype::off;
            r.reasons["kv-b3-cold-dtype"] = "suppressed_by_higher_precedence_kv_offload_mode";
        }
        if (r.kv_b2_sparse &&
            km_rank > static_cast<int>(r.sources.kv_b2_sparse)) {
            r.kv_b2_sparse = false;
            r.reasons["kv-b2-sparse"] = "suppressed_by_higher_precedence_kv_offload_mode";
        }
        if (r.kv_b3_warm_pages != 0u &&
            km_rank > static_cast<int>(r.sources.kv_b3_warm_pages)) {
            r.kv_b3_warm_pages = 0u;
            r.reasons["kv-b3-warm-pages"] = "suppressed_by_higher_precedence_kv_offload_mode";
        }
    }

    const bool kv_mode_suppresses_env_streaming =
        (r.kv_offload_mode != KvOffloadMode::auto_select) &&
        (static_cast<int>(r.sources.kv_offload_mode) > static_cast<int>(ConfigSource::env));
    const bool kst_cli_auto = cli_opts.kv_streaming_auto && !cli_opts.kv_streaming.has_value();
    const bool kst_file_auto = !cli_opts.kv_streaming.has_value() && !kst_cli_auto &&
                               file_opts.kv_streaming_auto && !file_opts.kv_streaming.has_value();
    const bool kst_dir_auto = !cli_opts.kv_streaming.has_value() && !kst_cli_auto &&
                              !file_opts.kv_streaming.has_value() && !kst_file_auto &&
                              dir_opts.kv_streaming_auto && !dir_opts.kv_streaming.has_value();
    const bool kst_rule_auto = !cli_opts.kv_streaming.has_value() && !kst_cli_auto &&
                               !file_opts.kv_streaming.has_value() && !kst_file_auto &&
                               !dir_opts.kv_streaming.has_value() && !kst_dir_auto &&
                               rule_opts.kv_streaming_auto && !rule_opts.kv_streaming.has_value();
    const bool kst_block_env = kst_cli_auto || kst_file_auto || kst_dir_auto || kst_rule_auto;
    std::optional<bool> env_kv_streaming;
    if (!cli_opts.kv_streaming.has_value() &&
        !file_opts.kv_streaming.has_value() &&
        !dir_opts.kv_streaming.has_value() &&
        !rule_opts.kv_streaming.has_value() &&
        !kst_block_env &&
        !kv_mode_suppresses_env_streaming) {
        if (const char * v = nonempty_env("PPR_KV_STREAMING")) {
            env_kv_streaming = parse_config_flex_bool("PPR_KV_STREAMING", v, /*allow_auto_true=*/true);
        }
    }
    r.kv_streaming = pick_layered_option(
        "kv-streaming", cli_opts.kv_streaming,
        kst_cli_auto ? std::optional<bool>{} : file_opts.kv_streaming, layers.files,
        (kst_cli_auto || kst_file_auto) ? std::optional<bool>{} : dir_opts.kv_streaming, layers.config_dir,
        (kst_cli_auto || kst_file_auto || kst_dir_auto) ? std::optional<bool>{} : rule_opts.kv_streaming, layers.rule_load,
        kst_block_env ? std::optional<bool>{} : env_kv_streaming, std::optional<bool>{}, empty_reasons,
        false, r.sources.kv_streaming, r.source_files, r.reasons);
    // Do not allow lower-precedence env/rule/dir/file kv-streaming=1 to silently override ANY
    // strictly higher-precedence explicit --kv-offload-mode (off/tier_a/b1_hybrid/b2_paged).
    if (r.kv_streaming &&
        r.kv_offload_mode != KvOffloadMode::auto_select &&
        static_cast<int>(r.sources.kv_offload_mode) > static_cast<int>(r.sources.kv_streaming)) {
        r.kv_streaming = false;
        r.reasons["kv-streaming"] = "suppressed_by_higher_precedence_kv_offload_mode";
    } else if (kv_mode_suppresses_env_streaming && !r.kv_streaming &&
               !cli_opts.kv_streaming.has_value() && !file_opts.kv_streaming.has_value() &&
               !dir_opts.kv_streaming.has_value() && !rule_opts.kv_streaming.has_value() &&
               nonempty_env("PPR_KV_STREAMING") != nullptr) {
        r.reasons["kv-streaming"] = "suppressed_by_higher_precedence_kv_offload_mode";
    }

    std::optional<KvStreamingGranularity> env_kv_stream_gran;
    if (!cli_opts.kv_streaming_granularity.has_value() &&
        !file_opts.kv_streaming_granularity.has_value() &&
        !dir_opts.kv_streaming_granularity.has_value() &&
        !rule_opts.kv_streaming_granularity.has_value()) {
        if (const char * v = nonempty_env("PPR_KV_STREAMING_GRANULARITY")) {
            env_kv_stream_gran = parse_config_kv_streaming_granularity("PPR_KV_STREAMING_GRANULARITY", v);
        }
    }
    r.kv_streaming_granularity = pick_layered_option(
        "kv-streaming-granularity", cli_opts.kv_streaming_granularity,
        file_opts.kv_streaming_granularity, layers.files,
        dir_opts.kv_streaming_granularity, layers.config_dir,
        rule_opts.kv_streaming_granularity, layers.rule_load,
        env_kv_stream_gran, std::optional<KvStreamingGranularity>{}, empty_reasons,
        KvStreamingGranularity::low, r.sources.kv_streaming_granularity, r.source_files, r.reasons);

    const bool cst_cli_auto = cli_opts.kv_streaming_cs_tokens_auto && !cli_opts.kv_streaming_cs_tokens.has_value();
    const bool cst_file_auto = !cli_opts.kv_streaming_cs_tokens.has_value() && !cst_cli_auto &&
                               file_opts.kv_streaming_cs_tokens_auto && !file_opts.kv_streaming_cs_tokens.has_value();
    const bool cst_dir_auto = !cli_opts.kv_streaming_cs_tokens.has_value() && !cst_cli_auto &&
                              !file_opts.kv_streaming_cs_tokens.has_value() && !cst_file_auto &&
                              dir_opts.kv_streaming_cs_tokens_auto && !dir_opts.kv_streaming_cs_tokens.has_value();
    const bool cst_rule_auto = !cli_opts.kv_streaming_cs_tokens.has_value() && !cst_cli_auto &&
                               !file_opts.kv_streaming_cs_tokens.has_value() && !cst_file_auto &&
                               !dir_opts.kv_streaming_cs_tokens.has_value() && !cst_dir_auto &&
                               rule_opts.kv_streaming_cs_tokens_auto && !rule_opts.kv_streaming_cs_tokens.has_value();
    std::optional<std::uint32_t> env_kv_stream_cs_tokens;
    if (!cli_opts.kv_streaming_cs_tokens.has_value() &&
        !file_opts.kv_streaming_cs_tokens.has_value() &&
        !dir_opts.kv_streaming_cs_tokens.has_value() &&
        !rule_opts.kv_streaming_cs_tokens.has_value() &&
        !(cst_cli_auto || cst_file_auto || cst_dir_auto || cst_rule_auto)) {
        if (const char * v = nonempty_env("PPR_KV_STREAMING_CS_TOKENS")) {
            env_kv_stream_cs_tokens = static_cast<std::uint32_t>(
                parse_config_u64("PPR_KV_STREAMING_CS_TOKENS", v, 0, UINT32_MAX));
        }
    }
    r.kv_streaming_cs_tokens = pick_layered_option(
        "kv-streaming-cs-tokens", cli_opts.kv_streaming_cs_tokens,
        cst_cli_auto ? std::optional<std::uint32_t>{} : file_opts.kv_streaming_cs_tokens, layers.files,
        (cst_cli_auto || cst_file_auto) ? std::optional<std::uint32_t>{} : dir_opts.kv_streaming_cs_tokens, layers.config_dir,
        (cst_cli_auto || cst_file_auto || cst_dir_auto) ? std::optional<std::uint32_t>{} : rule_opts.kv_streaming_cs_tokens, layers.rule_load,
        env_kv_stream_cs_tokens, std::optional<std::uint32_t>{}, empty_reasons,
        std::uint32_t{32768}, r.sources.kv_streaming_cs_tokens, r.source_files, r.reasons);

    std::optional<double> env_kv_stream_cs_ratio;
    if (!cli_opts.kv_streaming_cs_ratio.has_value() &&
        !file_opts.kv_streaming_cs_ratio.has_value() &&
        !dir_opts.kv_streaming_cs_ratio.has_value() &&
        !rule_opts.kv_streaming_cs_ratio.has_value()) {
        if (const char * v = nonempty_env("PPR_KV_STREAMING_CS_RATIO")) {
            const double rv = parse_config_double("PPR_KV_STREAMING_CS_RATIO", v, 0.0, 1.0);
            if (!(rv > 0.0 && rv <= 1.0)) {
                throw Error(Failure::invalid_group,
                            std::string("invalid PPR_KV_STREAMING_CS_RATIO='") + v + "' (expected (0.0, 1.0])");
            }
            env_kv_stream_cs_ratio = rv;
        }
    }
    r.kv_streaming_cs_ratio = pick_layered_option(
        "kv-streaming-cs-ratio", cli_opts.kv_streaming_cs_ratio,
        file_opts.kv_streaming_cs_ratio, layers.files,
        dir_opts.kv_streaming_cs_ratio, layers.config_dir,
        rule_opts.kv_streaming_cs_ratio, layers.rule_load,
        env_kv_stream_cs_ratio, std::optional<double>{}, empty_reasons,
        0.0, r.sources.kv_streaming_cs_ratio, r.source_files, r.reasons);

    std::optional<bool> env_stream_kv_profile;
    if (!cli_opts.stream_kv_profile.has_value() &&
        !file_opts.stream_kv_profile.has_value() &&
        !dir_opts.stream_kv_profile.has_value() &&
        !rule_opts.stream_kv_profile.has_value()) {
        if (const char * v = nonempty_env("PPR_STREAM_KV_PROFILE")) {
            env_stream_kv_profile = parse_config_flex_bool("PPR_STREAM_KV_PROFILE", v);
        }
    }
    r.stream_kv_profile = pick_layered_option(
        "stream-kv-profile", cli_opts.stream_kv_profile,
        file_opts.stream_kv_profile, layers.files,
        dir_opts.stream_kv_profile, layers.config_dir,
        rule_opts.stream_kv_profile, layers.rule_load,
        env_stream_kv_profile, std::optional<bool>{}, empty_reasons,
        false, r.sources.stream_kv_profile, r.source_files, r.reasons);

    std::optional<ElasticKvBorrowMode> env_kv_elastic_borrow;
    if (const char * v = nonempty_env("PPR_KV_ELASTIC_BORROW")) {
        const std::string_view sv = trim_ascii(v);
        reject_config_placeholder("PPR_KV_ELASTIC_BORROW", sv);
        if (equals_ci(sv, "off") || sv == "0" || equals_ci(sv, "false")) {
            env_kv_elastic_borrow = ElasticKvBorrowMode::off;
        } else if (equals_ci(sv, "auto")) {
            env_kv_elastic_borrow = ElasticKvBorrowMode::auto_select;
        } else if (equals_ci(sv, "on") || sv == "1" || equals_ci(sv, "true")) {
            env_kv_elastic_borrow = ElasticKvBorrowMode::on;
        } else {
            throw Error(Failure::invalid_group,
                        std::string("invalid PPR_KV_ELASTIC_BORROW='") + v + "' (expected off|auto|on)");
        }
    }
    r.kv_elastic_borrow = pick_layered_option(
        "kv-elastic-borrow", cli_opts.kv_elastic_borrow,
        file_opts.kv_elastic_borrow, layers.files,
        dir_opts.kv_elastic_borrow, layers.config_dir,
        rule_opts.kv_elastic_borrow, layers.rule_load,
        env_kv_elastic_borrow, preset.kv_elastic_borrow, preset_reasons,
        ElasticKvBorrowMode::off, r.sources.kv_elastic_borrow, r.source_files, r.reasons);

    std::optional<std::uint32_t> env_kv_elastic_floor_pct;
    if (const char * v = nonempty_env("PPR_KV_ELASTIC_FLOOR_PCT")) {
        env_kv_elastic_floor_pct = static_cast<std::uint32_t>(parse_config_u64("PPR_KV_ELASTIC_FLOOR_PCT", v, 5, 95));
    }
    r.kv_elastic_floor_pct = pick_layered_option(
        "kv-elastic-floor-pct", cli_opts.kv_elastic_floor_pct,
        file_opts.kv_elastic_floor_pct, layers.files,
        dir_opts.kv_elastic_floor_pct, layers.config_dir,
        rule_opts.kv_elastic_floor_pct, layers.rule_load,
        env_kv_elastic_floor_pct, std::optional<std::uint32_t>{}, empty_reasons,
        std::uint32_t{20}, r.sources.kv_elastic_floor_pct, r.source_files, r.reasons);

    std::optional<std::uint32_t> env_kv_elastic_step_pct;
    if (const char * v = nonempty_env("PPR_KV_ELASTIC_STEP_PCT")) {
        env_kv_elastic_step_pct = static_cast<std::uint32_t>(parse_config_u64("PPR_KV_ELASTIC_STEP_PCT", v, 1, 50));
    }
    r.kv_elastic_step_pct = pick_layered_option(
        "kv-elastic-step-pct", cli_opts.kv_elastic_step_pct,
        file_opts.kv_elastic_step_pct, layers.files,
        dir_opts.kv_elastic_step_pct, layers.config_dir,
        rule_opts.kv_elastic_step_pct, layers.rule_load,
        env_kv_elastic_step_pct, std::optional<std::uint32_t>{}, empty_reasons,
        std::uint32_t{5}, r.sources.kv_elastic_step_pct, r.source_files, r.reasons);

    std::optional<std::uint32_t> env_kv_elastic_headroom_pct;
    if (const char * v = nonempty_env("PPR_KV_ELASTIC_HEADROOM_PCT")) {
        env_kv_elastic_headroom_pct = static_cast<std::uint32_t>(parse_config_u64("PPR_KV_ELASTIC_HEADROOM_PCT", v, 0, 50));
    }
    r.kv_elastic_headroom_pct = pick_layered_option(
        "kv-elastic-headroom-pct", cli_opts.kv_elastic_headroom_pct,
        file_opts.kv_elastic_headroom_pct, layers.files,
        dir_opts.kv_elastic_headroom_pct, layers.config_dir,
        rule_opts.kv_elastic_headroom_pct, layers.rule_load,
        env_kv_elastic_headroom_pct, std::optional<std::uint32_t>{}, empty_reasons,
        std::uint32_t{5}, r.sources.kv_elastic_headroom_pct, r.source_files, r.reasons);

    std::optional<std::uint32_t> env_kv_elastic_reclaim_hyst_pct;
    if (const char * v = nonempty_env("PPR_KV_ELASTIC_RECLAIM_HYST_PCT")) {
        env_kv_elastic_reclaim_hyst_pct = static_cast<std::uint32_t>(parse_config_u64("PPR_KV_ELASTIC_RECLAIM_HYST_PCT", v, 1, 80));
    }
    r.kv_elastic_reclaim_hyst_pct = pick_layered_option(
        "kv-elastic-reclaim-hyst-pct", cli_opts.kv_elastic_reclaim_hyst_pct,
        file_opts.kv_elastic_reclaim_hyst_pct, layers.files,
        dir_opts.kv_elastic_reclaim_hyst_pct, layers.config_dir,
        rule_opts.kv_elastic_reclaim_hyst_pct, layers.rule_load,
        env_kv_elastic_reclaim_hyst_pct, std::optional<std::uint32_t>{}, empty_reasons,
        std::uint32_t{15}, r.sources.kv_elastic_reclaim_hyst_pct, r.source_files, r.reasons);

    std::optional<std::uint32_t> env_kv_elastic_reclaim_hold_ms;
    if (const char * v = nonempty_env("PPR_KV_ELASTIC_RECLAIM_HOLD_MS")) {
        env_kv_elastic_reclaim_hold_ms = static_cast<std::uint32_t>(parse_config_u64("PPR_KV_ELASTIC_RECLAIM_HOLD_MS", v, 0, 600000));
    }
    r.kv_elastic_reclaim_hold_ms = pick_layered_option(
        "kv-elastic-reclaim-hold-ms", cli_opts.kv_elastic_reclaim_hold_ms,
        file_opts.kv_elastic_reclaim_hold_ms, layers.files,
        dir_opts.kv_elastic_reclaim_hold_ms, layers.config_dir,
        rule_opts.kv_elastic_reclaim_hold_ms, layers.rule_load,
        env_kv_elastic_reclaim_hold_ms, std::optional<std::uint32_t>{}, empty_reasons,
        std::uint32_t{30000}, r.sources.kv_elastic_reclaim_hold_ms, r.source_files, r.reasons);

    std::optional<AsyncOverlapMode> env_async_overlap;
    if (const char * v = nonempty_env("PPR_ASYNC_OVERLAP")) {
        env_async_overlap = parse_config_async_overlap_mode("PPR_ASYNC_OVERLAP", v);
    }
    r.async_overlap = pick_layered_option(
        "async-overlap", cli_opts.async_overlap,
        file_opts.async_overlap, layers.files,
        dir_opts.async_overlap, layers.config_dir,
        rule_opts.async_overlap, layers.rule_load,
        env_async_overlap, preset.async_overlap, preset_reasons,
        AsyncOverlapMode::auto_select, r.sources.async_overlap, r.source_files, r.reasons);

    std::optional<AsyncOverlapMode> env_async_h2d;
    if (const char * v = nonempty_env("PPR_ASYNC_H2D")) {
        env_async_h2d = parse_config_async_overlap_mode("PPR_ASYNC_H2D", v);
    }
    r.async_h2d = pick_layered_option(
        "async-h2d", cli_opts.async_h2d,
        file_opts.async_h2d, layers.files,
        dir_opts.async_h2d, layers.config_dir,
        rule_opts.async_h2d, layers.rule_load,
        env_async_h2d, preset.async_h2d, preset_reasons,
        AsyncOverlapMode::auto_select, r.sources.async_h2d, r.source_files, r.reasons);
    if (r.async_overlap == AsyncOverlapMode::off) {
        r.async_h2d = AsyncOverlapMode::off;
        r.reasons["async-h2d"] = "forced_off_by_async_overlap_off";
    }

    auto parse_flex_bool_env = [](const char * name) -> std::optional<bool> {
        if (const char * v = nonempty_env(name)) {
            const std::string_view sv = trim_ascii(v);
            reject_config_placeholder(name, sv);
            if (sv == "1" || equals_ci(sv, "on") || equals_ci(sv, "true") || equals_ci(sv, "yes")) {
                return true;
            }
            if (sv == "0" || equals_ci(sv, "off") || equals_ci(sv, "false") || equals_ci(sv, "no")) {
                return false;
            }
            throw Error(Failure::invalid_group,
                        std::string("invalid ") + name + "='" + v + "' (expected 0|1|on|off|true|false)");
        }
        return std::nullopt;
    };

    r.l1l2_antipingpong = pick_layered_option(
        "l1l2-antipingpong", cli_opts.l1l2_antipingpong,
        file_opts.l1l2_antipingpong, layers.files,
        dir_opts.l1l2_antipingpong, layers.config_dir,
        rule_opts.l1l2_antipingpong, layers.rule_load,
        parse_flex_bool_env("PPR_L1L2_ANTIPINGPONG"), preset.l1l2_antipingpong, preset_reasons,
        true, r.sources.l1l2_antipingpong, r.source_files, r.reasons);
    if (vram_policy_excluded_in_request) {
        r.l1l2_antipingpong = false;
        r.sources.l1l2_antipingpong = ConfigSource::cli;
        r.reasons["l1l2-antipingpong"] = "excluded_fallback_base_lru";
    }

    std::optional<std::string> env_spec_adaptive_d;
    if (!cli_opts.spec_adaptive_d.has_value() &&
        !file_opts.spec_adaptive_d.has_value() &&
        !dir_opts.spec_adaptive_d.has_value() &&
        !rule_opts.spec_adaptive_d.has_value()) {
        if (const char * v = nonempty_env("PPR_SPEC_ADAPTIVE_D")) {
            env_spec_adaptive_d = parse_config_tri_mode_str("PPR_SPEC_ADAPTIVE_D", v);
        }
    }
    r.spec_adaptive_d = pick_layered_option(
        "spec-adaptive-d", cli_opts.spec_adaptive_d,
        file_opts.spec_adaptive_d, layers.files,
        dir_opts.spec_adaptive_d, layers.config_dir,
        rule_opts.spec_adaptive_d, layers.rule_load,
        env_spec_adaptive_d, preset.spec_adaptive_d, preset_reasons,
        std::string{"auto"}, r.sources.spec_adaptive_d, r.source_files, r.reasons);

    std::optional<std::string> env_spec_auto;
    if (!cli_opts.spec_auto.has_value() &&
        !file_opts.spec_auto.has_value() &&
        !dir_opts.spec_auto.has_value() &&
        !rule_opts.spec_auto.has_value()) {
        if (const char * v = nonempty_env("PPR_SPEC_AUTO")) {
            env_spec_auto = parse_config_tri_mode_str("PPR_SPEC_AUTO", v);
        }
    }
    r.spec_auto = pick_layered_option(
        "spec-auto", cli_opts.spec_auto,
        file_opts.spec_auto, layers.files,
        dir_opts.spec_auto, layers.config_dir,
        rule_opts.spec_auto, layers.rule_load,
        env_spec_auto, preset.spec_auto, preset_reasons,
        std::string{"off"}, r.sources.spec_auto, r.source_files, r.reasons);
    if (strict_manual_mode &&
        r.spec_auto == "auto" &&
        static_cast<int>(r.sources.spec_auto) < static_cast<int>(entry_mode_src)) {
        r.spec_auto = "off";
        r.reasons["spec-auto"] = "suppressed_by_manual_entry_mode";
    }

    ConfigSource spec_strategy_src = ConfigSource::default_value;
    r.spec_strategy = pick_layered_option(
        "spec-strategy", cli_opts.spec_strategy,
        file_opts.spec_strategy, layers.files,
        dir_opts.spec_strategy, layers.config_dir,
        rule_opts.spec_strategy, layers.rule_load,
        std::optional<std::string>{}, std::optional<std::string>{}, empty_reasons,
        std::string{"auto"}, spec_strategy_src, r.source_files, r.reasons);

    std::optional<std::string> env_spec_concurrency_gate;
    if (!cli_opts.spec_concurrency_gate.has_value() &&
        !file_opts.spec_concurrency_gate.has_value() &&
        !dir_opts.spec_concurrency_gate.has_value() &&
        !rule_opts.spec_concurrency_gate.has_value()) {
        if (const char * v = nonempty_env("PPR_SPEC_CONCURRENCY_GATE")) {
            env_spec_concurrency_gate = parse_config_tri_mode_str("PPR_SPEC_CONCURRENCY_GATE", v);
        }
    }
    r.spec_concurrency_gate = pick_layered_option(
        "spec-concurrency-gate", cli_opts.spec_concurrency_gate,
        file_opts.spec_concurrency_gate, layers.files,
        dir_opts.spec_concurrency_gate, layers.config_dir,
        rule_opts.spec_concurrency_gate, layers.rule_load,
        env_spec_concurrency_gate, preset.spec_concurrency_gate, preset_reasons,
        std::string{"auto"}, r.sources.spec_concurrency_gate, r.source_files, r.reasons);

    std::optional<std::string> env_mixed_prefill_cap;
    if (!cli_opts.mixed_batch_prefill_cap.has_value() &&
        !file_opts.mixed_batch_prefill_cap.has_value() &&
        !dir_opts.mixed_batch_prefill_cap.has_value() &&
        !rule_opts.mixed_batch_prefill_cap.has_value()) {
        std::optional<std::string> env_cap_primary;
        std::optional<std::string> env_cap_alias;
        if (const char * v = nonempty_env("PPR_MIXED_PREFILL_CAP")) {
            env_cap_primary = parse_config_mixed_prefill_cap_str("PPR_MIXED_PREFILL_CAP", v);
        }
        if (const char * v2 = nonempty_env("PPR_MIXED_BATCH_PREFILL_CAP")) {
            env_cap_alias = parse_config_mixed_prefill_cap_str("PPR_MIXED_BATCH_PREFILL_CAP", v2);
        }
        if (env_cap_primary.has_value() && env_cap_alias.has_value() &&
            *env_cap_primary != *env_cap_alias) {
            throw Error(Failure::invalid_group,
                        "conflicting environment variables PPR_MIXED_PREFILL_CAP and PPR_MIXED_BATCH_PREFILL_CAP");
        }
        env_mixed_prefill_cap = env_cap_primary.has_value() ? env_cap_primary : env_cap_alias;
    }
    r.mixed_batch_prefill_cap = pick_layered_option(
        "mixed-batch-prefill-cap", cli_opts.mixed_batch_prefill_cap,
        file_opts.mixed_batch_prefill_cap, layers.files,
        dir_opts.mixed_batch_prefill_cap, layers.config_dir,
        rule_opts.mixed_batch_prefill_cap, layers.rule_load,
        env_mixed_prefill_cap, preset.mixed_batch_prefill_cap, preset_reasons,
        std::string{"auto"}, r.sources.mixed_batch_prefill_cap, r.source_files, r.reasons);

    r.mixed_prefill_cap_tighten_only = pick_layered_option(
        "mixed-prefill-cap-tighten-only", cli_opts.mixed_prefill_cap_tighten_only,
        file_opts.mixed_prefill_cap_tighten_only, layers.files,
        dir_opts.mixed_prefill_cap_tighten_only, layers.config_dir,
        rule_opts.mixed_prefill_cap_tighten_only, layers.rule_load,
        std::optional<bool>{}, preset.mixed_prefill_cap_tighten_only, preset_reasons,
        false, r.sources.mixed_prefill_cap_tighten_only, r.source_files, r.reasons);

    std::optional<std::string> env_slot_sched;
    if (!cli_opts.slot_sched_expert_aware.has_value() &&
        !file_opts.slot_sched_expert_aware.has_value() &&
        !dir_opts.slot_sched_expert_aware.has_value() &&
        !rule_opts.slot_sched_expert_aware.has_value()) {
        if (const char * v = nonempty_env("PPR_SLOT_SCHED_EXPERT_AWARE")) {
            env_slot_sched = parse_config_tri_mode_str("PPR_SLOT_SCHED_EXPERT_AWARE", v);
        }
    }
    r.slot_sched_expert_aware = pick_layered_option(
        "slot-sched-expert-aware", cli_opts.slot_sched_expert_aware,
        file_opts.slot_sched_expert_aware, layers.files,
        dir_opts.slot_sched_expert_aware, layers.config_dir,
        rule_opts.slot_sched_expert_aware, layers.rule_load,
        env_slot_sched, preset.slot_sched_expert_aware, preset_reasons,
        std::string{"off"}, r.sources.slot_sched_expert_aware, r.source_files, r.reasons);

    std::optional<bool> env_pinned_sync;
    if (!cli_opts.pinned_sync.has_value() &&
        !file_opts.pinned_sync.has_value() &&
        !dir_opts.pinned_sync.has_value() &&
        !rule_opts.pinned_sync.has_value() &&
        !layers.has_deferred_config_dir_matches) {
        std::optional<bool> env_hip_ps = parse_flex_bool_env("PPR_HIP_PINNED_SYNC");
        std::optional<bool> env_cuda_ps = parse_flex_bool_env("PPR_CUDA_PINNED_SYNC");
        if (env_hip_ps.has_value() && env_cuda_ps.has_value() &&
            *env_hip_ps != *env_cuda_ps) {
            throw Error(Failure::invalid_group,
                        "conflicting environment variables PPR_HIP_PINNED_SYNC and PPR_CUDA_PINNED_SYNC");
        }
        env_pinned_sync = env_hip_ps.has_value() ? env_hip_ps : env_cuda_ps;
    }
    r.pinned_sync = pick_layered_option(
        "pinned-sync", cli_opts.pinned_sync,
        file_opts.pinned_sync, layers.files,
        dir_opts.pinned_sync, layers.config_dir,
        rule_opts.pinned_sync, layers.rule_load,
        env_pinned_sync, preset.pinned_sync, preset_reasons,
        false, r.sources.pinned_sync, r.source_files, r.reasons);

    // Merge per-instance overrides (CLI > file > config_dir; Unset leaves live env fallback intact).
    {
        auto apply_tri = [](auto & dst, const auto & src) {
            if (!src.is_unset()) {
                dst = src;
            }
        };
        auto apply_scattered = [&](const RuntimeOptions::ScatteredConfigOverrides & src) {
            apply_tri(r.scattered.adreno_max_ubatch, src.adreno_max_ubatch);
            apply_tri(r.scattered.async_dual_branch, src.async_dual_branch);
            apply_tri(r.scattered.cold_hs_cost_route, src.cold_hs_cost_route);
            apply_tri(r.scattered.cold_nvme_async_path, src.cold_nvme_async_path);
            apply_tri(r.scattered.cs_budget, src.cs_budget);
            apply_tri(r.scattered.hs_budget, src.hs_budget);
            apply_tri(r.scattered.multi_seq_place, src.multi_seq_place);
            apply_tri(r.scattered.slot_rebalance, src.slot_rebalance);
            apply_tri(r.scattered.hetero_stage_trace, src.hetero_stage_trace);
            apply_tri(r.scattered.hetero_trace_out, src.hetero_trace_out);
            apply_tri(r.scattered.hetero_trace_roctx, src.hetero_trace_roctx);
            apply_tri(r.scattered.hotspot_prefill_vram, src.hotspot_prefill_vram);
            apply_tri(r.scattered.hotspot_profile, src.hotspot_profile);
            apply_tri(r.scattered.hs_warmer, src.hs_warmer);
            apply_tri(r.scattered.l2_device_timing, src.l2_device_timing);
            apply_tri(r.scattered.metal_direct_shared, src.metal_direct_shared);
            apply_tri(r.scattered.pinned_hs_cap_mib, src.pinned_hs_cap_mib);
            apply_tri(r.scattered.route_block_trace, src.route_block_trace);
            apply_tri(r.scattered.slot_sched_cluster_quantum, src.slot_sched_cluster_quantum);
            apply_tri(r.scattered.slot_sched_max_decode_batch, src.slot_sched_max_decode_batch);
            apply_tri(r.scattered.slot_sched_max_prefill_wait, src.slot_sched_max_prefill_wait);
            apply_tri(r.scattered.slot_sched_max_wait, src.slot_sched_max_wait);
            apply_tri(r.scattered.spec_adaptive_cap_d, src.spec_adaptive_cap_d);
            apply_tri(r.scattered.spec_adaptive_policy, src.spec_adaptive_policy);
            apply_tri(r.scattered.spec_cold_cpu, src.spec_cold_cpu);
            apply_tri(r.scattered.spec_sleep_mode, src.spec_sleep_mode);
            apply_tri(r.scattered.vk_async_h2d_min_bytes, src.vk_async_h2d_min_bytes);
            apply_tri(r.scattered.ppr_experts, src.ppr_experts);
            apply_tri(r.scattered.internal_auto_draft, src.internal_auto_draft);
            apply_tri(r.scattered.kv_pinned_scratch, src.kv_pinned_scratch);
        };
        apply_scattered(rule_opts.scattered);
        apply_scattered(dir_opts.scattered);
        apply_scattered(file_opts.scattered);
        apply_scattered(cli_opts.scattered);
    }

    // Apply final post-merge strict_exact enforcement (multi-file true -> false leaves zero leakage).
    {
        bool eff_strict_exact = false;
        ConfigSource strict_src = ConfigSource::default_value;
        if (cli_opts.strict_exact.has_value()) {
            eff_strict_exact = *cli_opts.strict_exact;
            strict_src = ConfigSource::cli;
        } else if (file_opts.strict_exact.has_value()) {
            eff_strict_exact = *file_opts.strict_exact;
            strict_src = ConfigSource::file;
        } else if (dir_opts.strict_exact.has_value()) {
            eff_strict_exact = *dir_opts.strict_exact;
            strict_src = ConfigSource::config_dir;
        } else if (rule_opts.strict_exact.has_value()) {
            eff_strict_exact = *rule_opts.strict_exact;
            strict_src = ConfigSource::rule_load;
        } else if (layers.requested_config != nullptr && layers.requested_config->strict_exact_explicit) {
            eff_strict_exact = layers.requested_config->strict_exact;
            strict_src = ConfigSource::file;
        }
        r.strict_exact = eff_strict_exact;
        if (r.strict_exact) {
            r.kv_auto_exact = true;
            if (r.sources.kv_auto_exact == ConfigSource::default_value ||
                r.sources.kv_auto_exact == ConfigSource::auto_preset) {
                r.sources.kv_auto_exact = strict_src;
            }
            r.reasons["kv-auto-exact"] = "enforced_by_strict_exact";
            if (r.hetero_cold_cpu == HeteroColdCpuMode::auto_select) {
                r.hetero_cold_cpu = HeteroColdCpuMode::off;
                r.reasons["hetero-cold-cpu"] = "forced_off_by_strict_exact";
            }
            if (r.kv_elastic_borrow == ElasticKvBorrowMode::auto_select) {
                r.kv_elastic_borrow = ElasticKvBorrowMode::off;
                r.reasons["kv-elastic-borrow"] = "forced_off_by_strict_exact";
            }
            if (r.sources.kv_b2_sparse == ConfigSource::default_value ||
                r.sources.kv_b2_sparse == ConfigSource::auto_preset) {
                r.kv_b2_sparse = false;
            }
            if (r.sources.kv_b3_cold_dtype == ConfigSource::default_value ||
                r.sources.kv_b3_cold_dtype == ConfigSource::auto_preset) {
                r.kv_b3_cold_dtype = KvB3ColdDtype::off;
            }
            if (r.scattered.spec_cold_cpu.is_unset() || r.scattered.spec_cold_cpu.is_auto()) {
                r.scattered.spec_cold_cpu.set_value(false);
            }
            if (r.scattered.async_dual_branch.is_unset() || r.scattered.async_dual_branch.is_auto()) {
                r.scattered.async_dual_branch.set_value(AsyncOverlapMode::off);
            }
        }
    }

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

ResolvedRuntimeConfig resolve_runtime_config(const RuntimeConfigLayers & layers,
                                             const AutoPresetContext & auto_ctx,
                                             bool resolve_io_backend,
                                             const std::map<std::string, std::string> * env_override) {
    if (env_override == nullptr) {
        return resolve_runtime_config(layers, auto_ctx, resolve_io_backend);
    }
    ScopedResolveEnvOverride guard(env_override);
    return resolve_runtime_config(layers, auto_ctx, resolve_io_backend);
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

namespace {
std::mutex & server_runtime_layers_mu() {
    static std::mutex mu;
    return mu;
}
RuntimeConfigLayers & server_runtime_layers_store() {
    static RuntimeConfigLayers store;
    return store;
}
bool & server_runtime_layers_set_flag() {
    static bool flag = false;
    return flag;
}
} // namespace

void set_server_runtime_layers(const RuntimeConfigLayers & layers) {
    std::lock_guard<std::mutex> lk(server_runtime_layers_mu());
    server_runtime_layers_store() = layers;
    server_runtime_layers_set_flag() = true;
}

void clear_server_runtime_layers() {
    std::lock_guard<std::mutex> lk(server_runtime_layers_mu());
    server_runtime_layers_store() = RuntimeConfigLayers{};
    server_runtime_layers_set_flag() = false;
}

std::optional<RuntimeConfigLayers> get_server_runtime_layers() {
    std::lock_guard<std::mutex> lk(server_runtime_layers_mu());
    if (!server_runtime_layers_set_flag()) {
        return std::nullopt;
    }
    return server_runtime_layers_store();
}

std::map<std::string, std::string> collect_runtime_ppr_env_map() {
    std::map<std::string, std::string> out;
#if defined(_WIN32)
    char ** envp = _environ;
#elif defined(__APPLE__)
    char ** envp = *_NSGetEnviron();
#else
    char ** envp = environ;
#endif
    if (envp != nullptr) {
        for (char ** cur = envp; *cur != nullptr; ++cur) {
            const std::string_view entry(*cur);
            const auto eq = entry.find('=');
            if (eq == std::string_view::npos) {
                continue;
            }
            const std::string_view name = entry.substr(0, eq);
            const std::string_view value = entry.substr(eq + 1);
            if (name.size() > 4u && name.compare(0u, 4u, "PPR_") == 0 && !value.empty()) {
                out.emplace(std::string(name), std::string(value));
            }
        }
    }
    return out;
}

bool check_export_path_collision(const std::string & out_path,
                                 const std::vector<std::string> & protected_paths,
                                 std::string & out_error) {
    out_error.clear();
    if (out_path.empty() || out_path == "-") {
        return true;
    }
    std::error_code ec;
    const std::filesystem::path out_p(out_path);
    const std::filesystem::path out_weak = std::filesystem::weakly_canonical(out_p, ec);
    const std::filesystem::path out_abs = ec ? std::filesystem::absolute(out_p, ec) : out_weak;

#if !defined(_WIN32)
    struct stat out_st{};
    struct stat out_lst{};
    const bool has_out_st = (::stat(out_path.c_str(), &out_st) == 0);
    const bool has_out_lst = (::lstat(out_path.c_str(), &out_lst) == 0);
    if (has_out_st && S_ISDIR(out_st.st_mode)) {
        out_error = "export_path_is_directory: output path '" + out_path + "' is a directory";
        return false;
    }
#endif

    for (const std::string & prot : protected_paths) {
        if (prot.empty() || prot == "-") {
            continue;
        }
        std::error_code pec;
        const std::filesystem::path prot_p(prot);
        const std::filesystem::path prot_weak = std::filesystem::weakly_canonical(prot_p, pec);
        const std::filesystem::path prot_abs = pec ? std::filesystem::absolute(prot_p, pec) : prot_weak;
        if (!out_abs.empty() && !prot_abs.empty() && out_abs == prot_abs) {
            out_error = "export_path_collision: refusing to overwrite protected path '" + prot +
                        "' via output path '" + out_path + "'";
            return false;
        }
#if !defined(_WIN32)
        struct stat prot_st{};
        struct stat prot_lst{};
        const bool has_prot_st = (::stat(prot.c_str(), &prot_st) == 0);
        const bool has_prot_lst = (::lstat(prot.c_str(), &prot_lst) == 0);
        auto same_inode = [](const struct stat & a, const struct stat & b) noexcept {
            return a.st_dev == b.st_dev && a.st_ino == b.st_ino;
        };
        if ((has_out_st && has_prot_st && same_inode(out_st, prot_st)) ||
            (has_out_lst && has_prot_st && same_inode(out_lst, prot_st)) ||
            (has_out_st && has_prot_lst && same_inode(out_st, prot_lst)) ||
            (has_out_lst && has_prot_lst && same_inode(out_lst, prot_lst))) {
            out_error = "export_path_collision: output path '" + out_path +
                        "' aliases protected file '" + prot + "' (same device/inode)";
            return false;
        }
#else
        std::error_code eq_ec;
        if (std::filesystem::equivalent(out_p, prot_p, eq_ec) && !eq_ec) {
            out_error = "export_path_collision: output path '" + out_path +
                        "' aliases protected file '" + prot + "'";
            return false;
        }
#endif
    }
    return true;
}

bool write_text_to_path_or_stdout(const std::string & path,
                                  const std::string & content,
                                  std::string & out_error,
                                  const std::vector<std::string> & protected_paths) {
    out_error.clear();
    if (path.empty() || path == "-") {
        std::cout << content;
        if (!content.empty() && content.back() != '\n') {
            std::cout << '\n';
        }
        std::cout.flush();
        if (!std::cout) {
            out_error = "failed to write output to stdout";
            return false;
        }
        return true;
    }
    if (!check_export_path_collision(path, protected_paths, out_error)) {
        return false;
    }
    std::string payload = content;
    if (!payload.empty() && payload.back() != '\n') {
        payload.push_back('\n');
    }
#if !defined(_WIN32)
    // Atomic same-directory temp file + rename so target is never truncated in place.
    const std::filesystem::path target_path(path);
    const std::filesystem::path parent_dir = target_path.has_parent_path()
        ? target_path.parent_path()
        : std::filesystem::path(".");
    std::string tmpl = (parent_dir / ".ppr_export_tmp_XXXXXX").string();
    std::vector<char> tmpl_buf(tmpl.begin(), tmpl.end());
    tmpl_buf.push_back('\0');
    const int fd = ::mkstemp(tmpl_buf.data());
    if (fd < 0) {
        out_error = "failed to create atomic temp file for '" + path + "': " + std::strerror(errno);
        return false;
    }
    const std::string tmp_path(tmpl_buf.data());
    const char * ptr = payload.data();
    std::size_t rem = payload.size();
    bool write_ok = true;
    while (rem > 0u) {
        const ssize_t n = ::write(fd, ptr, rem);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            write_ok = false;
            break;
        }
        ptr += static_cast<std::size_t>(n);
        rem -= static_cast<std::size_t>(n);
    }
    const bool close_ok = (::close(fd) == 0);
    if (!write_ok || !close_ok) {
        ::unlink(tmp_path.c_str());
        out_error = "failed to write output file '" + path + "'";
        return false;
    }
    // Re-check collision immediately prior to atomic rename.
    if (!check_export_path_collision(path, protected_paths, out_error)) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
        const int err_no = errno;
        ::unlink(tmp_path.c_str());
        out_error = "failed to atomically replace output file '" + path + "': " + std::strerror(err_no);
        return false;
    }
    return true;
#else
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        out_error = "failed to open output file '" + path + "' for writing";
        return false;
    }
    ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    ofs.flush();
    if (!ofs) {
        out_error = "failed to write output file '" + path + "'";
        return false;
    }
    return true;
#endif
}

namespace {

std::string format_toml_scalar_for_legacy_option(const TomlValue & val,
                                                 std::string_view qualified_key) {
    if (std::holds_alternative<bool>(val)) {
        return std::get<bool>(val) ? "1" : "0";
    }
    if (std::holds_alternative<std::int64_t>(val)) {
        return std::to_string(std::get<std::int64_t>(val));
    }
    if (std::holds_alternative<double>(val)) {
        std::ostringstream oss;
        oss.imbue(std::locale::classic());
        oss.precision(12);
        oss << std::get<double>(val);
        return oss.str();
    }
    if (std::holds_alternative<std::string>(val)) {
        const std::string & s = std::get<std::string>(val);
        // Normalize TriMode/AutoOrInt fields whose legacy RuntimeOptions representation is bool/int.
        if (qualified_key == "pass.guard.hw_compat.uma_host_hs" ||
            qualified_key == "pass.io.storage_engine.prefetch_direct" ||
            qualified_key == "pass.moe.paged_pool.slot_pool") {
            if (s == "on") return "1";
            if (s == "off") return "0";
        }
        if (qualified_key == "pass.moe.paged_pool.adaptive_ubatch") {
            if (s == "on" || s == "auto") return "1";
            if (s == "off") return "0";
        }
        if (qualified_key == "pass.kv.disk_spill.direct_io" ||
            qualified_key == "pass.kv.streaming_qsa.mode") {
            if (s == "on") return "1";
            if (s == "off") return "0";
        }
        if (qualified_key == "pass.kv.tiered_m3.hot_pages" ||
            qualified_key == "pass.kv.warm_cache.pages") {
            if (s == "off") return "0";
        }
        if (qualified_key == "pass.cap.joint_solver.kv_ram_budget" ||
            qualified_key == "pass.kv.disk_spill.budget" ||
            qualified_key == "pass.guard.desktop_vram.driver_reserve" ||
            qualified_key == "pass.io.storage_engine.aos_pack_min_free_bytes") {
            std::uint64_t bytes = 0ULL;
            std::string err;
            if (parse_byte_size_strict(s, bytes, err)) {
                return std::to_string(bytes);
            }
        }
        return s;
    }
    if (std::holds_alternative<std::vector<std::int64_t>>(val)) {
        const auto & arr = std::get<std::vector<std::int64_t>>(val);
        std::string joined;
        for (std::size_t i = 0u; i < arr.size(); ++i) {
            if (i > 0u) joined.push_back(',');
            joined += std::to_string(arr[i]);
        }
        return joined;
    }
    if (std::holds_alternative<std::vector<double>>(val)) {
        const auto & arr = std::get<std::vector<double>>(val);
        std::ostringstream oss;
        oss.imbue(std::locale::classic());
        oss.precision(12);
        for (std::size_t i = 0u; i < arr.size(); ++i) {
            if (i > 0u) oss << ',';
            oss << arr[i];
        }
        return oss.str();
    }
    if (std::holds_alternative<std::vector<std::string>>(val)) {
        const auto & arr = std::get<std::vector<std::string>>(val);
        std::string joined;
        for (std::size_t i = 0u; i < arr.size(); ++i) {
            if (i > 0u) joined.push_back(',');
            joined += arr[i];
        }
        return joined;
    }
    return {};
}

bool project_canonical_kv_to_options(std::string_view qualified_key,
                                     const TomlValue & val,
                                     RuntimeOptions & opts,
                                     std::unordered_map<std::string, std::string> * source_files,
                                     const std::string & source_path) {
    auto clear_src = [&](const char * canon_key) {
        if (source_files) {
            source_files->erase(canon_key);
        }
    };
    auto is_auto_str = [&]() -> bool {
        return std::holds_alternative<std::string>(val) && equals_ci(std::get<std::string>(val), "auto");
    };
    auto parse_bool_val = [&](bool & out_b) -> bool {
        if (std::holds_alternative<bool>(val)) {
            out_b = std::get<bool>(val);
            return true;
        }
        if (std::holds_alternative<std::int64_t>(val)) {
            const auto n = std::get<std::int64_t>(val);
            if (n == 0 || n == 1) {
                out_b = (n == 1);
                return true;
            }
            return false;
        }
        if (std::holds_alternative<std::string>(val)) {
            const std::string & s = std::get<std::string>(val);
            if (equals_ci(s, "on") || equals_ci(s, "true") || s == "1" || equals_ci(s, "yes")) {
                out_b = true;
                return true;
            }
            if (equals_ci(s, "off") || equals_ci(s, "false") || s == "0" || equals_ci(s, "no")) {
                out_b = false;
                return true;
            }
        }
        return false;
    };
    auto parse_u64_val = [&](std::uint64_t & out_u, bool allow_byte_size) -> bool {
        if (std::holds_alternative<std::int64_t>(val)) {
            const auto n = std::get<std::int64_t>(val);
            if (n < 0) return false;
            out_u = static_cast<std::uint64_t>(n);
            return true;
        }
        if (std::holds_alternative<std::string>(val)) {
            const std::string & s = std::get<std::string>(val);
            if (equals_ci(s, "off")) {
                out_u = 0ULL;
                return true;
            }
            if (allow_byte_size) {
                std::string err;
                return parse_byte_size_strict(s, out_u, err);
            }
            std::uint64_t tmp = 0ULL;
            const auto r = std::from_chars(s.data(), s.data() + s.size(), tmp);
            if (r.ec == std::errc() && r.ptr == s.data() + s.size()) {
                out_u = tmp;
                return true;
            }
        }
        return false;
    };
    auto parse_tri_str = [&](std::string & out_s) -> bool {
        if (std::holds_alternative<bool>(val)) {
            out_s = std::get<bool>(val) ? "on" : "off";
            return true;
        }
        if (std::holds_alternative<std::int64_t>(val)) {
            const auto n = std::get<std::int64_t>(val);
            if (n == 0) { out_s = "off"; return true; }
            if (n == 1) { out_s = "on"; return true; }
            return false;
        }
        if (std::holds_alternative<std::string>(val)) {
            const std::string & s = std::get<std::string>(val);
            if (equals_ci(s, "auto")) { out_s = "auto"; return true; }
            if (equals_ci(s, "on") || equals_ci(s, "true") || s == "1") { out_s = "on"; return true; }
            if (equals_ci(s, "off") || equals_ci(s, "false") || s == "0") { out_s = "off"; return true; }
            out_s = s;
            return true;
        }
        return false;
    };

    // Explicit-"auto" guards on AutoOrInt / TriMode fields that have optional legacy storage.
    if (is_auto_str()) {
        if (qualified_key == "pass.cap.joint_solver.kv_b1_cpu_layers") {
            opts.kv_b1_cpu_layers.reset();
            opts.kv_b1_cpu_layers_auto = true;
            clear_src("kv-b1-cpu-layers");
            return true;
        }
        if (qualified_key == "pass.kv.warm_cache.pages") {
            opts.kv_b3_warm_pages.reset();
            opts.kv_b3_warm_pages_auto = true;
            clear_src("kv-b3-warm-pages");
            return true;
        }
        if (qualified_key == "pass.kv.tiered_m3.hot_pages") {
            opts.kv_b3_hot_pages.reset();
            opts.kv_b3_hot_pages_auto = true;
            clear_src("kv-b3-hot-pages");
            return true;
        }
        if (qualified_key == "pass.kv.streaming_qsa.cs_tokens") {
            opts.kv_streaming_cs_tokens.reset();
            opts.kv_streaming_cs_tokens_auto = true;
            clear_src("kv-streaming-cs-tokens");
            return true;
        }
        if (qualified_key == "pass.moe.paged_pool.slot_pool") {
            opts.slot_pool.enabled.reset();
            opts.slot_pool_auto = true;
            clear_src("slot-pool");
            return true;
        }
        if (qualified_key == "pass.guard.hw_compat.uma_host_hs") {
            opts.hetero_uma_host_hs.reset();
            opts.hetero_uma_host_hs_auto = true;
            clear_src("hetero-uma-host-hs");
            return true;
        }
        if (qualified_key == "pass.io.storage_engine.prefetch_direct") {
            opts.prefetch_direct.reset();
            opts.prefetch_direct_auto = true;
            clear_src("prefetch-direct");
            return true;
        }
        if (qualified_key == "pass.kv.disk_spill.direct_io") {
            opts.kv_spill_direct_io.reset();
            opts.kv_spill_direct_io_auto = true;
            clear_src("kv-spill-direct-io");
            return true;
        }
        if (qualified_key == "pass.kv.streaming_qsa.mode") {
            opts.kv_streaming.reset();
            opts.kv_streaming_auto = true;
            clear_src("kv-streaming");
            return true;
        }
    }

    // Direct projection for all 30 per-instance scattered tuning fields (no env-name bypass).
    if (qualified_key == "pass.guard.hw_compat.adreno_max_ubatch") {
        if (is_auto_str()) { opts.scattered.adreno_max_ubatch.set_auto(); return true; }
        std::uint64_t u = 0;
        if (parse_u64_val(u, false)) {
            opts.scattered.adreno_max_ubatch.set_value(static_cast<std::uint32_t>(std::min<std::uint64_t>(u, 512ULL)));
            return true;
        }
        return false;
    }
    if (qualified_key == "pass.moe.async_pipeline.dual_branch") {
        if (is_auto_str()) { opts.scattered.async_dual_branch.set_auto(); return true; }
        bool b = false;
        if (parse_bool_val(b)) {
            opts.scattered.async_dual_branch.set_value(b ? AsyncOverlapMode::on : AsyncOverlapMode::off);
            return true;
        }
        return false;
    }
    if (qualified_key == "pass.moe.cold_cpu.hs_cost_route") {
        if (is_auto_str()) { opts.scattered.cold_hs_cost_route.set_auto(); return true; }
        std::string s;
        if (parse_tri_str(s)) { opts.scattered.cold_hs_cost_route.set_value(std::move(s)); return true; }
        return false;
    }
    if (qualified_key == "pass.moe.cold_cpu.nvme_async_path") {
        if (is_auto_str()) { opts.scattered.cold_nvme_async_path.set_auto(); return true; }
        if (std::holds_alternative<std::string>(val)) {
            opts.scattered.cold_nvme_async_path.set_value(std::get<std::string>(val));
            return true;
        }
        return false;
    }
    if (qualified_key == "pass.cap.joint_solver.cs_budget") {
        if (is_auto_str()) { opts.scattered.cs_budget.set_auto(); return true; }
        std::uint64_t u = 0;
        if (parse_u64_val(u, true)) { opts.scattered.cs_budget.set_value(u); return true; }
        return false;
    }
    if (qualified_key == "pass.cap.joint_solver.hs_budget") {
        if (is_auto_str()) { opts.scattered.hs_budget.set_auto(); return true; }
        std::uint64_t u = 0;
        if (parse_u64_val(u, true)) { opts.scattered.hs_budget.set_value(u); return true; }
        return false;
    }
    if (qualified_key == "pass.moe.paged_pool.paged_floor_pct") {
        std::uint64_t u = 0;
        if (parse_u64_val(u, false) && (u == 0ULL || (u >= 20ULL && u <= 95ULL))) {
            opts.hetero_paged_floor_pct = static_cast<std::uint32_t>(u);
            if (source_files && !source_path.empty()) {
                (*source_files)["hetero-paged-floor-pct"] = source_path;
            }
            return true;
        }
        return false;
    }
    if (qualified_key == "pass.moe.paged_pool.multi_seq_place") {
        if (is_auto_str()) { opts.scattered.multi_seq_place.set_auto(); return true; }
        bool b = false;
        if (parse_bool_val(b)) { opts.scattered.multi_seq_place.set_value(b); return true; }
        return false;
    }
    if (qualified_key == "pass.moe.paged_pool.slot_rebalance") {
        if (is_auto_str()) { opts.scattered.slot_rebalance.set_auto(); return true; }
        bool b = false;
        if (parse_bool_val(b)) { opts.scattered.slot_rebalance.set_value(b); return true; }
        return false;
    }
    if (qualified_key == "obs.telemetry.hetero_stage_trace") {
        if (is_auto_str()) { opts.scattered.hetero_stage_trace.set_auto(); return true; }
        bool b = false;
        if (parse_bool_val(b)) { opts.scattered.hetero_stage_trace.set_value(b); return true; }
        return false;
    }
    if (qualified_key == "obs.telemetry.hetero_trace_out") {
        if (std::holds_alternative<std::string>(val)) {
            opts.scattered.hetero_trace_out.set_value(std::get<std::string>(val));
            return true;
        }
        return false;
    }
    if (qualified_key == "obs.telemetry.hetero_trace_roctx") {
        if (is_auto_str()) { opts.scattered.hetero_trace_roctx.set_auto(); return true; }
        bool b = false;
        if (parse_bool_val(b)) { opts.scattered.hetero_trace_roctx.set_value(b); return true; }
        return false;
    }
    if (qualified_key == "pass.moe.vram_policy.hotspot_prefill_vram") {
        if (is_auto_str()) { opts.scattered.hotspot_prefill_vram.set_auto(); return true; }
        bool b = false;
        if (parse_bool_val(b)) { opts.scattered.hotspot_prefill_vram.set_value(b); return true; }
        return false;
    }
    if (qualified_key == "pass.moe.vram_policy.hotspot_profile") {
        if (std::holds_alternative<std::string>(val)) {
            opts.scattered.hotspot_profile.set_value(std::get<std::string>(val));
            return true;
        }
        return false;
    }
    if (qualified_key == "pass.moe.vram_policy.hs_warmer") {
        if (is_auto_str()) { opts.scattered.hs_warmer.set_auto(); return true; }
        std::string s;
        if (parse_tri_str(s)) { opts.scattered.hs_warmer.set_value(std::move(s)); return true; }
        return false;
    }
    if (qualified_key == "obs.telemetry.l2_device_timing") {
        if (is_auto_str()) { opts.scattered.l2_device_timing.set_auto(); return true; }
        bool b = false;
        if (parse_bool_val(b)) { opts.scattered.l2_device_timing.set_value(b); return true; }
        return false;
    }
    if (qualified_key == "pass.guard.hw_compat.metal_direct_shared") {
        if (is_auto_str()) { opts.scattered.metal_direct_shared.set_auto(); return true; }
        bool b = false;
        if (parse_bool_val(b)) { opts.scattered.metal_direct_shared.set_value(b); return true; }
        return false;
    }
    if (qualified_key == "pass.moe.async_pipeline.pinned_hs_cap_mib") {
        if (is_auto_str()) { opts.scattered.pinned_hs_cap_mib.set_auto(); return true; }
        std::uint64_t u = 0;
        if (parse_u64_val(u, false)) { opts.scattered.pinned_hs_cap_mib.set_value(u); return true; }
        return false;
    }
    if (qualified_key == "obs.telemetry.route_block_trace") {
        if (is_auto_str()) { opts.scattered.route_block_trace.set_auto(); return true; }
        bool b = false;
        if (parse_bool_val(b)) { opts.scattered.route_block_trace.set_value(b); return true; }
        return false;
    }
    if (qualified_key == "pass.sched.slot_batching.cluster_quantum") {
        if (is_auto_str()) { opts.scattered.slot_sched_cluster_quantum.set_auto(); return true; }
        std::uint64_t u = 0;
        if (parse_u64_val(u, false)) {
            opts.scattered.slot_sched_cluster_quantum.set_value(static_cast<std::uint32_t>(std::clamp<std::uint64_t>(u, 1ULL, 8ULL)));
            return true;
        }
        return false;
    }
    if (qualified_key == "pass.sched.slot_batching.max_decode_batch") {
        if (is_auto_str()) { opts.scattered.slot_sched_max_decode_batch.set_auto(); return true; }
        std::uint64_t u = 0;
        if (parse_u64_val(u, false)) {
            opts.scattered.slot_sched_max_decode_batch.set_value(static_cast<std::uint32_t>(std::clamp<std::uint64_t>(u, 1ULL, 16ULL)));
            return true;
        }
        return false;
    }
    if (qualified_key == "pass.sched.slot_batching.max_prefill_wait") {
        if (is_auto_str()) { opts.scattered.slot_sched_max_prefill_wait.set_auto(); return true; }
        std::uint64_t u = 0;
        if (parse_u64_val(u, false)) {
            opts.scattered.slot_sched_max_prefill_wait.set_value(static_cast<std::uint32_t>(std::clamp<std::uint64_t>(u, 1ULL, 16ULL)));
            return true;
        }
        return false;
    }
    if (qualified_key == "pass.sched.slot_batching.max_wait") {
        if (is_auto_str()) { opts.scattered.slot_sched_max_wait.set_auto(); return true; }
        std::uint64_t u = 0;
        if (parse_u64_val(u, false)) {
            opts.scattered.slot_sched_max_wait.set_value(static_cast<std::uint32_t>(std::clamp<std::uint64_t>(u, 1ULL, 16ULL)));
            return true;
        }
        return false;
    }
    if (qualified_key == "pass.spec.runtime_control.adaptive_cap_d") {
        if (is_auto_str()) { opts.scattered.spec_adaptive_cap_d.set_auto(); return true; }
        std::uint64_t u = 0;
        if (parse_u64_val(u, false)) {
            opts.scattered.spec_adaptive_cap_d.set_value(static_cast<std::uint32_t>(std::min<std::uint64_t>(u, 15ULL)));
            return true;
        }
        return false;
    }
    if (qualified_key == "pass.spec.runtime_control.adaptive_policy") {
        if (is_auto_str()) { opts.scattered.spec_adaptive_policy.set_auto(); return true; }
        if (std::holds_alternative<std::string>(val)) {
            opts.scattered.spec_adaptive_policy.set_value(std::get<std::string>(val));
            return true;
        }
        return false;
    }
    if (qualified_key == "pass.moe.cold_cpu.spec_cold_cpu") {
        if (is_auto_str()) { opts.scattered.spec_cold_cpu.set_auto(); return true; }
        bool b = false;
        if (parse_bool_val(b)) { opts.scattered.spec_cold_cpu.set_value(b); return true; }
        return false;
    }
    if (qualified_key == "pass.spec.runtime_control.sleep_mode") {
        if (is_auto_str()) { opts.scattered.spec_sleep_mode.set_auto(); return true; }
        std::string s;
        if (parse_tri_str(s)) { opts.scattered.spec_sleep_mode.set_value(std::move(s)); return true; }
        return false;
    }
    if (qualified_key == "pass.moe.async_pipeline.vk_async_h2d_min_bytes") {
        if (is_auto_str()) { opts.scattered.vk_async_h2d_min_bytes.set_auto(); return true; }
        std::uint64_t u = 0;
        if (parse_u64_val(u, true)) { opts.scattered.vk_async_h2d_min_bytes.set_value(u); return true; }
        return false;
    }
    if (qualified_key == "pass.guard.device_placement.ppr_experts") {
        if (is_auto_str()) { opts.scattered.ppr_experts.set_auto(); return true; }
        bool b = false;
        if (parse_bool_val(b)) { opts.scattered.ppr_experts.set_value(b); return true; }
        return false;
    }
    if (qualified_key == "pass.spec.auto_select.strategy") {
        if (std::holds_alternative<std::string>(val)) {
            opts.spec_strategy = std::get<std::string>(val);
            if (source_files && !source_path.empty()) {
                (*source_files)["spec-strategy"] = source_path;
            }
            return true;
        }
        return false;
    }
    if (qualified_key == "pass.sched.slot_batching.mixed_prefill_cap_tighten_only") {
        bool b = false;
        if (parse_bool_val(b)) {
            opts.mixed_prefill_cap_tighten_only = b;
            if (source_files && !source_path.empty()) {
                (*source_files)["mixed-prefill-cap-tighten-only"] = source_path;
            }
            return true;
        }
        return false;
    }
    if (qualified_key == "pass.spec.auto_select.internal_auto_draft") {
        if (is_auto_str()) { opts.scattered.internal_auto_draft.set_auto(); return true; }
        bool b = false;
        if (parse_bool_val(b)) { opts.scattered.internal_auto_draft.set_value(b); return true; }
        return false;
    }
    if (qualified_key == "pass.kv.tiered_m3.pinned_scratch") {
        if (is_auto_str()) { opts.scattered.kv_pinned_scratch.set_auto(); return true; }
        bool b = false;
        if (parse_bool_val(b)) { opts.scattered.kv_pinned_scratch.set_value(b); return true; }
        return false;
    }
    if (qualified_key == "pass.moe.vram_policy.prefetch") {
        // Deprecated no-op option; warning already emitted by parser/merger.
        return true;
    }
    if (qualified_key == "pass.guard.device_placement.ngl") {
        if (std::holds_alternative<std::int64_t>(val)) {
            const auto n = std::get<std::int64_t>(val);
            if (n >= -1 && n <= 10000) {
                opts.n_gpu_layers = static_cast<std::int32_t>(n);
                if (source_files && !source_path.empty()) {
                    (*source_files)["n-gpu-layers"] = source_path;
                }
                return true;
            }
        }
        return false;
    }
    if (qualified_key == "pass.cap.joint_solver.capacity_config") {
        return true;
    }

    const auto aliases = find_legacy_aliases_by_target(qualified_key);
    for (const LegacyAliasEntry * alias : aliases) {
        if (!alias || alias->legacy_key.empty() || alias->legacy_key == "-fa") {
            continue;
        }
        const std::string flag = "--" + std::string(alias->legacy_key);
        const std::string lit = format_toml_scalar_for_legacy_option(val, qualified_key);
        if (lit.empty() && qualified_key != "obs.telemetry.slot_pool_stats_out" &&
            qualified_key != "pass.kv.disk_spill.dir") {
            continue;
        }
        if (lit.empty() && qualified_key == "obs.telemetry.slot_pool_stats_out") {
            opts.slot_pool.stats_out = std::string();
            return true;
        }
        if (lit.empty() && qualified_key == "pass.kv.disk_spill.dir") {
            opts.kv_disk_dir = std::string();
            return true;
        }
        if (opts.parse_option(flag, lit)) {
            // Clear matching explicit-auto guard when an explicit value wins in the same layer.
            if (qualified_key == "pass.cap.joint_solver.kv_b1_cpu_layers") opts.kv_b1_cpu_layers_auto = false;
            else if (qualified_key == "pass.kv.warm_cache.pages") opts.kv_b3_warm_pages_auto = false;
            else if (qualified_key == "pass.kv.tiered_m3.hot_pages") opts.kv_b3_hot_pages_auto = false;
            else if (qualified_key == "pass.kv.streaming_qsa.cs_tokens") opts.kv_streaming_cs_tokens_auto = false;
            else if (qualified_key == "pass.moe.paged_pool.slot_pool") opts.slot_pool_auto = false;
            else if (qualified_key == "pass.guard.hw_compat.uma_host_hs") opts.hetero_uma_host_hs_auto = false;
            else if (qualified_key == "pass.io.storage_engine.prefetch_direct") opts.prefetch_direct_auto = false;
            else if (qualified_key == "pass.kv.disk_spill.direct_io") opts.kv_spill_direct_io_auto = false;
            else if (qualified_key == "pass.kv.streaming_qsa.mode") opts.kv_streaming_auto = false;
            if (source_files && !source_path.empty()) {
                std::string canon(canonical_config_key(flag));
                if (canon.size() >= 2u && canon[0] == '-' && canon[1] == '-') {
                    canon.erase(0u, 2u);
                }
                (*source_files)[std::move(canon)] = source_path;
            }
            return true;
        }
    }
    return false;
}

void apply_pass_directive_to_options(PassId pass_id,
                                     bool is_enable,
                                     RuntimeOptions & opts,
                                     std::unordered_map<std::string, std::string> * source_files,
                                     const std::string & source_path) {
    auto record_src = [&](const char * canon_key) {
        if (source_files && !source_path.empty()) {
            (*source_files)[canon_key] = source_path;
        }
    };
    switch (pass_id) {
        case PassId::MoePagedPool:
            opts.scattered.ppr_experts.set_value(is_enable);
            break;
        case PassId::MoeColdCpu:
            opts.hetero_cold_cpu = is_enable ? HeteroColdCpuMode::always_on : HeteroColdCpuMode::off;
            record_src("hetero-cold-cpu");
            break;
        case PassId::MoeAsyncPipeline:
            if (!is_enable) {
                opts.async_overlap = AsyncOverlapMode::off;
                record_src("async-overlap");
            } else if (!opts.async_overlap.has_value() || *opts.async_overlap == AsyncOverlapMode::off) {
                opts.async_overlap = AsyncOverlapMode::auto_select;
                record_src("async-overlap");
            }
            break;
        case PassId::SchedSlotBatching:
            opts.slot_sched_expert_aware = is_enable ? "on" : "off";
            record_src("slot-sched-expert-aware");
            break;
        case PassId::SpecAutoSelect:
            if (!is_enable) {
                opts.spec_auto = "off";
                record_src("spec-auto");
            } else if (!opts.spec_auto.has_value() || *opts.spec_auto == "off") {
                opts.spec_auto = "auto";
                record_src("spec-auto");
            }
            break;
        case PassId::SpecRuntimeControl:
            if (!is_enable) {
                opts.spec_concurrency_gate = "off";
                opts.spec_adaptive_d = "off";
                record_src("spec-concurrency-gate");
                record_src("spec-adaptive-d");
            } else if (!opts.spec_concurrency_gate.has_value() || *opts.spec_concurrency_gate == "off") {
                opts.spec_concurrency_gate = "auto";
                record_src("spec-concurrency-gate");
            }
            break;
        case PassId::KvElasticTail:
            opts.kv_elastic_borrow = is_enable ? ElasticKvBorrowMode::on : ElasticKvBorrowMode::off;
            record_src("kv-elastic-borrow");
            break;
        case PassId::KvStreamingQsa:
            opts.kv_streaming = is_enable;
            opts.kv_streaming_auto = false;
            record_src("kv-streaming");
            break;
        case PassId::KvTieredM3:
            if (is_enable) {
                if (!opts.kv_offload_mode.has_value() || *opts.kv_offload_mode == KvOffloadMode::tier_a) {
                    opts.kv_offload_mode = KvOffloadMode::b2_paged;
                    record_src("kv-offload-mode");
                }
            } else {
                opts.kv_offload_mode = KvOffloadMode::tier_a;
                opts.kv_b2_sparse = false;
                opts.kv_b3_cold_dtype = KvB3ColdDtype::off;
                opts.kv_b3_warm_pages = 0u;
                opts.kv_b3_warm_lag1 = false;
                record_src("kv-offload-mode");
                record_src("kv-b2-sparse");
                record_src("kv-b3-cold-dtype");
                record_src("kv-b3-warm-pages");
                record_src("kv-b3-warm-lag1");
            }
            break;
        case PassId::KvWarmCache:
            if (!is_enable) {
                opts.kv_b3_warm_pages = 0u;
                opts.kv_b3_warm_lag1 = false;
                record_src("kv-b3-warm-pages");
                record_src("kv-b3-warm-lag1");
            }
            break;
        case PassId::KvDiskSpill:
            if (!is_enable) {
                opts.kv_disk_dir = std::string();
                record_src("kv-disk-dir");
            }
            break;
        default:
            break;
    }
}

void project_match_table_to_profile_spec(const TomlDocument & doc, ProfileMatchSpec & spec) {
    spec = ProfileMatchSpec{};
    spec.source_file = doc.source_path;
    const auto it = doc.tables.find("match");
    if (it == doc.tables.end()) {
        return;
    }
    for (const auto & kv : it->second) {
        const std::string & k = kv.first;
        const TomlValue & v = kv.second.value;
        if (k == "arch" && std::holds_alternative<std::string>(v)) {
            const std::string & s = std::get<std::string>(v);
            if (s != "*") {
                spec.arch = s;
            }
        } else if (k == "layers" && std::holds_alternative<std::int64_t>(v)) {
            const auto n = std::get<std::int64_t>(v);
            if (n > 0) spec.layers = static_cast<std::size_t>(n);
        } else if (k == "experts" && std::holds_alternative<std::int64_t>(v)) {
            const auto n = std::get<std::int64_t>(v);
            if (n >= 0) spec.experts = static_cast<std::size_t>(n);
        } else if (k == "topk" && std::holds_alternative<std::int64_t>(v)) {
            const auto n = std::get<std::int64_t>(v);
            if (n >= 0) spec.top_k = static_cast<std::size_t>(n);
        } else if (k == "backend" && std::holds_alternative<std::string>(v)) {
            spec.backend = parse_config_backend_preference("[match].backend", std::get<std::string>(v), false);
        } else if (k == "topology" && std::holds_alternative<std::string>(v)) {
            const std::string & s = std::get<std::string>(v);
            if (s == "weak_igpu") {
                spec.topology = DeviceTopologyClass::weak_igpu;
            } else {
                spec.topology = parse_device_topology_class(s);
            }
        } else if (k == "os" && std::holds_alternative<std::string>(v)) {
            spec.os = parse_config_match_os("[match].os", std::get<std::string>(v));
        } else if (k == "env" && std::holds_alternative<std::string>(v)) {
            const std::string & s = std::get<std::string>(v);
            if (s == "cpu") {
                spec.env_class = EnvClass::cpu_fallback;
            } else {
                spec.env_class = parse_config_env_class("[match].env", s);
            }
        }
    }
}

void project_toml_document_to_layered_options(const TomlDocument & doc,
                                              LayeredRuntimeOptions & target,
                                              ProfileMatchSpec * match_out) {
    if (match_out != nullptr) {
        project_match_table_to_profile_spec(doc, *match_out);
    }

    // 1. Project [plan] directives & preset base first (so explicit [pass.*] overrides win).
    if (const auto plan_it = doc.tables.find("plan"); plan_it != doc.tables.end()) {
        const auto & ptbl = plan_it->second;
        const auto em_it = ptbl.find("entry_mode");
        const auto ep_it = ptbl.find("entry_pass");
        const bool has_em = (em_it != ptbl.end() && std::holds_alternative<std::string>(em_it->second.value));
        const bool has_ep = (ep_it != ptbl.end() && std::holds_alternative<std::string>(ep_it->second.value));
        if (has_em) {
            const std::string & em = std::get<std::string>(em_it->second.value);
            target.options.entry_mode = em;
            target.source_files["entry-mode"] = doc.source_path;
            if (!has_ep) {
                target.options.entry_pass = (em == "manual") ? "entry.manual" : "entry.auto";
                target.source_files["entry-pass"] = doc.source_path;
            }
        }
        if (has_ep) {
            const std::string & ep = std::get<std::string>(ep_it->second.value);
            target.options.entry_pass = ep;
            target.source_files["entry-pass"] = doc.source_path;
            if (!has_em) {
                target.options.entry_mode = (ep == "entry.manual") ? "manual" : "auto";
                target.source_files["entry-mode"] = doc.source_path;
            }
        }
        if (const auto ao_it = ptbl.find("auto_opt");
            ao_it != ptbl.end() && std::holds_alternative<std::string>(ao_it->second.value)) {
            const std::string & s = std::get<std::string>(ao_it->second.value);
            target.options.auto_opt = parse_config_auto_opt("[plan].auto_opt", s);
            target.source_files["auto-opt"] = doc.source_path;
        }
        if (const auto se_it = ptbl.find("strict_exact");
            se_it != ptbl.end() && std::holds_alternative<bool>(se_it->second.value)) {
            target.options.strict_exact = std::get<bool>(se_it->second.value);
            target.source_files["strict-exact"] = doc.source_path;
        }
        if (const auto p_it = ptbl.find("passes");
            p_it != ptbl.end() && std::holds_alternative<std::vector<std::string>>(p_it->second.value)) {
            for (const std::string & tok : std::get<std::vector<std::string>>(p_it->second.value)) {
                if (tok == "exact") {
                    target.options.ppr_preset = PprPresetMode::exact;
                    target.options.plan_base_token = "exact";
                    target.source_files["ppr-preset"] = doc.source_path;
                    target.source_files["plan-base"] = doc.source_path;
                } else if (tok == "balanced") {
                    target.options.ppr_preset = PprPresetMode::balanced;
                    target.options.plan_base_token = "balanced";
                    target.source_files["ppr-preset"] = doc.source_path;
                    target.source_files["plan-base"] = doc.source_path;
                } else if (tok == "throughput") {
                    target.options.ppr_preset = PprPresetMode::throughput;
                    target.options.plan_base_token = "throughput";
                    target.source_files["ppr-preset"] = doc.source_path;
                    target.source_files["plan-base"] = doc.source_path;
                } else if (tok == "none") {
                    target.options.ppr_preset = PprPresetMode::none;
                    target.options.plan_base_token = "none";
                    target.source_files["ppr-preset"] = doc.source_path;
                    target.source_files["plan-base"] = doc.source_path;
                } else if (tok == "auto") {
                    target.options.ppr_preset = PprPresetMode::none;
                    target.options.plan_base_token = "auto";
                    target.source_files["ppr-preset"] = doc.source_path;
                    target.source_files["plan-base"] = doc.source_path;
                } else if (!tok.empty() && (tok[0] == '+' || tok[0] == '-')) {
                    const bool is_en = (tok[0] == '+');
                    if (const auto pid = parse_pass_id(std::string_view(tok).substr(1u))) {
                        apply_pass_directive_to_options(
                            *pid, is_en, target.options, &target.source_files, doc.source_path);
                    }
                }
            }
        }
    }

    // 2. Project all [pass.*] and [obs.telemetry] keys deterministically.
    std::vector<std::string> sorted_tables;
    sorted_tables.reserve(doc.tables.size());
    for (const auto & tkv : doc.tables) {
        if (tkv.first != "match" && tkv.first != "plan") {
            sorted_tables.push_back(tkv.first);
        }
    }
    std::sort(sorted_tables.begin(), sorted_tables.end());
    for (const std::string & tname : sorted_tables) {
        const auto & tbl = doc.tables.at(tname);
        std::vector<std::string> keys;
        keys.reserve(tbl.size());
        for (const auto & kv : tbl) {
            keys.push_back(kv.first);
        }
        std::sort(keys.begin(), keys.end());
        for (const std::string & k : keys) {
            const std::string qk = tname + "." + k;
            project_canonical_kv_to_options(
                qk, tbl.at(k).value, target.options, &target.source_files, doc.source_path);
        }
    }
}

void project_cli_passes_to_runtime_options(const CliPassesParseResult & parsed,
                                           RuntimeOptions & cli_opts) {
    if (parsed.meta_preset_base == "exact") {
        cli_opts.ppr_preset = PprPresetMode::exact;
        cli_opts.plan_base_token = "exact";
    } else if (parsed.meta_preset_base == "balanced") {
        cli_opts.ppr_preset = PprPresetMode::balanced;
        cli_opts.plan_base_token = "balanced";
    } else if (parsed.meta_preset_base == "throughput") {
        cli_opts.ppr_preset = PprPresetMode::throughput;
        cli_opts.plan_base_token = "throughput";
    } else if (parsed.meta_preset_base == "none") {
        cli_opts.ppr_preset = PprPresetMode::none;
        cli_opts.plan_base_token = "none";
    } else if (parsed.meta_preset_base == "auto") {
        cli_opts.ppr_preset = PprPresetMode::none;
        cli_opts.plan_base_token = "auto";
    }
    for (const auto & dir : parsed.directives) {
        apply_pass_directive_to_options(dir.pass_id, dir.is_enable, cli_opts, nullptr, "");
        const std::string table = std::string("pass.") + pass_id_name(dir.pass_id);
        for (const auto & tun : dir.tunings) {
            project_canonical_kv_to_options(
                table + "." + tun.key, tun.value, cli_opts, nullptr, "");
        }
    }
}

std::string first_error_diagnostic_message(const std::vector<ParseDiagnostic> & diags) {
    for (const auto & d : diags) {
        if (!d.is_warning) {
            return format_parse_diagnostic(d);
        }
    }
    return "configuration validation failed";
}

std::mutex & process_policy_state_mutex() {
    static std::mutex mu;
    return mu;
}

std::vector<std::string> & process_trusted_host_policy_files_store() {
    static std::vector<std::string> files;
    return files;
}

std::optional<std::string> & process_system_policy_override_store() {
    static std::optional<std::string> path_override;
    return path_override;
}

bool has_forbidden_cfg_policy_extension(std::string_view path) noexcept {
    if (path.size() < 4u) {
        return false;
    }
    const std::string_view tail = path.substr(path.size() - 4u);
    auto eq_ci = [](char a, char b) noexcept -> bool {
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
        return a == b;
    };
    return tail[0] == '.' && eq_ci(tail[1], 'c') && eq_ci(tail[2], 'f') && eq_ci(tail[3], 'g');
}

} // namespace

void set_process_trusted_host_policy_files(std::vector<std::string> paths) {
    std::lock_guard<std::mutex> lk(process_policy_state_mutex());
    process_trusted_host_policy_files_store() = std::move(paths);
}

std::vector<std::string> get_process_trusted_host_policy_files() {
    std::lock_guard<std::mutex> lk(process_policy_state_mutex());
    return process_trusted_host_policy_files_store();
}

void set_process_system_policy_path_override(std::optional<std::string> path_override) {
    std::lock_guard<std::mutex> lk(process_policy_state_mutex());
    process_system_policy_override_store() = std::move(path_override);
}

std::optional<std::string> get_process_system_policy_path_override() {
    std::lock_guard<std::mutex> lk(process_policy_state_mutex());
    return process_system_policy_override_store();
}

bool load_policy_files_into_merge_input(const PolicyLoadOptions & opts,
                                        ConfigMergeInput & mi,
                                        std::vector<ParseDiagnostic> & diags) {
    auto check_extension_ok = [&](const std::string & ppath) -> bool {
        if (has_forbidden_cfg_policy_extension(ppath)) {
            diags.push_back(ParseDiagnostic{
                ppath, 0u, 0u, "policy_invalid_extension",
                "flat .cfg policy files are rejected ('" + ppath + "'); policy files must use strict .toml",
                false});
            return false;
        }
        return true;
    };

    // 1. Default system policy (e.g. /etc/ppr/policy.toml or <SysDrive>\ProgramData\ppr\policy.toml).
    //    TrustedSystem ONLY when OS-level path/ownership/permission verification succeeds.
    std::string sys_policy_path;
    if (opts.system_policy_path_override.has_value()) {
        sys_policy_path = *opts.system_policy_path_override;
    } else if (const auto proc_ov = get_process_system_policy_path_override(); proc_ov.has_value()) {
        sys_policy_path = *proc_ov;
    } else {
        sys_policy_path = default_system_policy_path();
    }

    if (!sys_policy_path.empty()) {
        std::error_code ec;
        const std::filesystem::file_status st = std::filesystem::symlink_status(sys_policy_path, ec);
        if (ec) {
            if (ec != std::errc::no_such_file_or_directory) {
                diags.push_back(ParseDiagnostic{
                    sys_policy_path, 0u, 0u, "policy_system_stat_failed",
                    "failed to inspect system policy file '" + sys_policy_path + "': " + ec.message(),
                    false});
                return false;
            }
        } else if (std::filesystem::exists(st) || std::filesystem::is_symlink(st)) {
            if (!check_extension_ok(sys_policy_path)) {
                return false;
            }
            std::string raw_text;
            PolicySourceTrust trust = PolicySourceTrust::UntrustedUser;
            std::string trust_reason;
            if (!read_policy_file_with_trust_check(sys_policy_path, raw_text, trust, &trust_reason)) {
                diags.push_back(ParseDiagnostic{
                    sys_policy_path, 0u, 0u, "io_error",
                    "failed to open or read system policy file '" + sys_policy_path + "' (" + trust_reason + ")",
                    false});
                return false;
            }
            if (trust != PolicySourceTrust::TrustedSystem) {
                diags.push_back(ParseDiagnostic{
                    sys_policy_path, 0u, 0u, "system_policy_untrusted_tighten_only",
                    "system policy file '" + sys_policy_path + "' failed OS trust check (" +
                        trust_reason + "); applying as tighten-only UntrustedUser",
                    true});
                trust = PolicySourceTrust::UntrustedUser;
            }
            TomlDocument doc{};
            if (!parse_config_text(raw_text, sys_policy_path, ConfigFormat::StrictToml, doc, diags)) {
                return false;
            }
            mi.policy_docs.push_back(PolicyFileInput{std::move(doc), trust, sys_policy_path});
        }
    }

    // 2. Trusted host-passed policy files (controlled host/router API only; never populated by CLI flags).
    std::vector<std::string> host_files = get_process_trusted_host_policy_files();
    for (const auto & p : opts.trusted_host_policy_files) {
        if (std::find(host_files.begin(), host_files.end(), p) == host_files.end()) {
            host_files.push_back(p);
        }
    }
    for (const std::string & ppath : host_files) {
        if (!check_extension_ok(ppath)) {
            return false;
        }
        std::string raw_text;
        PolicySourceTrust file_trust = PolicySourceTrust::UntrustedUser;
        std::string trust_reason;
        if (!read_policy_file_with_trust_check(ppath, raw_text, file_trust, &trust_reason)) {
            diags.push_back(ParseDiagnostic{
                ppath, 0u, 0u, "io_error",
                "failed to open trusted host policy file '" + ppath + "'",
                false});
            return false;
        }
        TomlDocument doc{};
        if (!parse_config_text(raw_text, ppath, ConfigFormat::StrictToml, doc, diags)) {
            return false;
        }
        mi.policy_docs.push_back(PolicyFileInput{std::move(doc), PolicySourceTrust::TrustedHost, ppath});
    }

    // 3. Unprivileged CLI --ppr-policy-file entries: ALWAYS forced to PolicySourceTrust::UntrustedUser
    //    (strictly tighten-only regardless of file ownership or permissions!).
    for (const std::string & ppath : opts.cli_policy_files) {
        if (!check_extension_ok(ppath)) {
            return false;
        }
        std::string raw_text;
        PolicySourceTrust unused_trust = PolicySourceTrust::UntrustedUser;
        std::string trust_reason;
        if (!read_policy_file_with_trust_check(ppath, raw_text, unused_trust, &trust_reason)) {
            diags.push_back(ParseDiagnostic{
                ppath, 0u, 0u, "io_error",
                "failed to open policy file '" + ppath + "'",
                false});
            return false;
        }
        TomlDocument doc{};
        if (!parse_config_text(raw_text, ppath, ConfigFormat::StrictToml, doc, diags)) {
            return false;
        }
        mi.policy_docs.push_back(PolicyFileInput{std::move(doc), PolicySourceTrust::UntrustedUser, ppath});
    }
    return true;
}

ResolvedDesktopVramGuard resolve_authorized_device_desktop_guard(
    const ResolvedRuntimeConfig & rt_cfg,
    const DeviceInfo & dev_info,
    const DeviceDisplayProbe & dev_probe,
    std::int32_t logical_device_idx,
    std::uint64_t custom_headroom_bytes,
    std::optional<std::uint64_t> * out_authorized_uma_cap_d,
    std::optional<std::uint64_t> * out_uma_reserved_floor,
    AuthorizedDeviceBudgetSnapshot * out_budget_snapshot) {
    if (out_authorized_uma_cap_d) {
        out_authorized_uma_cap_d->reset();
    }
    if (out_uma_reserved_floor) {
        out_uma_reserved_floor->reset();
    }
    if (out_budget_snapshot) {
        *out_budget_snapshot = AuthorizedDeviceBudgetSnapshot{};
    }
    if (!rt_cfg.has_authorized_desktop_policy) {
        return resolve_device_desktop_vram_guard(rt_cfg.desktop_vram_guard, dev_probe, custom_headroom_bytes);
    }

    const std::string probe_cid = !dev_probe.stable_device_id.empty()
        ? canonicalize_stable_device_id(dev_probe.stable_device_id)
        : canonicalize_stable_device_id(dev_info.pci_bus_id);

    const ResolvedRuntimeConfig::AuthorizedDeviceGuard * matched = nullptr;
    if (!probe_cid.empty()) {
        // Strict stable_device_id matching: when queried device carries a non-empty stable ID,
        // NEVER fall back to logical device_idx matching (prevents stale headless authorization
        // from migrating onto a hotplugged/reordered active display GPU!).
        for (const auto & entry : rt_cfg.authorized_device_guards) {
            if (!entry.stable_device_id.empty() &&
                stable_device_ids_match(entry.stable_device_id, probe_cid)) {
                matched = &entry;
                break;
            }
        }
    } else if (logical_device_idx >= 0) {
        // Only fall back to logical index when BOTH sides genuinely lack a stable_device_id.
        for (const auto & entry : rt_cfg.authorized_device_guards) {
            if (entry.stable_device_id.empty() && entry.device_idx == logical_device_idx) {
                matched = &entry;
                break;
            }
        }
    }
    if (!matched) {
        // Conservative fallback under active policy: never allow unverified raw off on Active/Unknown devices.
        const DesktopVramGuardMode safe_mode =
            (rt_cfg.desktop_vram_guard == DesktopVramGuardMode::off && dev_probe.requires_default_protection())
                ? DesktopVramGuardMode::auto_detect
                : rt_cfg.desktop_vram_guard;
        return resolve_device_desktop_vram_guard(safe_mode, dev_probe, custom_headroom_bytes);
    }

    if (out_budget_snapshot) {
        out_budget_snapshot->matched = true;
        out_budget_snapshot->mem_pool_id = matched->mem_pool_id;
        out_budget_snapshot->is_unified_memory = matched->is_unified_memory;
        out_budget_snapshot->has_authorized_pool_cap_d = matched->has_authorized_pool_cap_d;
        out_budget_snapshot->authorized_pool_cap_d_bytes = matched->authorized_pool_cap_d_bytes;
        out_budget_snapshot->authorized_device_cap_d_bytes = matched->authorized_device_cap_d_bytes;
        out_budget_snapshot->pool_committed_bytes = matched->pool_committed_bytes;
        out_budget_snapshot->pool_remaining_bytes = matched->pool_remaining_bytes;
        out_budget_snapshot->uma_reserved_floor_bytes = matched->uma_reserved_floor_bytes;
        out_budget_snapshot->cgroup_reserved_floor_bytes = matched->cgroup_reserved_floor_bytes;
        out_budget_snapshot->sample_epoch = matched->sample_epoch;
        out_budget_snapshot->explicit_max_pct = matched->explicit_max_pct;
        out_budget_snapshot->model_weights_already_in_baseline = matched->model_weights_already_in_baseline;
    }

    if (matched->is_unified_memory && matched->has_authorized_pool_cap_d) {
        if (out_authorized_uma_cap_d) {
            *out_authorized_uma_cap_d = matched->authorized_pool_cap_d_bytes;
        }
        if (out_uma_reserved_floor) {
            // Preserve exact domain-separated host vs. cgroup reserve protection for 4-argument
            // compute_uma_post_model_remaining_bytes() callers when running under an active cgroup limit.
            std::uint64_t eff_floor = matched->uma_reserved_floor_bytes;
            if (matched->cgroup_reserved_floor_bytes.has_value()) {
                const HostMemory live_host = inspect_host_memory();
                if (live_host.cgroup_available.has_value()) {
                    const std::uint64_t h_avail = live_host.available.value_or(0ULL);
                    const std::uint64_t c_avail = *live_host.cgroup_available;
                    const std::uint64_t h_rem = (h_avail > matched->uma_reserved_floor_bytes)
                        ? (h_avail - matched->uma_reserved_floor_bytes)
                        : 0ULL;
                    const std::uint64_t c_rem = (c_avail > *matched->cgroup_reserved_floor_bytes)
                        ? (c_avail - *matched->cgroup_reserved_floor_bytes)
                        : 0ULL;
                    const std::uint64_t min_avail = (h_avail > 0ULL) ? std::min(h_avail, c_avail) : c_avail;
                    const std::uint64_t min_rem = (h_avail > 0ULL) ? std::min(h_rem, c_rem) : c_rem;
                    eff_floor = (min_avail > min_rem) ? (min_avail - min_rem) : 0ULL;
                }
            }
            *out_uma_reserved_floor = eff_floor;
        }
    }

    const DesktopVramGuardMode effective_mode = matched->gui_delta_active
        ? DesktopVramGuardMode::always_on
        : DesktopVramGuardMode::off;
    const std::uint64_t eff_custom = (custom_headroom_bytes > 0ULL)
        ? custom_headroom_bytes
        : (matched->gui_delta_active && matched->gui_delta_bytes > 0ULL ? matched->gui_delta_bytes : 0ULL);
    return resolve_device_desktop_vram_guard(effective_mode, dev_probe, eff_custom);
}

bool materialize_runtime_layers_for_snapshot(RuntimeConfigLayers & layers,
                                             const MatchSnapshot & snapshot,
                                             std::vector<ParseDiagnostic> * out_diags) {
    std::vector<ParseDiagnostic> local_diags;
    std::vector<ParseDiagnostic> & diags = out_diags ? *out_diags : local_diags;

    // Recompute syntax mode strictly from CLI --ppr-passes/--ppr-entry-mode/--ppr-entry-pass,
    // explicit --config files, and MATCHED --config-dir files (never from skipped directory entries).
    layers.has_toml_or_pass_syntax =
        layers.cli_passes_expr.has_value() ||
        layers.cli_entry_mode.has_value() ||
        layers.cli_entry_pass.has_value();
    layers.has_deferred_config_dir_matches = false;

    ConfigMergeInput mi{};
    mi.explicit_match_snapshot = snapshot;
    mi.env_vars = collect_runtime_ppr_env_map();
    mi.cli_passes_expr = layers.cli_passes_expr;
    mi.cli_entry_mode = layers.cli_entry_mode;
    mi.cli_entry_pass = layers.cli_entry_pass;
    mi.cli_legacy_options = layers.cli_legacy_options;
    mi.legacy_entrypoint_compat = !layers.has_toml_or_pass_syntax;

    layers.config_dir = LayeredRuntimeOptions{};
    layers.rule_load = LayeredRuntimeOptions{};
    layers.config_dir_skipped_files.clear();
    layers.config_warnings.clear();
    layers.loaded_files.clear();

    // 0. Load default system policy, controlled trusted-host policies, and unprivileged CLI policies.
    PolicyLoadOptions pol_opts{};
    pol_opts.cli_policy_files = layers.policy_file_paths;
    pol_opts.trusted_host_policy_files = layers.trusted_host_policy_files;
    pol_opts.system_policy_path_override = layers.system_policy_path_override;
    if (!load_policy_files_into_merge_input(pol_opts, mi, diags)) {
        return false;
    }

    // 1. Evaluate --config-dir once against the frozen MatchSnapshot:
    //    matching files merge in strict ASCII lex order; non-matching files skip with audit reason.
    if (!layers.config_dir_path.empty()) {
        ConfigDirLoadResult dir_res{};
        if (!load_config_dir(layers.config_dir_path, snapshot, dir_res, diags)) {
            return false;
        }
        for (const auto & a : dir_res.audit) {
            if (!a.matched) {
                layers.config_dir_skipped_files.push_back(a.path + ": " + a.skip_reason);
            } else {
                layers.loaded_files.push_back(a.path);
            }
        }
        for (const auto & doc : dir_res.matched_docs) {
            if (doc.detected_format == ConfigFormat::StrictToml) {
                layers.has_toml_or_pass_syntax = true;
                mi.legacy_entrypoint_compat = false;
                project_toml_document_to_layered_options(doc, layers.config_dir, nullptr);
            } else {
                load_config_file(doc.source_path, [&](std::string_view k, std::string_view v) {
                    return layers.config_dir.parse_option_from_file(k, v, doc.source_path);
                }, nullptr);
            }
        }
        mi.config_dir_docs = std::move(dir_res.matched_docs);
        mi.config_dir_skipped_files = layers.config_dir_skipped_files;
    }

    // 2. Load explicit --config files (fail-closed on any [match] mismatch against snapshot).
    layers.files = LayeredRuntimeOptions{};
    layers.profile_matches.clear();
    for (const std::string & fstr : layers.explicit_config_paths) {
        TomlDocument doc{};
        if (!parse_config_file(fstr, doc, diags)) {
            return false;
        }
        ProfileMatchSpec match_spec{};
        if (doc.detected_format == ConfigFormat::StrictToml) {
            layers.has_toml_or_pass_syntax = true;
            mi.legacy_entrypoint_compat = false;
            project_toml_document_to_layered_options(doc, layers.files, &match_spec);
        } else {
            load_config_file(fstr, [&](std::string_view k, std::string_view v) {
                return layers.files.parse_option_from_file(k, v, fstr);
            }, &match_spec);
        }
        if (!match_spec.empty()) {
            layers.profile_matches.push_back(std::move(match_spec));
        }
        layers.loaded_files.push_back(fstr);
        mi.explicit_config_docs.push_back(std::move(doc));
    }

    // 3. Re-project CLI legacy options, --ppr-passes, and entry flags cleanly (prevents stale state across reloads).
    if (!layers.cli_legacy_options.empty() || layers.cli_passes_expr.has_value() ||
        layers.cli_entry_mode.has_value() || layers.cli_entry_pass.has_value()) {
        layers.cli = RuntimeOptions{};
        for (const auto & kv : layers.cli_legacy_options) {
            (void) layers.cli.parse_option(kv.first, kv.second);
        }
        if (layers.cli_passes_expr.has_value()) {
            CliPassesParseResult parsed_passes{};
            if (!parse_cli_passes_shortcut(*layers.cli_passes_expr, parsed_passes, diags)) {
                return false;
            }
            project_cli_passes_to_runtime_options(parsed_passes, layers.cli);
        }
        if (layers.cli_entry_mode.has_value()) {
            layers.cli.entry_mode = layers.cli_entry_mode;
        }
        if (layers.cli_entry_pass.has_value()) {
            layers.cli.entry_pass = layers.cli_entry_pass;
        }
    }

    // 4. Run unified multi-layer precedence merge into authoritative RequestedConfig.
    auto req = std::make_shared<RequestedConfig>();
    if (!merge_config_layers(mi, *req, diags)) {
        return false;
    }
    if (layers.hot_switch_api_cli_explicit) {
        req->hot_switch_api = layers.hot_switch_api_cli;
        req->hot_switch_api_explicit = true;
        req->hot_switch_api_source = ValueSource::Cli;
    }
    if (layers.hot_switch_api_startup_decided) {
        const bool merged_hs = req->hot_switch_api;
        if (merged_hs != layers.hot_switch_api_routes_mounted) {
            if (merged_hs && !layers.hot_switch_api_routes_mounted) {
                layers.config_warnings.push_back(
                    "[ppr-cfg] [plan].hot_switch_api = true matched only in a deferred --config-dir [match] file "
                    "after HTTP bind; /ppr/v1/* routes remain unmounted (process-level startup option)");
            } else {
                layers.config_warnings.push_back(
                    "[ppr-cfg] [plan].hot_switch_api = false in a deferred --config-dir [match] file "
                    "cannot unmount already-bound /ppr/v1/* routes (process-level startup option)");
            }
            req->hot_switch_api = layers.hot_switch_api_routes_mounted;
        }
    }
    for (const auto & d : diags) {
        if (d.is_warning) {
            layers.config_warnings.push_back(format_parse_diagnostic(d));
        }
    }
    layers.requested_config = std::move(req);
    return true;
}

bool project_load_rules_to_runtime_layers(const RequestedConfig & effective_req,
                                          RuntimeConfigLayers & layers) {
    layers.rule_load = LayeredRuntimeOptions{};
    LayeredRuntimeOptions rule_layer{};
    bool projected_any = false;

    // 1. Project load-stage pass enable/disable directives first (sorted by PassId via std::map).
    for (const auto & kv : effective_req.pass_directive_provenance) {
        if (kv.second.source != ValueSource::RuleLoad) {
            continue;
        }
        apply_pass_directive_to_options(
            kv.first, kv.second.is_enable, rule_layer.options,
            &rule_layer.source_files, kv.second.source_file);
        projected_any = true;
    }

    // 2. Index exact typed TomlValue entries from compiled load-stage rules so [rule.set.*]
    //    assignments project with exact types (Int64, Float64, Bool, ByteSize, Lists, etc.).
    std::map<std::pair<std::string, std::string>, const TomlValue *> rule_values;
    for (const auto & r : effective_req.rules) {
        if (r.stage != RuleStage::Load) {
            continue;
        }
        const std::string tag = "rule:" + r.name;
        for (const auto & sp : r.set_params) {
            const std::string qk = "pass." + sp.pass_name + "." + sp.key;
            rule_values[{tag, qk}] = &sp.value;
        }
    }

    std::vector<std::string> sorted_keys;
    sorted_keys.reserve(effective_req.field_intents.size());
    for (const auto & kv : effective_req.field_intents) {
        if (kv.second.source == ValueSource::RuleLoad &&
            kv.second.intent_state != ValueIntentState::Unset) {
            sorted_keys.push_back(kv.first);
        }
    }
    std::sort(sorted_keys.begin(), sorted_keys.end());

    for (const std::string & qk : sorted_keys) {
        const auto & prov = effective_req.field_intents.at(qk);
        TomlValue fallback_val{prov.resolved_literal};
        const TomlValue * val_ptr = &fallback_val;
        if (const auto vit = rule_values.find({prov.reason, qk}); vit != rule_values.end()) {
            val_ptr = vit->second;
        }
        if (project_canonical_kv_to_options(
                qk, *val_ptr, rule_layer.options, &rule_layer.source_files, prov.source_file)) {
            projected_any = true;
        }
    }

    if (!projected_any) {
        return false;
    }

    // Store RuleLoad in its dedicated layer (Default < AutoPreset < Env < RuleLoad < ConfigDir < File < Cli)
    // so parent-child suppression and provenance remain exact across all 7 precedence layers.
    layers.rule_load = std::move(rule_layer);
    return true;
}

bool is_hot_switch_api_enabled(const RuntimeConfigLayers & layers) noexcept {
    if (layers.hot_switch_api_cli_explicit) {
        return layers.hot_switch_api_cli;
    }
    return layers.requested_config != nullptr && layers.requested_config->hot_switch_api;
}

ResolvedRuntimeConfig resolve_server_runtime_config(const AutoPresetContext & auto_ctx,
                                                    bool resolve_io_backend) {
    RuntimeConfigLayers layers;
    bool has_layers = false;
    {
        std::lock_guard<std::mutex> lk(server_runtime_layers_mu());
        has_layers = server_runtime_layers_set_flag();
        if (has_layers) {
            layers = server_runtime_layers_store();
        }
    }
    if (!has_layers) {
        return resolve_runtime_config(RuntimeConfigLayers{}, auto_ctx, resolve_io_backend);
    }
    return resolve_runtime_config(layers, auto_ctx, resolve_io_backend);
}

ResolvedRuntimeConfig resolve_server_runtime_config(bool resolve_io_backend) {
    AutoPresetContext auto_ctx;
    auto_ctx.enabled = false;
    return resolve_server_runtime_config(auto_ctx, resolve_io_backend);
}

void validate_server_profile_matches(const ProfileValidationContext & ctx) {
    std::vector<ProfileMatchSpec> matches;
    {
        std::lock_guard<std::mutex> lk(server_runtime_layers_mu());
        if (!server_runtime_layers_set_flag()) {
            return;
        }
        matches = server_runtime_layers_store().profile_matches;
    }
    if (!matches.empty()) {
        validate_profile_matches(matches, ctx);
    }
}

PprCliPreprocessResult preprocess_ppr_cli_args(int argc, char ** argv, bool apply_server_layers) {
    PprCliPreprocessResult res;
    res.filtered_argv.reserve(static_cast<std::size_t>(argc > 0 ? argc : 0) + 1);
    if (argc > 0 && argv != nullptr) {
        res.filtered_argv.push_back(argv[0]);
    }

    bool has_cli_preset = false;
    std::string cli_preset;
    std::vector<std::string> config_files;
    std::vector<std::string> policy_files;
    std::string config_dir;
    bool has_cli_slot_sched = false;
    std::string cli_slot_sched;
    bool has_cli_pinned_sync = false;
    std::string cli_pinned_sync;
    bool has_cli_spec_auto = false;
    std::string cli_spec_auto;
    bool has_cli_spec_concurrency_gate = false;
    std::string cli_spec_concurrency_gate;
    bool has_cli_mixed_batch_prefill_cap = false;
    std::string cli_mixed_batch_prefill_cap;
    bool has_cli_desktop_vram_headroom_tier = false;
    std::string cli_desktop_vram_headroom_tier;
    std::vector<std::string> cli_desktop_vram_headroom_tier_vals;
    bool has_cli_profile_match_os = false;
    std::string cli_profile_match_os;
    std::vector<std::string> cli_profile_match_os_vals;
    bool has_cli_passes = false;
    std::string cli_passes;
    bool has_cli_entry_mode = false;
    std::string cli_entry_mode;
    bool has_cli_entry_pass = false;
    std::string cli_entry_pass;
    bool has_dump_recipe = false;
    std::string dump_recipe_path;
    bool has_dump_plan_json = false;
    std::string dump_plan_json_path;
    bool dry_run = false;
    bool has_cli_hot_switch_api = false;
    bool cli_hot_switch_api = false;
    bool has_internal_load_epoch = false;
    std::string internal_load_epoch_str;

    auto extract_flag_value = [&](int & i, std::string_view arg, std::string_view name,
                                  bool & seen, std::string & dst) -> bool {
        if (arg == name) {
            if (i + 1 >= argc || argv[i + 1] == nullptr) {
                throw Error(Failure::invalid_group, std::string(name) + " requires a value");
            }
            seen = true;
            dst = argv[++i];
            return true;
        }
        const std::string eq = std::string(name) + "=";
        if (arg.rfind(eq, 0) == 0) {
            seen = true;
            dst = std::string(arg.substr(eq.size()));
            return true;
        }
        return false;
    };

    auto extract_optional_path_flag = [&](int & i, std::string_view arg, std::string_view name,
                                          bool & seen, std::string & dst) -> bool {
        if (arg == name) {
            seen = true;
            if (i + 1 < argc && argv[i + 1] != nullptr) {
                const std::string_view next(argv[i + 1]);
                if (next == "-" || (!next.empty() && next.front() != '-')) {
                    dst = std::string(next);
                    ++i;
                    return true;
                }
            }
            dst = "-";
            return true;
        }
        const std::string eq = std::string(name) + "=";
        if (arg.rfind(eq, 0) == 0) {
            seen = true;
            const std::string val(arg.substr(eq.size()));
            dst = val.empty() ? "-" : val;
            return true;
        }
        return false;
    };

    for (int i = 1; i < argc; ++i) {
        if (argv[i] == nullptr) {
            continue;
        }
        const std::string_view arg(argv[i]);
        if (arg == "--") {
            for (int j = i; j < argc; ++j) {
                res.filtered_argv.push_back(argv[j]);
            }
            break;
        }
        if (arg == "-h" || arg == "--help") {
            res.help_requested = true;
            res.filtered_argv.push_back(argv[i]);
            continue;
        }
        if (arg == "--ppr-preset" || arg.rfind("--ppr-preset=", 0) == 0) {
            extract_flag_value(i, arg, "--ppr-preset", has_cli_preset, cli_preset);
            continue;
        }
        if (arg == "--ppr-passes" || arg.rfind("--ppr-passes=", 0) == 0) {
            extract_flag_value(i, arg, "--ppr-passes", has_cli_passes, cli_passes);
            continue;
        }
        if (arg == "--ppr-entry-mode" || arg.rfind("--ppr-entry-mode=", 0) == 0) {
            extract_flag_value(i, arg, "--ppr-entry-mode", has_cli_entry_mode, cli_entry_mode);
            continue;
        }
        if (arg == "--ppr-entry-pass" || arg.rfind("--ppr-entry-pass=", 0) == 0) {
            extract_flag_value(i, arg, "--ppr-entry-pass", has_cli_entry_pass, cli_entry_pass);
            continue;
        }
        if (arg == "--ppr-dump-recipe" || arg.rfind("--ppr-dump-recipe=", 0) == 0) {
            extract_optional_path_flag(i, arg, "--ppr-dump-recipe", has_dump_recipe, dump_recipe_path);
            continue;
        }
        if (arg == "--ppr-dump-plan-json" || arg.rfind("--ppr-dump-plan-json=", 0) == 0) {
            extract_optional_path_flag(i, arg, "--ppr-dump-plan-json", has_dump_plan_json, dump_plan_json_path);
            continue;
        }
        if (arg == "--ppr-dry-run") {
            dry_run = true;
            continue;
        }
        if (arg == "--ppr-hot-switch-api") {
            has_cli_hot_switch_api = true;
            cli_hot_switch_api = true;
            continue;
        }
        if (arg.rfind("--ppr-hot-switch-api=", 0) == 0) {
            const std::string val(arg.substr(21));
            has_cli_hot_switch_api = true;
            if (val == "1" || val == "true" || val == "on") {
                cli_hot_switch_api = true;
            } else if (val == "0" || val == "false" || val == "off") {
                cli_hot_switch_api = false;
            } else {
                throw Error(Failure::invalid_group,
                            "invalid --ppr-hot-switch-api='" + val + "' (expected true|false|on|off|1|0)");
            }
            continue;
        }
        if (arg == "--ppr-internal-load-epoch" || arg.rfind("--ppr-internal-load-epoch=", 0) == 0) {
            if (has_internal_load_epoch) {
                throw Error(Failure::invalid_group,
                            "duplicate --ppr-internal-load-epoch argument is not allowed");
            }
            extract_flag_value(i, arg, "--ppr-internal-load-epoch", has_internal_load_epoch, internal_load_epoch_str);
            continue;
        }
        if (arg == "--config" || arg.rfind("--config=", 0) == 0) {
            bool seen = false;
            std::string val;
            extract_flag_value(i, arg, "--config", seen, val);
            if (val.empty()) {
                throw Error(Failure::invalid_group, "--config requires a non-empty file path");
            }
            config_files.push_back(std::move(val));
            continue;
        }
        if (arg == "--ppr-policy-file" || arg.rfind("--ppr-policy-file=", 0) == 0) {
            bool seen = false;
            std::string val;
            extract_flag_value(i, arg, "--ppr-policy-file", seen, val);
            if (val.empty()) {
                throw Error(Failure::invalid_group, "--ppr-policy-file requires a non-empty file path");
            }
            policy_files.push_back(std::move(val));
            continue;
        }
        if (arg == "--config-dir" || arg.rfind("--config-dir=", 0) == 0) {
            bool seen = false;
            extract_flag_value(i, arg, "--config-dir", seen, config_dir);
            if (config_dir.empty()) {
                throw Error(Failure::invalid_group, "--config-dir requires a non-empty directory path");
            }
            continue;
        }
        if (arg == "--slot-sched-expert-aware" || arg.rfind("--slot-sched-expert-aware=", 0) == 0) {
            extract_flag_value(i, arg, "--slot-sched-expert-aware", has_cli_slot_sched, cli_slot_sched);
            continue;
        }
        if (arg == "--pinned-sync" || arg.rfind("--pinned-sync=", 0) == 0) {
            extract_flag_value(i, arg, "--pinned-sync", has_cli_pinned_sync, cli_pinned_sync);
            continue;
        }
        if (arg == "--spec-auto" || arg.rfind("--spec-auto=", 0) == 0) {
            extract_flag_value(i, arg, "--spec-auto", has_cli_spec_auto, cli_spec_auto);
            continue;
        }
        if (arg == "--spec-concurrency-gate" || arg.rfind("--spec-concurrency-gate=", 0) == 0) {
            extract_flag_value(i, arg, "--spec-concurrency-gate",
                               has_cli_spec_concurrency_gate, cli_spec_concurrency_gate);
            continue;
        }
        if (arg == "--mixed-batch-prefill-cap" || arg.rfind("--mixed-batch-prefill-cap=", 0) == 0) {
            extract_flag_value(i, arg, "--mixed-batch-prefill-cap",
                               has_cli_mixed_batch_prefill_cap, cli_mixed_batch_prefill_cap);
            continue;
        }
        if (arg == "--desktop-vram-headroom-tier" || arg.rfind("--desktop-vram-headroom-tier=", 0) == 0) {
            bool got_val = false;
            std::string raw_val;
            extract_flag_value(i, arg, "--desktop-vram-headroom-tier", got_val, raw_val);
            if (got_val) {
                cli_desktop_vram_headroom_tier_vals.push_back(std::move(raw_val));
            }
            continue;
        }
        if (arg == "--profile-match-os" || arg.rfind("--profile-match-os=", 0) == 0) {
            bool got_val = false;
            std::string raw_val;
            extract_flag_value(i, arg, "--profile-match-os", got_val, raw_val);
            if (got_val) {
                cli_profile_match_os_vals.push_back(std::move(raw_val));
            }
            continue;
        }
        res.filtered_argv.push_back(argv[i]);
        // Skip the value token of upstream two-token flags (e.g. --alias --config, --prompt --spec-auto)
        // so arbitrary flag values are never hijacked by PPR CLI extraction.
        if (cli_option_takes_separate_value(arg) && i + 1 < argc) {
            res.filtered_argv.push_back(argv[++i]);
        }
    }
    res.filtered_argv.push_back(nullptr);

    if (res.help_requested) {
        return res;
    }

    reject_retired_runtime_cli_args(argc, argv);
    reject_retired_runtime_env();

    if (has_dump_recipe && has_dump_plan_json &&
        (dump_recipe_path.empty() || dump_recipe_path == "-") &&
        (dump_plan_json_path.empty() || dump_plan_json_path == "-")) {
        throw Error(Failure::invalid_group,
                    "cli_same_tier_conflict: cannot write both --ppr-dump-recipe and "
                    "--ppr-dump-plan-json to stdout simultaneously; specify a file path for at least one");
    }

    auto & layers = res.layers;
    layers.dry_run = dry_run;
    layers.dump_recipe_requested = has_dump_recipe;
    layers.dump_recipe_path = dump_recipe_path;
    layers.dump_plan_json_requested = has_dump_plan_json;
    layers.dump_plan_json_path = dump_plan_json_path;
    layers.hot_switch_api_cli_explicit = has_cli_hot_switch_api;
    layers.hot_switch_api_cli = cli_hot_switch_api;
    if (has_internal_load_epoch) {
        if (internal_load_epoch_str.empty()) {
            throw Error(Failure::invalid_group, "--ppr-internal-load-epoch requires a positive integer");
        }
        std::uint64_t parsed_epoch = 0u;
        for (char c : internal_load_epoch_str) {
            if (c < '0' || c > '9') {
                throw Error(Failure::invalid_group,
                            "invalid --ppr-internal-load-epoch='" + internal_load_epoch_str + "'");
            }
            const std::uint64_t digit = static_cast<std::uint64_t>(c - '0');
            if (parsed_epoch > (std::numeric_limits<std::uint64_t>::max() - digit) / 10u) {
                throw Error(Failure::invalid_group,
                            "overflow in --ppr-internal-load-epoch='" + internal_load_epoch_str + "'");
            }
            parsed_epoch = parsed_epoch * 10u + digit;
        }
        if (parsed_epoch == 0u) {
            throw Error(Failure::invalid_group, "--ppr-internal-load-epoch must be >= 1");
        }
        constexpr std::uint64_t kMaxSafeInternalEpoch =
            std::numeric_limits<std::uint64_t>::max() - 1024u;
        if (parsed_epoch >= kMaxSafeInternalEpoch) {
            throw Error(Failure::invalid_group,
                        "--ppr-internal-load-epoch exceeds safe monotonic headroom limit");
        }
        layers.internal_model_load_epoch = parsed_epoch;
    }
    layers.explicit_config_paths = config_files;
    layers.policy_file_paths = policy_files;

    res.dry_run = dry_run;
    res.dump_recipe_requested = has_dump_recipe;
    res.dump_recipe_path = dump_recipe_path;
    res.dump_plan_json_requested = has_dump_plan_json;
    res.dump_plan_json_path = dump_plan_json_path;

    std::vector<ParseDiagnostic> diags;
    CliPassesParseResult parsed_cli_passes{};
    if (has_cli_passes) {
        if (!parse_cli_passes_shortcut(cli_passes, parsed_cli_passes, diags)) {
            throw Error(Failure::invalid_group, first_error_diagnostic_message(diags));
        }
        layers.cli_passes_expr = cli_passes;
        layers.has_toml_or_pass_syntax = true;
        res.cli_passes_expr = cli_passes;
    }
    if (has_cli_entry_mode) {
        if (cli_entry_mode != "auto" && cli_entry_mode != "manual") {
            throw Error(Failure::invalid_group,
                        "invalid_value_type: invalid --ppr-entry-mode='" + cli_entry_mode +
                        "' (expected auto or manual)");
        }
        layers.cli_entry_mode = cli_entry_mode;
        layers.cli.entry_mode = cli_entry_mode;
        layers.has_toml_or_pass_syntax = true;
    }
    if (has_cli_entry_pass) {
        if (!is_registered_entry_pass(cli_entry_pass)) {
            throw Error(Failure::invalid_group,
                        "unknown_entry_pass: unrecognized --ppr-entry-pass='" + cli_entry_pass +
                        "' (built-in entry passes: \"entry.auto\", \"entry.manual\")");
        }
        layers.cli_entry_pass = cli_entry_pass;
        layers.cli.entry_pass = cli_entry_pass;
        layers.has_toml_or_pass_syntax = true;
    }

    if (has_cli_preset) {
        if (cli_preset.empty()) {
            throw Error(Failure::invalid_group,
                        "invalid --ppr-preset='' (expected exact, balanced, or throughput)");
        }
        layers.cli.ppr_preset = parse_config_ppr_preset("--ppr-preset", cli_preset);
        layers.cli_legacy_options.emplace_back("--ppr-preset", cli_preset);
    }
    if (has_cli_slot_sched) {
        if (cli_slot_sched.empty()) {
            throw Error(Failure::invalid_group,
                        "invalid --slot-sched-expert-aware='' (expected auto, on, or off)");
        }
        if (!layers.cli.parse_option("--slot-sched-expert-aware", cli_slot_sched)) {
            throw Error(Failure::invalid_group,
                        "invalid --slot-sched-expert-aware='" + cli_slot_sched + "'");
        }
        layers.cli_legacy_options.emplace_back("--slot-sched-expert-aware", cli_slot_sched);
    }
    if (has_cli_pinned_sync) {
        if (cli_pinned_sync.empty()) {
            throw Error(Failure::invalid_group,
                        "invalid --pinned-sync='' (expected 0|1|on|off|true|false)");
        }
        if (!layers.cli.parse_option("--pinned-sync", cli_pinned_sync)) {
            throw Error(Failure::invalid_group,
                        "invalid --pinned-sync='" + cli_pinned_sync + "'");
        }
        layers.cli_legacy_options.emplace_back("--pinned-sync", cli_pinned_sync);
    }
    if (has_cli_spec_auto) {
        if (cli_spec_auto.empty()) {
            throw Error(Failure::invalid_group,
                        "invalid --spec-auto='' (expected off, auto, or on)");
        }
        if (!layers.cli.parse_option("--spec-auto", cli_spec_auto)) {
            throw Error(Failure::invalid_group,
                        "invalid --spec-auto='" + cli_spec_auto + "'");
        }
        layers.cli_legacy_options.emplace_back("--spec-auto", cli_spec_auto);
    }
    if (has_cli_spec_concurrency_gate) {
        if (cli_spec_concurrency_gate.empty()) {
            throw Error(Failure::invalid_group,
                        "invalid --spec-concurrency-gate='' (expected auto, on, or off)");
        }
        if (!layers.cli.parse_option("--spec-concurrency-gate", cli_spec_concurrency_gate)) {
            throw Error(Failure::invalid_group,
                        "invalid --spec-concurrency-gate='" + cli_spec_concurrency_gate + "'");
        }
        layers.cli_legacy_options.emplace_back("--spec-concurrency-gate", cli_spec_concurrency_gate);
    }
    if (has_cli_mixed_batch_prefill_cap) {
        if (cli_mixed_batch_prefill_cap.empty()) {
            throw Error(Failure::invalid_group,
                        "invalid --mixed-batch-prefill-cap='' (expected auto, off, or positive integer)");
        }
        if (!layers.cli.parse_option("--mixed-batch-prefill-cap", cli_mixed_batch_prefill_cap)) {
            throw Error(Failure::invalid_group,
                        "invalid --mixed-batch-prefill-cap='" + cli_mixed_batch_prefill_cap + "'");
        }
        layers.cli_legacy_options.emplace_back("--mixed-batch-prefill-cap", cli_mixed_batch_prefill_cap);
    }
    if (!cli_desktop_vram_headroom_tier_vals.empty()) {
        std::string canonical_tier;
        for (const auto & raw_val : cli_desktop_vram_headroom_tier_vals) {
            if (raw_val.empty()) {
                throw Error(Failure::invalid_group,
                            "invalid --desktop-vram-headroom-tier='' (expected auto|low|medium|high)");
            }
            const std::string norm = parse_config_desktop_vram_headroom_tier(
                "--desktop-vram-headroom-tier", raw_val);
            if (canonical_tier.empty()) {
                canonical_tier = norm;
            } else if (canonical_tier != norm) {
                throw Error(Failure::invalid_group,
                            "cli_same_tier_conflict: conflicting duplicate --desktop-vram-headroom-tier values '" +
                            canonical_tier + "' vs '" + norm + "'");
            }
        }
        has_cli_desktop_vram_headroom_tier = true;
        cli_desktop_vram_headroom_tier = canonical_tier;
        if (!layers.cli.parse_option("--desktop-vram-headroom-tier", cli_desktop_vram_headroom_tier)) {
            throw Error(Failure::invalid_group,
                        "invalid --desktop-vram-headroom-tier='" + cli_desktop_vram_headroom_tier + "'");
        }
        layers.cli_legacy_options.emplace_back("--desktop-vram-headroom-tier", cli_desktop_vram_headroom_tier);
    }
    if (!cli_profile_match_os_vals.empty()) {
        std::string canonical_os;
        for (const auto & raw_val : cli_profile_match_os_vals) {
            const std::string norm = parse_config_match_os("--profile-match-os", raw_val);
            if (canonical_os.empty()) {
                canonical_os = norm;
            } else if (canonical_os != norm) {
                throw Error(Failure::invalid_group,
                            "cli_same_tier_conflict: conflicting duplicate --profile-match-os values '" +
                            canonical_os + "' vs '" + norm + "'");
            }
        }
        has_cli_profile_match_os = true;
        cli_profile_match_os = canonical_os;
        ProfileMatchSpec cli_os_match{};
        cli_os_match.source_file = "<cli>";
        parse_profile_match_option(cli_os_match, "--profile-match-os", cli_profile_match_os);
        layers.profile_matches.push_back(std::move(cli_os_match));
        layers.cli_legacy_options.emplace_back("--profile-match-os", cli_profile_match_os);
    }

    ConfigMergeInput merge_in{};
    merge_in.env_vars = collect_runtime_ppr_env_map();
    merge_in.cli_passes_expr = layers.cli_passes_expr;
    merge_in.cli_entry_mode = layers.cli_entry_mode;
    merge_in.cli_entry_pass = layers.cli_entry_pass;
    merge_in.cli_legacy_options = layers.cli_legacy_options;

    {
        PolicyLoadOptions pol_opts{};
        pol_opts.cli_policy_files = policy_files;
        pol_opts.trusted_host_policy_files = layers.trusted_host_policy_files;
        pol_opts.system_policy_path_override = layers.system_policy_path_override;
        if (!load_policy_files_into_merge_input(pol_opts, merge_in, diags)) {
            throw Error(Failure::invalid_group, first_error_diagnostic_message(diags));
        }
    }

    // Scan --config-dir (both *.toml and *.cfg in ASCII lex order, fail-closed on symlink loops /
    // broken symlinks / >64 files / syntax errors). Unconditional files apply immediately;
    // conditional [match] files are deferred to each model-loading process so router parents never
    // pre-filter --config-dir by model traits and non-matching files skip cleanly instead of failing closed.
    if (!config_dir.empty()) {
        layers.config_dir_path = config_dir;
        ConfigDirLoadResult dir_res{};
        if (!load_config_dir(config_dir, MatchSnapshot{}, dir_res, diags)) {
            throw Error(Failure::invalid_group, first_error_diagnostic_message(diags));
        }
        for (const auto & a : dir_res.audit) {
            if (!a.matched) {
                layers.has_deferred_config_dir_matches = true;
                layers.config_dir_skipped_files.push_back(a.path + ": " + a.skip_reason);
            } else {
                if (a.detected_format == ConfigFormat::StrictToml) {
                    layers.has_toml_or_pass_syntax = true;
                    res.has_toml_config = true;
                }
                layers.loaded_files.push_back(a.path);
            }
        }
        for (const auto & doc : dir_res.matched_docs) {
            if (doc.detected_format == ConfigFormat::StrictToml) {
                project_toml_document_to_layered_options(doc, layers.config_dir, nullptr);
            } else {
                load_config_file(doc.source_path, [&](std::string_view k, std::string_view v) {
                    return layers.config_dir.parse_option_from_file(k, v, doc.source_path);
                }, nullptr);
            }
        }
        merge_in.config_dir_docs = std::move(dir_res.matched_docs);
        merge_in.config_dir_skipped_files = layers.config_dir_skipped_files;
    }

    // Load explicit --config files (supports both strict .toml / [section].cfg and legacy flat .cfg).
    for (const auto & fstr : config_files) {
        TomlDocument doc{};
        if (!parse_config_file(fstr, doc, diags)) {
            throw Error(Failure::invalid_group, first_error_diagnostic_message(diags));
        }
        ProfileMatchSpec match_spec{};
        if (doc.detected_format == ConfigFormat::StrictToml) {
            layers.has_toml_or_pass_syntax = true;
            res.has_toml_config = true;
            project_toml_document_to_layered_options(doc, layers.files, &match_spec);
        } else {
            load_config_file(fstr, [&](std::string_view k, std::string_view v) {
                return layers.files.parse_option_from_file(k, v, fstr);
            }, &match_spec);
        }
        if (!match_spec.empty()) {
            layers.profile_matches.push_back(std::move(match_spec));
        }
        layers.loaded_files.push_back(fstr);
        merge_in.explicit_config_docs.push_back(std::move(doc));
    }

    merge_in.legacy_entrypoint_compat = !layers.has_toml_or_pass_syntax;
    merge_in.defer_pinned_sync_env_conflict = layers.has_deferred_config_dir_matches;
    auto merged_req = std::make_shared<RequestedConfig>();
    if (!merge_config_layers(merge_in, *merged_req, diags)) {
        throw Error(Failure::invalid_group, first_error_diagnostic_message(diags));
    }
    for (const auto & d : diags) {
        if (d.is_warning) {
            const std::string w = format_parse_diagnostic(d);
            std::fprintf(stderr, "%s\n", w.c_str());
            layers.config_warnings.push_back(w);
            res.warnings.push_back(w);
        }
    }
    if (has_cli_hot_switch_api) {
        merged_req->hot_switch_api = cli_hot_switch_api;
        merged_req->hot_switch_api_explicit = true;
        merged_req->hot_switch_api_source = ValueSource::Cli;
    }
    layers.requested_config = std::move(merged_req);

    if (has_cli_passes) {
        project_cli_passes_to_runtime_options(parsed_cli_passes, layers.cli);
    }

    // Router passthrough: forward ALL PPR CLI flags untouched to child model processes.
    if (has_cli_preset) {
        res.router_passthrough.emplace_back("--ppr-preset");
        res.router_passthrough.push_back(cli_preset);
    }
    if (has_cli_passes) {
        res.router_passthrough.emplace_back("--ppr-passes");
        res.router_passthrough.push_back(cli_passes);
    }
    if (has_cli_entry_mode) {
        res.router_passthrough.emplace_back("--ppr-entry-mode");
        res.router_passthrough.push_back(cli_entry_mode);
    }
    if (has_cli_entry_pass) {
        res.router_passthrough.emplace_back("--ppr-entry-pass");
        res.router_passthrough.push_back(cli_entry_pass);
    }
    if (has_dump_recipe) {
        res.router_passthrough.emplace_back("--ppr-dump-recipe");
        res.router_passthrough.push_back(dump_recipe_path);
    }
    if (has_dump_plan_json) {
        res.router_passthrough.emplace_back("--ppr-dump-plan-json");
        res.router_passthrough.push_back(dump_plan_json_path);
    }
    if (dry_run) {
        res.router_passthrough.emplace_back("--ppr-dry-run");
    }
    if (has_cli_hot_switch_api) {
        res.router_passthrough.emplace_back(cli_hot_switch_api ? "--ppr-hot-switch-api=true" : "--ppr-hot-switch-api=false");
    }
    if (!config_dir.empty()) {
        res.router_passthrough.emplace_back("--config-dir");
        res.router_passthrough.push_back(config_dir);
    }
    for (const auto & fstr : config_files) {
        res.router_passthrough.emplace_back("--config");
        res.router_passthrough.push_back(fstr);
    }
    for (const auto & pstr : policy_files) {
        res.router_passthrough.emplace_back("--ppr-policy-file");
        res.router_passthrough.push_back(pstr);
    }
    if (has_cli_slot_sched) {
        res.router_passthrough.emplace_back("--slot-sched-expert-aware");
        res.router_passthrough.push_back(cli_slot_sched);
    }
    if (has_cli_pinned_sync) {
        res.router_passthrough.emplace_back("--pinned-sync");
        res.router_passthrough.push_back(cli_pinned_sync);
    }
    if (has_cli_spec_auto) {
        res.router_passthrough.emplace_back("--spec-auto");
        res.router_passthrough.push_back(cli_spec_auto);
    }
    if (has_cli_spec_concurrency_gate) {
        res.router_passthrough.emplace_back("--spec-concurrency-gate");
        res.router_passthrough.push_back(cli_spec_concurrency_gate);
    }
    if (has_cli_mixed_batch_prefill_cap) {
        res.router_passthrough.emplace_back("--mixed-batch-prefill-cap");
        res.router_passthrough.push_back(cli_mixed_batch_prefill_cap);
    }
    if (has_cli_desktop_vram_headroom_tier) {
        res.router_passthrough.emplace_back("--desktop-vram-headroom-tier");
        res.router_passthrough.push_back(cli_desktop_vram_headroom_tier);
    }
    if (has_cli_profile_match_os) {
        res.router_passthrough.emplace_back("--profile-match-os");
        res.router_passthrough.push_back(cli_profile_match_os);
    }

    if (apply_server_layers) {
        set_server_runtime_layers(layers);
        res.boot_config = resolve_server_runtime_config(/*resolve_io_backend=*/false);
        if (!layers.has_deferred_config_dir_matches) {
            normalize_pinned_sync_env(res.boot_config);
        }
    } else {
        AutoPresetContext auto_ctx;
        auto_ctx.enabled = false;
        res.boot_config = resolve_runtime_config(layers, auto_ctx, /*resolve_io_backend=*/false);
    }

    res.has_ppr_cli_or_config =
        res.boot_config.ppr_preset != PprPresetMode::none ||
        has_cli_passes || has_cli_entry_mode || has_cli_entry_pass ||
        has_dump_recipe || has_dump_plan_json || dry_run || has_cli_hot_switch_api ||
        !config_files.empty() || !policy_files.empty() || !config_dir.empty() ||
        has_cli_slot_sched || has_cli_pinned_sync || has_cli_spec_auto ||
        has_cli_spec_concurrency_gate || has_cli_mixed_batch_prefill_cap ||
        has_cli_desktop_vram_headroom_tier || has_cli_profile_match_os;
    return res;
}

const char * ppr_cli_usage_text() noexcept {
    return
        "\n----- PPR on-demand & serving options -----\n\n"
        "--ppr-preset <exact|balanced|throughput>\n"
        "                                        PPR runtime preset (CLI > --config > --config-dir > env > preset > default)\n"
        "--ppr-passes <spec>                     Declarative pass pipeline override (e.g. balanced,-moe.cold_cpu,+sched.slot_batching(mixed_prefill_cap=256))\n"
        "--ppr-entry-mode <auto|manual>          Plan entry mode: auto (default automatic discovery/fallback) or manual (strict manual route, no auto-add/auto-degrade)\n"
        "--ppr-entry-pass <entry.auto|entry.manual>\n"
        "                                        Reserved explicit entry pass slot (built-in: entry.auto, entry.manual; unknown fails closed)\n"
        "--ppr-dump-recipe [out.toml|-]          Export editable TOML recipe (CLI + config files only; <= 16 KiB; default: stdout)\n"
        "--ppr-dump-plan-json [out.json|-]       Export full plan audit JSON (default: stdout)\n"
        "--ppr-dry-run                           Run pre-load planning without allocating weights/context, emit requested dumps, and exit 0\n"
        "--ppr-hot-switch-api[=true|false]       Enable opt-in /ppr/v1/* runtime hot-switch HTTP control plane (default: false; requires loopback or --api-key)\n"
        "--config <file>                         Load a PPR .toml or legacy flat .cfg file (repeatable; later overrides earlier)\n"
        "--config-dir <dir>                      Load top-level *.toml and *.cfg files from directory in ASCII order with [match] filtering\n"
        "--desktop-vram-headroom-tier <auto|low|medium|high>\n"
        "                                        UMA proportional safety headroom tier (default: auto->medium; low requires trusted allow_uma_relax policy)\n"
        "--profile-match-os <linux|macos|android|windows|other>\n"
        "                                        Fail-closed host OS match assertion\n"
        "--ppr-policy-file <file>                Load a policy lock TOML file (repeatable; unprivileged files are strictly tighten-only)\n"
        "--spec-auto <off|auto|on>               Auto speculative selection/chaining & multi-stage KV yield (default: off; balanced/throughput: auto)\n"
        "--spec-concurrency-gate <auto|on|off>   Sparse MoE multi-slot speculative gating (S=1 full, S=2 cap<=2, S>=3 skip; default: auto)\n"
        "--mixed-batch-prefill-cap <auto|off|N>  Decode-priority mixed-batch prefill cap (default: auto = 1 ubatch while decoders active)\n"
        "--slot-sched-expert-aware <off|auto|on> Multi-slot expert-aware fair microbatch scheduler (default: off)\n"
        "--pinned-sync <0|1|on|off>              HIP/CUDA ABI 3 single-kernel pinned epoch sync (default: 0)\n";
}

std::string format_ppr_boot_summary(const ResolvedRuntimeConfig & rt) {
    std::ostringstream oss;
    oss << "[ppr-preset] active=" << ppr_preset_mode_name(rt.ppr_preset)
        << " (source=" << config_source_name(rt.sources.ppr_preset) << ")"
        << " kv_offload=" << kv_offload_mode_name(rt.kv_offload_mode)
        << " kv_auto_exact=" << (rt.kv_auto_exact ? 1 : 0)
        << " elastic=" << elastic_kv_borrow_mode_name(rt.kv_elastic_borrow)
        << " cold_cpu=" << hetero_cold_cpu_mode_name(rt.hetero_cold_cpu)
        << " async_overlap=" << async_overlap_mode_name(rt.async_overlap)
        << " async_h2d=" << async_overlap_mode_name(rt.async_h2d)
        << " spec_auto=" << rt.spec_auto
        << " (source=" << config_source_name(rt.sources.spec_auto) << ")"
        << " spec_adaptive_d=" << rt.spec_adaptive_d
        << " spec_concurrency_gate=" << rt.spec_concurrency_gate
        << " (source=" << config_source_name(rt.sources.spec_concurrency_gate) << ")"
        << " mixed_prefill_cap=" << rt.mixed_batch_prefill_cap
        << " (source=" << config_source_name(rt.sources.mixed_batch_prefill_cap) << ")"
        << " slot_sched=" << rt.slot_sched_expert_aware
        << " (source=" << config_source_name(rt.sources.slot_sched_expert_aware) << ")"
        << " pinned_sync=" << (rt.pinned_sync ? 1 : 0)
        << " (source=" << config_source_name(rt.sources.pinned_sync) << ")";
    return oss.str();
}

void normalize_pinned_sync_env(const ResolvedRuntimeConfig & rt) noexcept {
    // Only write canonical "1"/"0" when pinned_sync was explicitly driven by any non-default
    // source (CLI, --config, --config-dir, env, or --ppr-preset), or when either backend env
    // variable is already present with a non-canonical spelling (e.g. TRUE/yes/NO).
    const bool hip_set = (std::getenv("PPR_HIP_PINNED_SYNC") != nullptr);
    const bool cuda_set = (std::getenv("PPR_CUDA_PINNED_SYNC") != nullptr);
    if (rt.sources.pinned_sync == ConfigSource::default_value && !hip_set && !cuda_set) {
        return;
    }
    const char * val = rt.pinned_sync ? "1" : "0";
#ifdef _WIN32
    _putenv_s("PPR_HIP_PINNED_SYNC", val);
    _putenv_s("PPR_CUDA_PINNED_SYNC", val);
#else
    setenv("PPR_HIP_PINNED_SYNC", val, /*overwrite=*/1);
    setenv("PPR_CUDA_PINNED_SYNC", val, /*overwrite=*/1);
#endif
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

RuntimeOptions merge_runtime_options(const RuntimeOptions & base, const RuntimeOptions & override_opts) {
    auto merge_opt = [](auto & dst, const auto & primary) {
        if (primary.has_value()) {
            dst = primary;
        }
    };
    RuntimeOptions out = base;
    merge_opt(out.auto_opt, override_opts.auto_opt);
    merge_opt(out.backend, override_opts.backend);
    merge_opt(out.devices, override_opts.devices);
    merge_opt(out.tensor_split, override_opts.tensor_split);
    merge_opt(out.n_gpu_layers, override_opts.n_gpu_layers);
    merge_opt(out.flash_attn, override_opts.flash_attn);
    merge_opt(out.io_engine, override_opts.io_engine);
    merge_opt(out.io_uring_qd, override_opts.io_uring_qd);
    merge_opt(out.io_uring_direct, override_opts.io_uring_direct);
    merge_opt(out.io_uring_direct_slots, override_opts.io_uring_direct_slots);
    merge_opt(out.cs_pretouch, override_opts.cs_pretouch);
    merge_opt(out.expert_fadv_random, override_opts.expert_fadv_random);
    merge_opt(out.expert_fadv_dontneed, override_opts.expert_fadv_dontneed);
    merge_opt(out.nonexpert_pack, override_opts.nonexpert_pack);
    merge_opt(out.nonexpert_pack_madv_seq, override_opts.nonexpert_pack_madv_seq);
    merge_opt(out.prefill_cs_retain, override_opts.prefill_cs_retain);
    merge_opt(out.prefill_double_buffer, override_opts.prefill_double_buffer);
    merge_opt(out.prefill_coalesce_read, override_opts.prefill_coalesce_read);
    merge_opt(out.group_identity_check, override_opts.group_identity_check);
    merge_opt(out.p0_io_threads, override_opts.p0_io_threads);
    merge_opt(out.p0_max_rounds, override_opts.p0_max_rounds);
    merge_opt(out.p0_coalesce_us, override_opts.p0_coalesce_us);
    merge_opt(out.p0_coalesce_min, override_opts.p0_coalesce_min);
    merge_opt(out.p0_tail_wait_us, override_opts.p0_tail_wait_us);
    merge_opt(out.sched_d21, override_opts.sched_d21);
    merge_opt(out.p0_pause_p2, override_opts.p0_pause_p2);
    merge_opt(out.p2_cancel_roles, override_opts.p2_cancel_roles);
    merge_opt(out.p2_role_ready, override_opts.p2_role_ready);
    merge_opt(out.slot_pool.enabled, override_opts.slot_pool.enabled);
    merge_opt(out.slot_pool.class_weights, override_opts.slot_pool.class_weights);
    merge_opt(out.slot_pool.stats_out, override_opts.slot_pool.stats_out);
    merge_opt(out.prefetch_direct, override_opts.prefetch_direct);
    merge_opt(out.desktop_vram_guard, override_opts.desktop_vram_guard);
    merge_opt(out.desktop_vram_headroom_tier, override_opts.desktop_vram_headroom_tier);
    merge_opt(out.desktop_vram_max_pct, override_opts.desktop_vram_max_pct);
    merge_opt(out.aos_cache, override_opts.aos_cache);
    merge_opt(out.aos_verify, override_opts.aos_verify);
    merge_opt(out.aos_cache_dir, override_opts.aos_cache_dir);
    merge_opt(out.aos_pack_scope, override_opts.aos_pack_scope);
    merge_opt(out.aos_pack_min_free_bytes, override_opts.aos_pack_min_free_bytes);
    merge_opt(out.hetero_io_threads, override_opts.hetero_io_threads);
    merge_opt(out.hetero_vram_policy, override_opts.hetero_vram_policy);
    merge_opt(out.hetero_cold_cpu, override_opts.hetero_cold_cpu);
    merge_opt(out.hetero_cold_threads, override_opts.hetero_cold_threads);
    merge_opt(out.hetero_hs_tiering, override_opts.hetero_hs_tiering);
    merge_opt(out.hetero_prefetch, override_opts.hetero_prefetch);
    merge_opt(out.hetero_max_promo_per_layer, override_opts.hetero_max_promo_per_layer);
    merge_opt(out.hetero_promo_hysteresis, override_opts.hetero_promo_hysteresis);
    merge_opt(out.hetero_promo_grace, override_opts.hetero_promo_grace);
    merge_opt(out.hetero_evict_cooldown, override_opts.hetero_evict_cooldown);
    merge_opt(out.hetero_prefill_protect_decode_hot, override_opts.hetero_prefill_protect_decode_hot);
    merge_opt(out.hetero_uma_host_hs, override_opts.hetero_uma_host_hs);
    merge_opt(out.hetero_resident_mode, override_opts.hetero_resident_mode);
    merge_opt(out.hetero_paged_floor_pct, override_opts.hetero_paged_floor_pct);
    merge_opt(out.hetero_resident_routes, override_opts.hetero_resident_routes);
    merge_opt(out.hetero_adaptive_ubatch, override_opts.hetero_adaptive_ubatch);
    merge_opt(out.hetero_driver_reserve, override_opts.hetero_driver_reserve);
    merge_opt(out.kv_offload_mode, override_opts.kv_offload_mode);
    merge_opt(out.kv_auto_exact, override_opts.kv_auto_exact);
    merge_opt(out.kv_ram_budget, override_opts.kv_ram_budget);
    merge_opt(out.kv_disk_dir, override_opts.kv_disk_dir);
    merge_opt(out.kv_disk_budget, override_opts.kv_disk_budget);
    merge_opt(out.kv_disk_coalesce_mib, override_opts.kv_disk_coalesce_mib);
    merge_opt(out.kv_disk_min_tokens, override_opts.kv_disk_min_tokens);
    merge_opt(out.kv_disk_flush_on_exit, override_opts.kv_disk_flush_on_exit);
    merge_opt(out.kv_spill_direct_io, override_opts.kv_spill_direct_io);
    merge_opt(out.kv_b1_cpu_layers, override_opts.kv_b1_cpu_layers);
    merge_opt(out.kv_b2_exec_mode, override_opts.kv_b2_exec_mode);
    merge_opt(out.kv_b2_page_tokens, override_opts.kv_b2_page_tokens);
    merge_opt(out.kv_b2_bypass_tokens, override_opts.kv_b2_bypass_tokens);
    merge_opt(out.kv_b2_sparse, override_opts.kv_b2_sparse);
    merge_opt(out.kv_b2_topk_pages, override_opts.kv_b2_topk_pages);
    merge_opt(out.kv_b2_sink_pages, override_opts.kv_b2_sink_pages);
    merge_opt(out.kv_b2_recent_pages, override_opts.kv_b2_recent_pages);
    merge_opt(out.kv_b3_cold_dtype, override_opts.kv_b3_cold_dtype);
    merge_opt(out.kv_b3_hot_pages, override_opts.kv_b3_hot_pages);
    merge_opt(out.kv_b3_summary_dtype, override_opts.kv_b3_summary_dtype);
    merge_opt(out.kv_b3_warm_pages, override_opts.kv_b3_warm_pages);
    merge_opt(out.kv_b3_warm_lag1, override_opts.kv_b3_warm_lag1);
    merge_opt(out.kv_b3_warm_dtype, override_opts.kv_b3_warm_dtype);
    merge_opt(out.kv_streaming, override_opts.kv_streaming);
    merge_opt(out.kv_streaming_granularity, override_opts.kv_streaming_granularity);
    merge_opt(out.kv_streaming_cs_tokens, override_opts.kv_streaming_cs_tokens);
    merge_opt(out.kv_streaming_cs_ratio, override_opts.kv_streaming_cs_ratio);
    merge_opt(out.stream_kv_profile, override_opts.stream_kv_profile);
    merge_opt(out.kv_elastic_borrow, override_opts.kv_elastic_borrow);
    merge_opt(out.kv_elastic_floor_pct, override_opts.kv_elastic_floor_pct);
    merge_opt(out.kv_elastic_step_pct, override_opts.kv_elastic_step_pct);
    merge_opt(out.kv_elastic_headroom_pct, override_opts.kv_elastic_headroom_pct);
    merge_opt(out.kv_elastic_reclaim_hyst_pct, override_opts.kv_elastic_reclaim_hyst_pct);
    merge_opt(out.kv_elastic_reclaim_hold_ms, override_opts.kv_elastic_reclaim_hold_ms);
    merge_opt(out.async_overlap, override_opts.async_overlap);
    merge_opt(out.async_h2d, override_opts.async_h2d);
    merge_opt(out.ppr_preset, override_opts.ppr_preset);
    merge_opt(out.plan_base_token, override_opts.plan_base_token);
    if (override_opts.entry_mode.has_value() && !override_opts.entry_pass.has_value()) {
        out.entry_mode = override_opts.entry_mode;
        out.entry_pass = (*override_opts.entry_mode == "manual") ? "entry.manual" : "entry.auto";
    } else if (override_opts.entry_pass.has_value() && !override_opts.entry_mode.has_value()) {
        out.entry_pass = override_opts.entry_pass;
        out.entry_mode = (*override_opts.entry_pass == "entry.manual") ? "manual" : "auto";
    } else {
        merge_opt(out.entry_mode, override_opts.entry_mode);
        merge_opt(out.entry_pass, override_opts.entry_pass);
    }
    merge_opt(out.l1l2_antipingpong, override_opts.l1l2_antipingpong);
    merge_opt(out.spec_adaptive_d, override_opts.spec_adaptive_d);
    merge_opt(out.spec_auto, override_opts.spec_auto);
    merge_opt(out.spec_strategy, override_opts.spec_strategy);
    merge_opt(out.spec_concurrency_gate, override_opts.spec_concurrency_gate);
    merge_opt(out.mixed_batch_prefill_cap, override_opts.mixed_batch_prefill_cap);
    merge_opt(out.mixed_prefill_cap_tighten_only, override_opts.mixed_prefill_cap_tighten_only);
    merge_opt(out.slot_sched_expert_aware, override_opts.slot_sched_expert_aware);
    merge_opt(out.pinned_sync, override_opts.pinned_sync);
    merge_opt(out.strict_exact, override_opts.strict_exact);
    if (override_opts.kv_b1_cpu_layers_auto) { out.kv_b1_cpu_layers.reset(); out.kv_b1_cpu_layers_auto = true; }
    else if (override_opts.kv_b1_cpu_layers.has_value()) { out.kv_b1_cpu_layers_auto = false; }
    if (override_opts.kv_b3_warm_pages_auto) { out.kv_b3_warm_pages.reset(); out.kv_b3_warm_pages_auto = true; }
    else if (override_opts.kv_b3_warm_pages.has_value()) { out.kv_b3_warm_pages_auto = false; }
    if (override_opts.kv_b3_hot_pages_auto) { out.kv_b3_hot_pages.reset(); out.kv_b3_hot_pages_auto = true; }
    else if (override_opts.kv_b3_hot_pages.has_value()) { out.kv_b3_hot_pages_auto = false; }
    if (override_opts.kv_streaming_cs_tokens_auto) { out.kv_streaming_cs_tokens.reset(); out.kv_streaming_cs_tokens_auto = true; }
    else if (override_opts.kv_streaming_cs_tokens.has_value()) { out.kv_streaming_cs_tokens_auto = false; }
    if (override_opts.slot_pool_auto) { out.slot_pool.enabled.reset(); out.slot_pool_auto = true; }
    else if (override_opts.slot_pool.enabled.has_value()) { out.slot_pool_auto = false; }
    if (override_opts.hetero_uma_host_hs_auto) { out.hetero_uma_host_hs.reset(); out.hetero_uma_host_hs_auto = true; }
    else if (override_opts.hetero_uma_host_hs.has_value()) { out.hetero_uma_host_hs_auto = false; }
    if (override_opts.prefetch_direct_auto) { out.prefetch_direct.reset(); out.prefetch_direct_auto = true; }
    else if (override_opts.prefetch_direct.has_value()) { out.prefetch_direct_auto = false; }
    if (override_opts.kv_spill_direct_io_auto) { out.kv_spill_direct_io.reset(); out.kv_spill_direct_io_auto = true; }
    else if (override_opts.kv_spill_direct_io.has_value()) { out.kv_spill_direct_io_auto = false; }
    if (override_opts.kv_streaming_auto) { out.kv_streaming.reset(); out.kv_streaming_auto = true; }
    else if (override_opts.kv_streaming.has_value()) { out.kv_streaming_auto = false; }
    auto merge_tri = [](auto & dst, const auto & src) {
        if (!src.is_unset()) {
            dst = src;
        }
    };
    merge_tri(out.scattered.adreno_max_ubatch, override_opts.scattered.adreno_max_ubatch);
    merge_tri(out.scattered.async_dual_branch, override_opts.scattered.async_dual_branch);
    merge_tri(out.scattered.cold_hs_cost_route, override_opts.scattered.cold_hs_cost_route);
    merge_tri(out.scattered.cold_nvme_async_path, override_opts.scattered.cold_nvme_async_path);
    merge_tri(out.scattered.cs_budget, override_opts.scattered.cs_budget);
    merge_tri(out.scattered.hs_budget, override_opts.scattered.hs_budget);
    merge_tri(out.scattered.multi_seq_place, override_opts.scattered.multi_seq_place);
    merge_tri(out.scattered.slot_rebalance, override_opts.scattered.slot_rebalance);
    merge_tri(out.scattered.hetero_stage_trace, override_opts.scattered.hetero_stage_trace);
    merge_tri(out.scattered.hetero_trace_out, override_opts.scattered.hetero_trace_out);
    merge_tri(out.scattered.hetero_trace_roctx, override_opts.scattered.hetero_trace_roctx);
    merge_tri(out.scattered.hotspot_prefill_vram, override_opts.scattered.hotspot_prefill_vram);
    merge_tri(out.scattered.hotspot_profile, override_opts.scattered.hotspot_profile);
    merge_tri(out.scattered.hs_warmer, override_opts.scattered.hs_warmer);
    merge_tri(out.scattered.l2_device_timing, override_opts.scattered.l2_device_timing);
    merge_tri(out.scattered.metal_direct_shared, override_opts.scattered.metal_direct_shared);
    merge_tri(out.scattered.pinned_hs_cap_mib, override_opts.scattered.pinned_hs_cap_mib);
    merge_tri(out.scattered.route_block_trace, override_opts.scattered.route_block_trace);
    merge_tri(out.scattered.slot_sched_cluster_quantum, override_opts.scattered.slot_sched_cluster_quantum);
    merge_tri(out.scattered.slot_sched_max_decode_batch, override_opts.scattered.slot_sched_max_decode_batch);
    merge_tri(out.scattered.slot_sched_max_prefill_wait, override_opts.scattered.slot_sched_max_prefill_wait);
    merge_tri(out.scattered.slot_sched_max_wait, override_opts.scattered.slot_sched_max_wait);
    merge_tri(out.scattered.spec_adaptive_cap_d, override_opts.scattered.spec_adaptive_cap_d);
    merge_tri(out.scattered.spec_adaptive_policy, override_opts.scattered.spec_adaptive_policy);
    merge_tri(out.scattered.spec_cold_cpu, override_opts.scattered.spec_cold_cpu);
    merge_tri(out.scattered.spec_sleep_mode, override_opts.scattered.spec_sleep_mode);
    merge_tri(out.scattered.vk_async_h2d_min_bytes, override_opts.scattered.vk_async_h2d_min_bytes);
    merge_tri(out.scattered.ppr_experts, override_opts.scattered.ppr_experts);
    merge_tri(out.scattered.internal_auto_draft, override_opts.scattered.internal_auto_draft);
    merge_tri(out.scattered.kv_pinned_scratch, override_opts.scattered.kv_pinned_scratch);
    return out;
}

std::optional<RuntimeOptions> active_local_or_server_explicit_options() noexcept {
    try {
        if (tls_local_runtime_options.has_value()) {
            return tls_local_runtime_options;
        }
        RuntimeConfigLayers layers;
        bool has_layers = false;
        {
            std::lock_guard<std::mutex> lk(server_runtime_layers_mu());
            has_layers = server_runtime_layers_set_flag();
            if (has_layers) {
                layers = server_runtime_layers_store();
            }
        }
        if (!has_layers) {
            return std::nullopt;
        }
        RuntimeOptions merged = merge_runtime_options(layers.rule_load.options, layers.config_dir.options);
        merged = merge_runtime_options(merged, layers.files.options);
        merged = merge_runtime_options(merged, layers.cli);
        return merged;
    } catch (...) {
        return std::nullopt;
    }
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

bool is_vk_integer_dot_product_disabled_by_env() noexcept {
    const char * v = nonempty_env("GGML_VK_DISABLE_INTEGER_DOT_PRODUCT");
    return v != nullptr && std::strcmp(v, "0") != 0;
}

bool is_vk_f16_disabled_by_env() noexcept {
    return std::getenv("GGML_VK_DISABLE_F16") != nullptr;
}

bool is_vk_inkling2_fusion_disabled_by_env() noexcept {
    return std::getenv("GGML_VK_DISABLE_INKLING2_FUSION") != nullptr;
}

std::string resolve_default_aos_cache_dir(const std::string & explicit_dir) noexcept {
    try {
        auto trim_trailing_slash = [](std::string s) -> std::string {
            while (s.size() > 1u && s.back() == '/') {
                s.pop_back();
            }
            return s;
        };
        if (!explicit_dir.empty()) {
            return trim_trailing_slash(explicit_dir);
        }
        if (const char * env_dir = nonempty_env("PPR_AOS_CACHE_DIR"); env_dir && *env_dir) {
            return trim_trailing_slash(std::string(env_dir));
        }
#if defined(__ANDROID__)
        if (const char * tmp = nonempty_env("TMPDIR"); tmp && *tmp) {
            return trim_trailing_slash(std::string(tmp)) + "/ppr_aos_cache";
        }
        return "/data/local/tmp/ppr_aos_cache";
#else
        if (const char * xdg = nonempty_env("XDG_CACHE_HOME"); xdg && *xdg) {
            return trim_trailing_slash(std::string(xdg)) + "/ppr/aos";
        }
        if (const char * home = nonempty_env("HOME"); home && *home) {
            return trim_trailing_slash(std::string(home)) + "/.cache/ppr/aos";
        }
        return {};
#endif
    } catch (...) {
        return {};
    }
}

} // namespace ppr
