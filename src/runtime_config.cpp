#include "ppr/runtime_config.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <set>
#include <sstream>
#include <utility>

#ifdef __APPLE__
#include <crt_externs.h>
#elif !defined(_WIN32)
#include <unistd.h>
extern char ** environ;
#endif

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
           opt == "--aos-cache" || opt == "--aos-verify" ||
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
    if (equals_ci(v, "off") || v == "0" || equals_ci(v, "none") || equals_ci(v, "false")) {
        return "off";
    }
    return std::string(v);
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
    } else if (key == "--desktop-vram-max-pct") {
        desktop_vram_max_pct = parse_config_desktop_vram_max_pct(key, value);
    } else if (key == "--aos-cache") {
        aos_cache = parse_config_aos_cache(key, value);
    } else if (key == "--aos-verify") {
        aos_verify = parse_config_aos_verify(key, value);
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
    if (sources.desktop_vram_max_pct != ConfigSource::default_value ||
        (desktop_vram_max_pct >= 50.0 && desktop_vram_max_pct <= 99.5)) {
        out.desktop_vram_max_pct = desktop_vram_max_pct;
    }
    out.aos_cache = aos_cache;
    out.aos_verify = aos_verify;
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
    out.l1l2_antipingpong = l1l2_antipingpong;
    out.spec_adaptive_d = spec_adaptive_d;
    out.spec_auto = spec_auto;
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
    emit_str("desktop-vram-guard", desktop_vram_guard_mode_name(desktop_vram_guard),
             desktop_vram_guard_mode_name(desktop_vram_guard), sources.desktop_vram_guard);
    emit_double("desktop-vram-max-pct", desktop_vram_max_pct, desktop_vram_max_pct, sources.desktop_vram_max_pct);
    emit_str("aos-cache", aos_cache, aos_cache, sources.aos_cache);
    emit_str("aos-verify", aos_verify, aos_verify, sources.aos_verify);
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
        env_ppr_preset, std::optional<PprPresetMode>{}, empty_reasons,
        PprPresetMode::none, r.sources.ppr_preset, r.source_files, r.reasons);
    if (r.ppr_preset == PprPresetMode::exact) {
        preset.kv_offload_mode = KvOffloadMode::tier_a;
        preset_reasons["kv-offload-mode"] = "ppr_preset(exact): exact tier_a lossless KV";
        preset.kv_auto_exact = true;
        preset_reasons["kv-auto-exact"] = "ppr_preset(exact): forbid lossy KV tiers";
        preset.kv_b2_sparse = false;
        preset_reasons["kv-b2-sparse"] = "ppr_preset(exact): disable sparse KV retrieval";
        preset.kv_elastic_borrow = ElasticKvBorrowMode::off;
        preset_reasons["kv-elastic-borrow"] = "ppr_preset(exact): disable elastic KV tail borrow";
        preset.hetero_cold_cpu = HeteroColdCpuMode::off;
        preset_reasons["hetero-cold-cpu"] = "ppr_preset(exact): pure GPU exact GEMM";
        preset.hetero_vram_policy = HeteroVramPolicy::auto_select;
        preset_reasons["hetero-vram-policy"] = "ppr_preset(exact): standard auto VRAM policy";
        preset.async_overlap = AsyncOverlapMode::auto_select;
        preset_reasons["async-overlap"] = "ppr_preset(exact): safe auto overlap";
        preset.async_h2d = AsyncOverlapMode::off;
        preset_reasons["async-h2d"] = "ppr_preset(exact): disable dual-branch async H2D for 0-bit parity with core-0diff even under Vulkan fusion";
        preset.l1l2_antipingpong = true;
        preset_reasons["l1l2-antipingpong"] = "ppr_preset(exact): exact-preserving S3-FIFO cold probation";
        preset.spec_adaptive_d = "off";
        preset_reasons["spec-adaptive-d"] = "ppr_preset(exact): fixed draft length";
        preset.spec_auto = "off";
        preset_reasons["spec-auto"] = "ppr_preset(exact): disable auto speculative decoding in exact mode";
        preset.spec_concurrency_gate = "off";
        preset_reasons["spec-concurrency-gate"] = "ppr_preset(exact): fixed upstream speculative concurrency";
        preset.mixed_batch_prefill_cap = "off";
        preset_reasons["mixed-batch-prefill-cap"] = "ppr_preset(exact): standard upstream mixed-batch sizing";
        preset.slot_sched_expert_aware = "off";
        preset_reasons["slot-sched-expert-aware"] = "ppr_preset(exact): standard upstream slot order";
        preset.pinned_sync = false;
        preset_reasons["pinned-sync"] = "ppr_preset(exact): standard stream synchronize";
    } else if (r.ppr_preset == PprPresetMode::balanced) {
        preset.kv_offload_mode = KvOffloadMode::auto_select;
        preset_reasons["kv-offload-mode"] = "ppr_preset(balanced): auto KV tier planner (L0->L2->L3->L4)";
        preset.kv_auto_exact = false;
        preset_reasons["kv-auto-exact"] = "ppr_preset(balanced): allow calibrated mixed-precision KV when needed";
        preset.kv_b2_sparse = false;
        preset_reasons["kv-b2-sparse"] = "ppr_preset(balanced): exact KV unless auto tier engages";
        preset.kv_elastic_borrow = ElasticKvBorrowMode::auto_select;
        preset_reasons["kv-elastic-borrow"] = "ppr_preset(balanced): controlled Step 3 4-gate auto elastic KV";
        preset.hetero_cold_cpu = HeteroColdCpuMode::auto_select;
        preset_reasons["hetero-cold-cpu"] = "ppr_preset(balanced): auto Cold-CPU only on low-residency models";
        preset.hetero_vram_policy = HeteroVramPolicy::freq_2q;
        preset_reasons["hetero-vram-policy"] = "ppr_preset(balanced): frequency-protected 2Q + anti-pingpong";
        preset.async_overlap = AsyncOverlapMode::auto_select;
        preset_reasons["async-overlap"] = "ppr_preset(balanced): 3-level static gate async overlap";
        preset.async_h2d = AsyncOverlapMode::auto_select;
        preset_reasons["async-h2d"] = "ppr_preset(balanced): dynamic per-layer async H2D";
        preset.l1l2_antipingpong = true;
        preset_reasons["l1l2-antipingpong"] = "ppr_preset(balanced): S3-FIFO anti-pingpong enabled";
        preset.spec_adaptive_d = "auto";
        preset_reasons["spec-adaptive-d"] = "ppr_preset(balanced): MoE paging-aware adaptive draft length D";
        preset.spec_auto = "auto";
        preset_reasons["spec-auto"] = "ppr_preset(balanced): auto speculative selection/chaining with KV auto-yield";
        preset.spec_concurrency_gate = "auto";
        preset_reasons["spec-concurrency-gate"] = "ppr_preset(balanced): sparse MoE multi-slot speculative gating";
        preset.mixed_batch_prefill_cap = "auto";
        preset_reasons["mixed-batch-prefill-cap"] = "ppr_preset(balanced): cap mixed-batch prefill to 1 ubatch while decoders active";
        preset.slot_sched_expert_aware = "auto";
        preset_reasons["slot-sched-expert-aware"] = "ppr_preset(balanced): phase-pure expert-aware slot scheduling";
        preset.pinned_sync = false;
        preset_reasons["pinned-sync"] = "ppr_preset(balanced): conservative default stream sync";
    } else if (r.ppr_preset == PprPresetMode::throughput) {
        preset.kv_offload_mode = KvOffloadMode::auto_select;
        preset_reasons["kv-offload-mode"] = "ppr_preset(throughput): auto KV tier planner";
        preset.kv_auto_exact = false;
        preset_reasons["kv-auto-exact"] = "ppr_preset(throughput): maximize expert VRAM headroom";
        preset.kv_b2_sparse = false;
        preset_reasons["kv-b2-sparse"] = "ppr_preset(throughput): auto KV tier controlled";
        preset.kv_elastic_borrow = ElasticKvBorrowMode::auto_select;
        preset_reasons["kv-elastic-borrow"] = "ppr_preset(throughput): controlled Step 3 auto elastic KV";
        preset.hetero_cold_cpu = HeteroColdCpuMode::auto_select;
        preset_reasons["hetero-cold-cpu"] = "ppr_preset(throughput): auto Cold-CPU cooperative decode";
        preset.hetero_vram_policy = HeteroVramPolicy::freq_2q;
        preset_reasons["hetero-vram-policy"] = "ppr_preset(throughput): frequency-protected 2Q + anti-pingpong";
        preset.async_overlap = AsyncOverlapMode::on;
        preset_reasons["async-overlap"] = "ppr_preset(throughput): force async overlap enabled";
        preset.async_h2d = AsyncOverlapMode::auto_select;
        preset_reasons["async-h2d"] = "ppr_preset(throughput): dynamic per-layer async H2D (auto-off on level_1 dual-branch; explicit on/off supported)";
        preset.l1l2_antipingpong = true;
        preset_reasons["l1l2-antipingpong"] = "ppr_preset(throughput): S3-FIFO anti-pingpong enabled";
        preset.spec_adaptive_d = "auto";
        preset_reasons["spec-adaptive-d"] = "ppr_preset(throughput): MoE paging-aware adaptive draft length D";
        preset.spec_auto = "auto";
        preset_reasons["spec-auto"] = "ppr_preset(throughput): auto speculative selection/chaining with KV auto-yield";
        preset.spec_concurrency_gate = "auto";
        preset_reasons["spec-concurrency-gate"] = "ppr_preset(throughput): sparse MoE multi-slot speculative gating";
        preset.mixed_batch_prefill_cap = "auto";
        preset_reasons["mixed-batch-prefill-cap"] = "ppr_preset(throughput): cap mixed-batch prefill to 1 ubatch while decoders active";
        preset.slot_sched_expert_aware = "on";
        preset_reasons["slot-sched-expert-aware"] = "ppr_preset(throughput): expert-aware microbatch scheduling forced on";
        preset.pinned_sync = true;
        preset_reasons["pinned-sync"] = "ppr_preset(throughput): HIP & verified CUDA ABI 3 pinned epoch sync";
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

    std::optional<double> env_desktop_max_pct;
    if (!cli_opts.desktop_vram_max_pct.has_value() &&
        !file_opts.desktop_vram_max_pct.has_value() &&
        !dir_opts.desktop_vram_max_pct.has_value()) {
        if (const char * v = nonempty_env("PPR_DESKTOP_VRAM_MAX_PCT")) {
            env_desktop_max_pct = parse_config_desktop_vram_max_pct("PPR_DESKTOP_VRAM_MAX_PCT", v);
        }
    }
    r.desktop_vram_max_pct = pick_layered_option("desktop-vram-max-pct", cli_opts.desktop_vram_max_pct,
                                                 file_opts.desktop_vram_max_pct, layers.files,
                                                 dir_opts.desktop_vram_max_pct, layers.config_dir,
                                                 env_desktop_max_pct, std::optional<double>{}, empty_reasons,
                                                 0.0, r.sources.desktop_vram_max_pct, r.source_files, r.reasons);

    std::optional<std::string> env_aos_cache;
    if (!cli_opts.aos_cache.has_value() &&
        !file_opts.aos_cache.has_value() &&
        !dir_opts.aos_cache.has_value()) {
        if (const char * v = nonempty_env("PPR_AOS_CACHE")) {
            env_aos_cache = parse_config_aos_cache("PPR_AOS_CACHE", v);
        }
    }
    r.aos_cache = pick_layered_option("aos-cache", cli_opts.aos_cache,
                                      file_opts.aos_cache, layers.files,
                                      dir_opts.aos_cache, layers.config_dir,
                                      env_aos_cache, std::optional<std::string>{}, empty_reasons,
                                      std::string{"auto"}, r.sources.aos_cache, r.source_files, r.reasons);

    std::optional<std::string> env_aos_verify;
    if (!cli_opts.aos_verify.has_value() &&
        !file_opts.aos_verify.has_value() &&
        !dir_opts.aos_verify.has_value()) {
        if (const char * v = nonempty_env("PPR_AOS_VERIFY")) {
            env_aos_verify = parse_config_aos_verify("PPR_AOS_VERIFY", v);
        }
    }
    r.aos_verify = pick_layered_option("aos-verify", cli_opts.aos_verify,
                                       file_opts.aos_verify, layers.files,
                                       dir_opts.aos_verify, layers.config_dir,
                                       env_aos_verify, std::optional<std::string>{}, empty_reasons,
                                       std::string{"auto"}, r.sources.aos_verify, r.source_files, r.reasons);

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

    // Deprecated legacy L+1 heuristic prefetch (removed in v0.6.1 Phase 3.1 after 3-way ablation).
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

    // Single-source KV cache offload & spill configuration (consolidates PPR_KV_* env vars).
    std::optional<KvOffloadMode> env_kv_mode;
    if (const char * v = nonempty_env("PPR_KV_OFFLOAD_MODE")) {
        env_kv_mode = parse_config_kv_offload_mode("PPR_KV_OFFLOAD_MODE", v);
    }
    r.kv_offload_mode = pick_layered_option(
        "kv-offload-mode", cli_opts.kv_offload_mode,
        file_opts.kv_offload_mode, layers.files,
        dir_opts.kv_offload_mode, layers.config_dir,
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
        env_kv_disk_budget, std::optional<std::uint64_t>{}, empty_reasons,
        std::uint64_t{4ULL << 30}, r.sources.kv_disk_budget, r.source_files, r.reasons);

    r.kv_disk_coalesce_mib = pick_layered_option(
        "kv-disk-coalesce-mib", cli_opts.kv_disk_coalesce_mib,
        file_opts.kv_disk_coalesce_mib, layers.files,
        dir_opts.kv_disk_coalesce_mib, layers.config_dir,
        env_size("PPR_KV_DISK_COALESCE_MIB", 1, 4096), std::optional<std::size_t>{}, empty_reasons,
        std::size_t{64}, r.sources.kv_disk_coalesce_mib, r.source_files, r.reasons);

    r.kv_disk_min_tokens = pick_layered_option(
        "kv-disk-min-tokens", cli_opts.kv_disk_min_tokens,
        file_opts.kv_disk_min_tokens, layers.files,
        dir_opts.kv_disk_min_tokens, layers.config_dir,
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
        env_kv_flush_exit, std::optional<bool>{}, empty_reasons,
        false, r.sources.kv_disk_flush_on_exit, r.source_files, r.reasons);

    std::optional<bool> env_kv_spill_dio;
    if (!cli_opts.kv_spill_direct_io.has_value() &&
        !file_opts.kv_spill_direct_io.has_value() &&
        !dir_opts.kv_spill_direct_io.has_value()) {
        if (const char * v = nonempty_env("PPR_KV_SPILL_DIRECT_IO")) {
            env_kv_spill_dio = parse_config_flex_bool("PPR_KV_SPILL_DIRECT_IO", v, /*allow_auto_true=*/true);
        }
    }
    r.kv_spill_direct_io = pick_layered_option(
        "kv-spill-direct-io", cli_opts.kv_spill_direct_io,
        file_opts.kv_spill_direct_io, layers.files,
        dir_opts.kv_spill_direct_io, layers.config_dir,
        env_kv_spill_dio, std::optional<bool>{}, empty_reasons,
        false, r.sources.kv_spill_direct_io, r.source_files, r.reasons);

    std::optional<std::size_t> env_kv_b1_cpu_layers;
    if (const char * v = nonempty_env("PPR_KV_B1_CPU_LAYERS")) {
        env_kv_b1_cpu_layers = static_cast<std::size_t>(parse_config_u64("PPR_KV_B1_CPU_LAYERS", v, 0, 4096));
    }
    if (cli_opts.kv_b1_cpu_layers.has_value()) {
        r.kv_b1_cpu_layers = cli_opts.kv_b1_cpu_layers;
        r.sources.kv_b1_cpu_layers = ConfigSource::cli;
    } else if (file_opts.kv_b1_cpu_layers.has_value()) {
        r.kv_b1_cpu_layers = file_opts.kv_b1_cpu_layers;
        r.sources.kv_b1_cpu_layers = ConfigSource::file;
        if (const auto * sf = lookup_source_file(layers.files, "kv-b1-cpu-layers")) {
            r.source_files["kv-b1-cpu-layers"] = *sf;
        }
    } else if (dir_opts.kv_b1_cpu_layers.has_value()) {
        r.kv_b1_cpu_layers = dir_opts.kv_b1_cpu_layers;
        r.sources.kv_b1_cpu_layers = ConfigSource::config_dir;
        if (const auto * sf = lookup_source_file(layers.config_dir, "kv-b1-cpu-layers")) {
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
        env_kv_b3_cold_dtype, std::optional<KvB3ColdDtype>{}, empty_reasons,
        KvB3ColdDtype::off, r.sources.kv_b3_cold_dtype, r.source_files, r.reasons);

    std::optional<std::uint32_t> env_kv_b3_hot_pages;
    if (const char * v = nonempty_env("PPR_KV_B3_HOT_PAGES")) {
        env_kv_b3_hot_pages = static_cast<std::uint32_t>(parse_config_u64("PPR_KV_B3_HOT_PAGES", v, 0, 16384));
    }
    r.kv_b3_hot_pages = pick_layered_option(
        "kv-b3-hot-pages", cli_opts.kv_b3_hot_pages,
        file_opts.kv_b3_hot_pages, layers.files,
        dir_opts.kv_b3_hot_pages, layers.config_dir,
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
        env_kv_b3_summary_dtype, std::optional<KvB3SummaryDtype>{}, empty_reasons,
        KvB3SummaryDtype::f16, r.sources.kv_b3_summary_dtype, r.source_files, r.reasons);

    std::optional<std::uint32_t> env_kv_b3_warm_pages;
    if (const char * v = nonempty_env("PPR_KV_B3_WARM_PAGES")) {
        env_kv_b3_warm_pages = static_cast<std::uint32_t>(parse_config_u64("PPR_KV_B3_WARM_PAGES", v, 0, 1024));
    }
    r.kv_b3_warm_pages = pick_layered_option(
        "kv-b3-warm-pages", cli_opts.kv_b3_warm_pages,
        file_opts.kv_b3_warm_pages, layers.files,
        dir_opts.kv_b3_warm_pages, layers.config_dir,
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
        env_kv_b3_warm_lag1, std::optional<bool>{}, empty_reasons,
        false, r.sources.kv_b3_warm_lag1, r.source_files, r.reasons);

    std::optional<KvB3WarmDtype> env_kv_b3_warm_dtype;
    if (!cli_opts.kv_b3_warm_dtype.has_value() &&
        !file_opts.kv_b3_warm_dtype.has_value() &&
        !dir_opts.kv_b3_warm_dtype.has_value()) {
        if (const char * v = nonempty_env("PPR_KV_B3_WARM_DTYPE")) {
            env_kv_b3_warm_dtype = parse_config_kv_b3_warm_dtype("PPR_KV_B3_WARM_DTYPE", v);
        }
    }
    r.kv_b3_warm_dtype = pick_layered_option(
        "kv-b3-warm-dtype", cli_opts.kv_b3_warm_dtype,
        file_opts.kv_b3_warm_dtype, layers.files,
        dir_opts.kv_b3_warm_dtype, layers.config_dir,
        env_kv_b3_warm_dtype, std::optional<KvB3WarmDtype>{}, empty_reasons,
        KvB3WarmDtype::auto_select, r.sources.kv_b3_warm_dtype, r.source_files, r.reasons);

    const bool kv_mode_suppresses_env_streaming =
        (r.kv_offload_mode != KvOffloadMode::auto_select) &&
        (static_cast<int>(r.sources.kv_offload_mode) > static_cast<int>(ConfigSource::env));
    std::optional<bool> env_kv_streaming;
    if (!cli_opts.kv_streaming.has_value() &&
        !file_opts.kv_streaming.has_value() &&
        !dir_opts.kv_streaming.has_value() &&
        !kv_mode_suppresses_env_streaming) {
        if (const char * v = nonempty_env("PPR_KV_STREAMING")) {
            env_kv_streaming = parse_config_flex_bool("PPR_KV_STREAMING", v, /*allow_auto_true=*/true);
        }
    }
    r.kv_streaming = pick_layered_option(
        "kv-streaming", cli_opts.kv_streaming,
        file_opts.kv_streaming, layers.files,
        dir_opts.kv_streaming, layers.config_dir,
        env_kv_streaming, std::optional<bool>{}, empty_reasons,
        false, r.sources.kv_streaming, r.source_files, r.reasons);
    // P1-10: Do not allow lower-precedence env/file/dir kv-streaming=1 to silently override ANY
    // strictly higher-precedence explicit --kv-offload-mode (off/tier_a/b1_hybrid/b2_paged).
    if (r.kv_streaming &&
        r.kv_offload_mode != KvOffloadMode::auto_select &&
        static_cast<int>(r.sources.kv_offload_mode) > static_cast<int>(r.sources.kv_streaming)) {
        r.kv_streaming = false;
        r.reasons["kv-streaming"] = "suppressed_by_higher_precedence_kv_offload_mode";
    } else if (kv_mode_suppresses_env_streaming && !r.kv_streaming &&
               !cli_opts.kv_streaming.has_value() && !file_opts.kv_streaming.has_value() &&
               !dir_opts.kv_streaming.has_value() && nonempty_env("PPR_KV_STREAMING") != nullptr) {
        r.reasons["kv-streaming"] = "suppressed_by_higher_precedence_kv_offload_mode";
    }

    std::optional<KvStreamingGranularity> env_kv_stream_gran;
    if (!cli_opts.kv_streaming_granularity.has_value() &&
        !file_opts.kv_streaming_granularity.has_value() &&
        !dir_opts.kv_streaming_granularity.has_value()) {
        if (const char * v = nonempty_env("PPR_KV_STREAMING_GRANULARITY")) {
            env_kv_stream_gran = parse_config_kv_streaming_granularity("PPR_KV_STREAMING_GRANULARITY", v);
        }
    }
    r.kv_streaming_granularity = pick_layered_option(
        "kv-streaming-granularity", cli_opts.kv_streaming_granularity,
        file_opts.kv_streaming_granularity, layers.files,
        dir_opts.kv_streaming_granularity, layers.config_dir,
        env_kv_stream_gran, std::optional<KvStreamingGranularity>{}, empty_reasons,
        KvStreamingGranularity::low, r.sources.kv_streaming_granularity, r.source_files, r.reasons);

    std::optional<std::uint32_t> env_kv_stream_cs_tokens;
    if (!cli_opts.kv_streaming_cs_tokens.has_value() &&
        !file_opts.kv_streaming_cs_tokens.has_value() &&
        !dir_opts.kv_streaming_cs_tokens.has_value()) {
        if (const char * v = nonempty_env("PPR_KV_STREAMING_CS_TOKENS")) {
            env_kv_stream_cs_tokens = static_cast<std::uint32_t>(
                parse_config_u64("PPR_KV_STREAMING_CS_TOKENS", v, 0, UINT32_MAX));
        }
    }
    r.kv_streaming_cs_tokens = pick_layered_option(
        "kv-streaming-cs-tokens", cli_opts.kv_streaming_cs_tokens,
        file_opts.kv_streaming_cs_tokens, layers.files,
        dir_opts.kv_streaming_cs_tokens, layers.config_dir,
        env_kv_stream_cs_tokens, std::optional<std::uint32_t>{}, empty_reasons,
        std::uint32_t{32768}, r.sources.kv_streaming_cs_tokens, r.source_files, r.reasons);

    std::optional<double> env_kv_stream_cs_ratio;
    if (!cli_opts.kv_streaming_cs_ratio.has_value() &&
        !file_opts.kv_streaming_cs_ratio.has_value() &&
        !dir_opts.kv_streaming_cs_ratio.has_value()) {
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
        env_kv_stream_cs_ratio, std::optional<double>{}, empty_reasons,
        0.0, r.sources.kv_streaming_cs_ratio, r.source_files, r.reasons);

    std::optional<bool> env_stream_kv_profile;
    if (!cli_opts.stream_kv_profile.has_value() &&
        !file_opts.stream_kv_profile.has_value() &&
        !dir_opts.stream_kv_profile.has_value()) {
        if (const char * v = nonempty_env("PPR_STREAM_KV_PROFILE")) {
            env_stream_kv_profile = parse_config_flex_bool("PPR_STREAM_KV_PROFILE", v);
        }
    }
    r.stream_kv_profile = pick_layered_option(
        "stream-kv-profile", cli_opts.stream_kv_profile,
        file_opts.stream_kv_profile, layers.files,
        dir_opts.stream_kv_profile, layers.config_dir,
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
        parse_flex_bool_env("PPR_L1L2_ANTIPINGPONG"), preset.l1l2_antipingpong, preset_reasons,
        true, r.sources.l1l2_antipingpong, r.source_files, r.reasons);

    std::optional<std::string> env_spec_adaptive_d;
    if (!cli_opts.spec_adaptive_d.has_value() &&
        !file_opts.spec_adaptive_d.has_value() &&
        !dir_opts.spec_adaptive_d.has_value()) {
        if (const char * v = nonempty_env("PPR_SPEC_ADAPTIVE_D")) {
            env_spec_adaptive_d = parse_config_tri_mode_str("PPR_SPEC_ADAPTIVE_D", v);
        }
    }
    r.spec_adaptive_d = pick_layered_option(
        "spec-adaptive-d", cli_opts.spec_adaptive_d,
        file_opts.spec_adaptive_d, layers.files,
        dir_opts.spec_adaptive_d, layers.config_dir,
        env_spec_adaptive_d, preset.spec_adaptive_d, preset_reasons,
        std::string{"auto"}, r.sources.spec_adaptive_d, r.source_files, r.reasons);

    std::optional<std::string> env_spec_auto;
    if (!cli_opts.spec_auto.has_value() &&
        !file_opts.spec_auto.has_value() &&
        !dir_opts.spec_auto.has_value()) {
        if (const char * v = nonempty_env("PPR_SPEC_AUTO")) {
            env_spec_auto = parse_config_tri_mode_str("PPR_SPEC_AUTO", v);
        }
    }
    r.spec_auto = pick_layered_option(
        "spec-auto", cli_opts.spec_auto,
        file_opts.spec_auto, layers.files,
        dir_opts.spec_auto, layers.config_dir,
        env_spec_auto, preset.spec_auto, preset_reasons,
        std::string{"off"}, r.sources.spec_auto, r.source_files, r.reasons);

    std::optional<std::string> env_spec_concurrency_gate;
    if (!cli_opts.spec_concurrency_gate.has_value() &&
        !file_opts.spec_concurrency_gate.has_value() &&
        !dir_opts.spec_concurrency_gate.has_value()) {
        if (const char * v = nonempty_env("PPR_SPEC_CONCURRENCY_GATE")) {
            env_spec_concurrency_gate = parse_config_tri_mode_str("PPR_SPEC_CONCURRENCY_GATE", v);
        }
    }
    r.spec_concurrency_gate = pick_layered_option(
        "spec-concurrency-gate", cli_opts.spec_concurrency_gate,
        file_opts.spec_concurrency_gate, layers.files,
        dir_opts.spec_concurrency_gate, layers.config_dir,
        env_spec_concurrency_gate, preset.spec_concurrency_gate, preset_reasons,
        std::string{"auto"}, r.sources.spec_concurrency_gate, r.source_files, r.reasons);

    std::optional<std::string> env_mixed_prefill_cap;
    if (!cli_opts.mixed_batch_prefill_cap.has_value() &&
        !file_opts.mixed_batch_prefill_cap.has_value() &&
        !dir_opts.mixed_batch_prefill_cap.has_value()) {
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
        env_mixed_prefill_cap, preset.mixed_batch_prefill_cap, preset_reasons,
        std::string{"auto"}, r.sources.mixed_batch_prefill_cap, r.source_files, r.reasons);

    std::optional<std::string> env_slot_sched;
    if (!cli_opts.slot_sched_expert_aware.has_value() &&
        !file_opts.slot_sched_expert_aware.has_value() &&
        !dir_opts.slot_sched_expert_aware.has_value()) {
        if (const char * v = nonempty_env("PPR_SLOT_SCHED_EXPERT_AWARE")) {
            env_slot_sched = parse_config_tri_mode_str("PPR_SLOT_SCHED_EXPERT_AWARE", v);
        }
    }
    r.slot_sched_expert_aware = pick_layered_option(
        "slot-sched-expert-aware", cli_opts.slot_sched_expert_aware,
        file_opts.slot_sched_expert_aware, layers.files,
        dir_opts.slot_sched_expert_aware, layers.config_dir,
        env_slot_sched, preset.slot_sched_expert_aware, preset_reasons,
        std::string{"off"}, r.sources.slot_sched_expert_aware, r.source_files, r.reasons);

    std::optional<bool> env_pinned_sync;
    if (!cli_opts.pinned_sync.has_value() &&
        !file_opts.pinned_sync.has_value() &&
        !dir_opts.pinned_sync.has_value()) {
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
        env_pinned_sync, preset.pinned_sync, preset_reasons,
        false, r.sources.pinned_sync, r.source_files, r.reasons);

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

    auto & layers = res.layers;
    if (has_cli_preset) {
        if (cli_preset.empty()) {
            throw Error(Failure::invalid_group,
                        "invalid --ppr-preset='' (expected exact, balanced, or throughput)");
        }
        layers.cli.ppr_preset = parse_config_ppr_preset("--ppr-preset", cli_preset);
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
    }

    if (!config_dir.empty()) {
        layers.config_dir_path = config_dir;
        for (const auto & fp : list_config_dir_files(config_dir)) {
            const std::string fstr = fp.string();
            ProfileMatchSpec match_spec;
            load_config_file(fp, [&](std::string_view k, std::string_view v) {
                return layers.config_dir.parse_option_from_file(k, v, fstr);
            }, &match_spec);
            if (!match_spec.empty()) {
                layers.profile_matches.push_back(std::move(match_spec));
            }
            layers.loaded_files.push_back(fstr);
        }
    }
    for (const auto & fstr : config_files) {
        ProfileMatchSpec match_spec;
        load_config_file(fstr, [&](std::string_view k, std::string_view v) {
            return layers.files.parse_option_from_file(k, v, fstr);
        }, &match_spec);
        if (!match_spec.empty()) {
            layers.profile_matches.push_back(std::move(match_spec));
        }
        layers.loaded_files.push_back(fstr);
    }

    if (has_cli_preset) {
        res.router_passthrough.emplace_back("--ppr-preset");
        res.router_passthrough.push_back(cli_preset);
    }
    if (!config_dir.empty()) {
        res.router_passthrough.emplace_back("--config-dir");
        res.router_passthrough.push_back(config_dir);
    }
    for (const auto & fstr : config_files) {
        res.router_passthrough.emplace_back("--config");
        res.router_passthrough.push_back(fstr);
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

    if (apply_server_layers) {
        set_server_runtime_layers(layers);
        res.boot_config = resolve_server_runtime_config(/*resolve_io_backend=*/false);
        normalize_pinned_sync_env(res.boot_config);
    } else {
        AutoPresetContext auto_ctx;
        auto_ctx.enabled = false;
        res.boot_config = resolve_runtime_config(layers, auto_ctx, /*resolve_io_backend=*/false);
    }

    res.has_ppr_cli_or_config =
        res.boot_config.ppr_preset != PprPresetMode::none ||
        !config_files.empty() || !config_dir.empty() ||
        has_cli_slot_sched || has_cli_pinned_sync || has_cli_spec_auto ||
        has_cli_spec_concurrency_gate || has_cli_mixed_batch_prefill_cap;
    return res;
}

const char * ppr_cli_usage_text() noexcept {
    return
        "\n----- PPR on-demand & serving options -----\n\n"
        "--ppr-preset <exact|balanced|throughput>\n"
        "                                        PPR runtime preset (CLI > --config > --config-dir > env > preset > default)\n"
        "--config <file>                         Load a PPR key=value configuration file (repeatable; later overrides earlier)\n"
        "--config-dir <dir>                      Load top-level *.cfg files from directory in ASCII order\n"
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
    merge_opt(out.desktop_vram_max_pct, override_opts.desktop_vram_max_pct);
    merge_opt(out.aos_cache, override_opts.aos_cache);
    merge_opt(out.aos_verify, override_opts.aos_verify);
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
    merge_opt(out.hetero_uma_host_hs, override_opts.hetero_uma_host_hs);
    merge_opt(out.hetero_resident_mode, override_opts.hetero_resident_mode);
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
    merge_opt(out.l1l2_antipingpong, override_opts.l1l2_antipingpong);
    merge_opt(out.spec_adaptive_d, override_opts.spec_adaptive_d);
    merge_opt(out.spec_auto, override_opts.spec_auto);
    merge_opt(out.spec_concurrency_gate, override_opts.spec_concurrency_gate);
    merge_opt(out.mixed_batch_prefill_cap, override_opts.mixed_batch_prefill_cap);
    merge_opt(out.slot_sched_expert_aware, override_opts.slot_sched_expert_aware);
    merge_opt(out.pinned_sync, override_opts.pinned_sync);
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
        RuntimeOptions merged = merge_runtime_options(layers.config_dir.options, layers.files.options);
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

} // namespace ppr
