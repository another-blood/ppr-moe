#include "ppr/toml_config.hpp"
#include "ppr/action_contracts.hpp"
#include "ppr/execution_facts.hpp"
#include "ppr/pass_composition.hpp"
#include "ppr/pass_planner.hpp"
#include "ppr/pass_registry.hpp"
#include "ppr/rule_engine.hpp"
#include "ppr/runtime_config.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <utility>

namespace ppr {
namespace {

constexpr std::string_view kEnvHipPinnedSync         = "PPR_HIP_PINNED_SYNC";
constexpr std::string_view kEnvCudaPinnedSync        = "PPR_CUDA_PINNED_SYNC";
constexpr std::string_view kEnvMixedPrefillCap       = "PPR_MIXED_PREFILL_CAP";
constexpr std::string_view kEnvMixedBatchPrefillCap  = "PPR_MIXED_BATCH_PREFILL_CAP";
constexpr std::string_view kEnvDirectIo              = "PPR_DIRECT_IO";
constexpr std::string_view kEnvIoUringDirect         = "PPR_IO_URING_DIRECT";
constexpr std::string_view kEnvCsBudget              = "PPR_CS_BUDGET";
constexpr std::string_view kEnvVramCsBudget          = "PPR_VRAM_CS_BUDGET";
constexpr std::string_view kEnvHsBudget              = "PPR_HS_BUDGET";
constexpr std::string_view kEnvHostHsBudget          = "PPR_HOST_HS_BUDGET";
constexpr std::string_view kEnvPreset                = "PPR_PRESET";
constexpr std::string_view kEnvAutoOpt               = "PPR_AUTO_OPT";

std::string_view trim_hws(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) {
        s.remove_prefix(1u);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) {
        s.remove_suffix(1u);
    }
    return s;
}

std::string_view trim_ascii_ws(std::string_view s) noexcept {
    while (!s.empty() &&
           (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
        s.remove_prefix(1u);
    }
    while (!s.empty() &&
           (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.remove_suffix(1u);
    }
    return s;
}

bool equals_ci(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0u; i < a.size(); ++i) {
        const auto ca = static_cast<unsigned char>(a[i]);
        const auto cb = static_cast<unsigned char>(b[i]);
        if (std::tolower(ca) != std::tolower(cb)) {
            return false;
        }
    }
    return true;
}

bool is_ascii_alpha(char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

bool is_ascii_digit(char c) noexcept {
    return c >= '0' && c <= '9';
}

bool is_key_char(char c) noexcept {
    return is_ascii_alpha(c) || is_ascii_digit(c) || c == '_';
}

bool has_error_diag(const std::vector<ParseDiagnostic> & diags) noexcept {
    for (const auto & d : diags) {
        if (!d.is_warning) {
            return true;
        }
    }
    return false;
}

void push_err(std::vector<ParseDiagnostic> & diags,
              const std::string & file,
              std::uint32_t line,
              std::uint32_t col,
              std::string code,
              std::string msg) {
    diags.push_back(ParseDiagnostic{file, line, col, std::move(code), std::move(msg), false});
}

void push_warn(std::vector<ParseDiagnostic> & diags,
               const std::string & file,
               std::uint32_t line,
               std::uint32_t col,
               std::string code,
               std::string msg) {
    diags.push_back(ParseDiagnostic{file, line, col, std::move(code), std::move(msg), true});
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2u);
    out.push_back('"');
    for (const unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

std::string toml_escape_basic_string(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2u);
    out.push_back('"');
    for (const unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u || c == 0x7Fu) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

std::string toml_format_path_string(std::string_view s) {
    bool can_single = true;
    for (const unsigned char c : s) {
        if (c == '\'' || c == '\n' || c == '\r' || (c < 0x20u && c != '\t') || c == 0x7Fu) {
            can_single = false;
            break;
        }
    }
    if (can_single && !s.empty()) {
        return "'" + std::string(s) + "'";
    }
    return toml_escape_basic_string(s);
}

// Locale-independent strict double parser (always classic "C" decimal point).
bool parse_f64_classic(std::string_view text, double & out_val) {
    if (text.empty()) {
        return false;
    }
    for (const unsigned char c : text) {
        if (std::isspace(c)) {
            return false;
        }
    }
    std::istringstream iss{std::string(text)};
    iss.imbue(std::locale::classic());
    double v = 0.0;
    char extra = '\0';
    if (!(iss >> v) || (iss >> extra) || !std::isfinite(v)) {
        return false;
    }
    out_val = v;
    return true;
}

// Formats a finite double as a strict TOML subset decimal float (never scientific notation),
// using classic "C" locale and full IEEE-754 round-trip precision (max_digits10 = 17).
std::string format_double_clean(double v) {
    if (!std::isfinite(v)) {
        return "0.0";
    }
    if (v == 0.0) {
        return "0.0";
    }
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::setprecision(std::numeric_limits<double>::max_digits10) << v;
    std::string s = oss.str();

    const std::size_t exp_pos = s.find_first_of("eE");
    if (exp_pos != std::string::npos) {
        const bool neg = (!s.empty() && s[0] == '-');
        const std::size_t m_start = neg ? 1u : 0u;
        const std::string mantissa = s.substr(m_start, exp_pos - m_start);
        const int exp = std::atoi(s.substr(exp_pos + 1u).c_str());

        std::string digits;
        int int_digits = 0;
        const std::size_t dot = mantissa.find('.');
        if (dot == std::string::npos) {
            digits = mantissa;
            int_digits = static_cast<int>(mantissa.size());
        } else {
            digits = mantissa.substr(0u, dot) + mantissa.substr(dot + 1u);
            int_digits = static_cast<int>(dot);
        }

        const int new_dot = int_digits + exp;
        std::string out;
        if (neg) {
            out.push_back('-');
        }
        if (new_dot <= 0) {
            out += "0.";
            out.append(static_cast<std::size_t>(-new_dot), '0');
            out += digits;
        } else if (new_dot >= static_cast<int>(digits.size())) {
            out += digits;
            out.append(static_cast<std::size_t>(new_dot - static_cast<int>(digits.size())), '0');
            out += ".0";
        } else {
            out += digits.substr(0u, static_cast<std::size_t>(new_dot));
            out.push_back('.');
            out += digits.substr(static_cast<std::size_t>(new_dot));
        }
        return out;
    }

    if (s.find('.') == std::string::npos) {
        s += ".0";
    }
    return s;
}

// Validate UTF-8 encoding and strict allowed control characters:
// Allow only 0x09 (Tab), 0x0A (\n), and 0x0D (\r) strictly when followed by 0x0A (\r\n).
bool validate_utf8_and_control_chars(const std::string & text,
                                     const std::string & file,
                                     std::vector<ParseDiagnostic> & out_diags) {
    if (text.size() >= 3u &&
        static_cast<unsigned char>(text[0]) == 0xEFu &&
        static_cast<unsigned char>(text[1]) == 0xBBu &&
        static_cast<unsigned char>(text[2]) == 0xBFu) {
        push_err(out_diags, file, 1u, 1u, "syntax_error",
                 "UTF-8 BOM is not allowed in TOML configuration files");
        return false;
    }

    std::uint32_t line = 1u;
    std::uint32_t col = 1u;
    const std::size_t n = text.size();
    std::size_t i = 0u;
    while (i < n) {
        const auto b0 = static_cast<unsigned char>(text[i]);
        if (b0 < 0x80u) {
            if (b0 == '\n') {
                ++line;
                col = 1u;
                ++i;
                continue;
            }
            if (b0 == '\r') {
                if (i + 1u < n && text[i + 1u] == '\n') {
                    ++line;
                    col = 1u;
                    i += 2u;
                    continue;
                }
                push_err(out_diags, file, line, col, "syntax_error",
                         "standalone carriage return (0x0D) without LF is forbidden");
                return false;
            }
            if (b0 == '\t' || (b0 >= 0x20u && b0 <= 0x7Eu)) {
                ++col;
                ++i;
                continue;
            }
            char hex_buf[16];
            std::snprintf(hex_buf, sizeof(hex_buf), "0x%02X", static_cast<unsigned>(b0));
            push_err(out_diags, file, line, col, "syntax_error",
                     std::string("disallowed ASCII control character ") + hex_buf);
            return false;
        }

        // Multi-byte UTF-8 sequence validation.
        std::size_t seq_len = 0u;
        std::uint32_t cp = 0u;
        if ((b0 & 0xE0u) == 0xC0u) {
            seq_len = 2u;
            cp = b0 & 0x1Fu;
        } else if ((b0 & 0xF0u) == 0xE0u) {
            seq_len = 3u;
            cp = b0 & 0x0Fu;
        } else if ((b0 & 0xF8u) == 0xF0u) {
            seq_len = 4u;
            cp = b0 & 0x07u;
        } else {
            push_err(out_diags, file, line, col, "syntax_error", "invalid UTF-8 leading byte");
            return false;
        }
        if (i + seq_len > n) {
            push_err(out_diags, file, line, col, "syntax_error", "truncated UTF-8 sequence");
            return false;
        }
        for (std::size_t k = 1u; k < seq_len; ++k) {
            const auto bk = static_cast<unsigned char>(text[i + k]);
            if ((bk & 0xC0u) != 0x80u) {
                push_err(out_diags, file, line, col, "syntax_error", "invalid UTF-8 continuation byte");
                return false;
            }
            cp = (cp << 6u) | (bk & 0x3Fu);
        }
        if ((seq_len == 2u && cp < 0x80u) ||
            (seq_len == 3u && cp < 0x800u) ||
            (seq_len == 4u && cp < 0x10000u) ||
            (cp >= 0xD800u && cp <= 0xDFFFu) ||
            cp > 0x10FFFFu) {
            push_err(out_diags, file, line, col, "syntax_error", "invalid or overlong UTF-8 codepoint");
            return false;
        }
        i += seq_len;
        ++col;
    }
    return true;
}

bool ends_with_ci(std::string_view s, std::string_view suffix) noexcept {
    return s.size() >= suffix.size() && equals_ci(s.substr(s.size() - suffix.size()), suffix);
}

bool is_meta_base_token(std::string_view s) noexcept {
    return s == "none" || s == "auto" || s == "exact" || s == "balanced" || s == "throughput";
}

std::string normalize_meta_base_token(std::string_view s) {
    if (s == "meta.auto") return "auto";
    if (s == "meta.exact") return "exact";
    if (s == "meta.balanced") return "balanced";
    if (s == "meta.throughput") return "throughput";
    return std::string(s);
}

bool validate_plan_passes_list(const std::vector<std::string> & items,
                               const std::vector<StringQuoteKind> & quotes,
                               bool is_strict_toml,
                               const std::string & file,
                               std::uint32_t line,
                               std::uint32_t col,
                               std::vector<ParseDiagnostic> & out_diags) {
    if (items.empty()) {
        push_err(out_diags, file, line, col, "invalid_value_type",
                 "[plan].passes cannot be empty (use [\"none\"] to cancel lower presets)");
        return false;
    }
    int meta_count = 0;
    std::set<PassId> enabled;
    std::set<PassId> disabled;
    for (std::size_t i = 0u; i < items.size(); ++i) {
        if (is_strict_toml && i < quotes.size() && quotes[i] != StringQuoteKind::BasicDouble) {
            push_err(out_diags, file, line, col, "invalid_value_type",
                     "[plan].passes entries must use double-quoted basic strings");
            return false;
        }
        const std::string_view tok = items[i];
        if (tok.empty()) {
            push_err(out_diags, file, line, col, "invalid_value_type",
                     "empty directive in [plan].passes");
            return false;
        }
        const std::string norm_meta = normalize_meta_base_token(tok);
        if (is_meta_base_token(norm_meta)) {
            ++meta_count;
            if (meta_count > 1) {
                push_err(out_diags, file, line, col, "cli_same_tier_conflict",
                         "multiple Meta-Pass bases specified in [plan].passes");
                return false;
            }
            continue;
        }
        if (tok[0] == '+' || tok[0] == '-') {
            const bool is_disable = (tok[0] == '-');
            const std::string_view pname = tok.substr(1u);
            const auto pid = parse_pass_id(pname);
            if (!pid.has_value()) {
                push_err(out_diags, file, line, col, "unknown_key",
                         "unknown pass '" + std::string(pname) + "' in [plan].passes");
                return false;
            }
            const auto * desc = find_pass_descriptor(*pid);
            if (!desc || desc->is_meta_pass) {
                push_err(out_diags, file, line, col, "invalid_value_type",
                         "meta-pass '" + std::string(pname) + "' cannot carry +/- prefix in [plan].passes");
                return false;
            }
            if (is_disable && desc->is_non_bypassable_core && *pid != PassId::GuardDesktopVram) {
                push_err(out_diags, file, line, col, "guard_cannot_disable",
                         "non-bypassable core pass '" + std::string(pname) + "' cannot be disabled");
                return false;
            }
            if (is_disable) {
                if (enabled.count(*pid) > 0u) {
                    push_err(out_diags, file, line, col, "cli_same_tier_conflict",
                             "contradictory +" + std::string(pname) + " and -" + std::string(pname) +
                             " in [plan].passes");
                    return false;
                }
                disabled.insert(*pid);
            } else {
                if (disabled.count(*pid) > 0u) {
                    push_err(out_diags, file, line, col, "cli_same_tier_conflict",
                             "contradictory -" + std::string(pname) + " and +" + std::string(pname) +
                             " in [plan].passes");
                    return false;
                }
                enabled.insert(*pid);
            }
            continue;
        }
        push_err(out_diags, file, line, col, "invalid_value_type",
                 "invalid directive '" + std::string(tok) +
                 "' in [plan].passes (expected meta-pass base or +<pass>/-<pass>)");
        return false;
    }
    return true;
}

// Validates and normalizes one parsed TomlEntry against its PassParamSchema.
bool validate_and_normalize_entry(const std::string & table_name,
                                  const std::string & key,
                                  const PassParamSchema & schema,
                                  TomlEntry & entry,
                                  const std::string & file,
                                  std::vector<ParseDiagnostic> & out_diags) {
    if (schema.internal_only) {
        push_err(out_diags, file, entry.line, entry.col, "unknown_key",
                 "internal key '" + key + "' is not accepted in public configuration files");
        return false;
    }

    if (table_name == "plan" && key == "passes") {
        if (!std::holds_alternative<std::vector<std::string>>(entry.value)) {
            push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                     "[plan].passes must be a string array");
            return false;
        }
        auto & vec = std::get<std::vector<std::string>>(entry.value);
        if (!validate_plan_passes_list(vec, entry.element_quote_kinds, true,
                                       file, entry.line, entry.col, out_diags)) {
            return false;
        }
        for (auto & item : vec) {
            item = normalize_meta_base_token(item);
        }
        return true;
    }

    switch (schema.type) {
        case ParamType::Bool: {
            if (!std::holds_alternative<bool>(entry.value)) {
                push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                         "key '" + key + "' requires boolean true or false (strings/integers are forbidden in TOML)");
                return false;
            }
            const bool bval = std::get<bool>(entry.value);
            if (schema.deprecated_warn_ignore && bval) {
                push_warn(out_diags, file, entry.line, entry.col, "deprecated_option",
                          "key '" + key + "' is deprecated and ignored (effective value forced false)");
                entry.value = false;
            }
            return true;
        }
        case ParamType::TriMode: {
            if (!std::holds_alternative<std::string>(entry.value)) {
                push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                         "TriMode key '" + key + "' requires \"auto\", \"on\", or \"off\" (booleans/integers forbidden)");
                return false;
            }
            const auto & s = std::get<std::string>(entry.value);
            const auto vr = validate_param_value(schema, s, true, entry.quote_kind == StringQuoteKind::BasicDouble);
            if (!vr.ok) {
                push_err(out_diags, file, entry.line, entry.col, vr.code, vr.message);
                return false;
            }
            return true;
        }
        case ParamType::PathOrTriMode: {
            if (!std::holds_alternative<std::string>(entry.value)) {
                push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                         "key '" + key + "' requires a string path or \"auto\"/\"on\"/\"off\"");
                return false;
            }
            const auto & s = std::get<std::string>(entry.value);
            const auto vr = validate_param_value(schema, s, true, entry.quote_kind == StringQuoteKind::BasicDouble);
            if (!vr.ok) {
                push_err(out_diags, file, entry.line, entry.col, vr.code, vr.message);
                return false;
            }
            return true;
        }
        case ParamType::String: {
            if (!std::holds_alternative<std::string>(entry.value)) {
                push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                         "key '" + key + "' requires a string value");
                return false;
            }
            auto & s = std::get<std::string>(entry.value);
            const auto vr = validate_param_value(schema, s, true, entry.quote_kind == StringQuoteKind::BasicDouble);
            if (!vr.ok) {
                push_err(out_diags, file, entry.line, entry.col, vr.code, vr.message);
                return false;
            }
            // Normalize TOML [match].env convenience alias "cpu" -> "cpu_fallback".
            if (table_name == "match" && key == "env" && s == "cpu") {
                s = "cpu_fallback";
            }
            // Normalize "2q" -> "freq" for moe.vram_policy.policy.
            if (table_name == "pass.moe.vram_policy" && key == "policy" && s == "2q") {
                s = "freq";
            }
            return true;
        }
        case ParamType::Int64: {
            if (!std::holds_alternative<std::int64_t>(entry.value)) {
                push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                         "key '" + key + "' requires an integer value");
                return false;
            }
            const std::int64_t v = std::get<std::int64_t>(entry.value);
            const auto vr = validate_param_value(schema, std::to_string(v), true, false);
            if (!vr.ok) {
                push_err(out_diags, file, entry.line, entry.col, vr.code, vr.message);
                return false;
            }
            return true;
        }
        case ParamType::Float64: {
            double v = 0.0;
            if (std::holds_alternative<double>(entry.value)) {
                v = std::get<double>(entry.value);
            } else if (std::holds_alternative<std::int64_t>(entry.value)) {
                v = static_cast<double>(std::get<std::int64_t>(entry.value));
                entry.value = v;
            } else {
                push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                         "key '" + key + "' requires a numeric value");
                return false;
            }
            if (!std::isfinite(v)) {
                push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                         "key '" + key + "' requires a finite numeric value");
                return false;
            }
            if (schema.has_float_bounds) {
                const bool ok_zero = schema.float_allow_zero && (v == 0.0);
                const bool ok_lo = schema.float_min_exclusive ? (v > schema.float_min) : (v >= schema.float_min);
                const bool ok_hi = (v <= schema.float_max);
                if (!ok_zero && !(ok_lo && ok_hi)) {
                    push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                             "numeric value out of allowed range for '" + key + "'");
                    return false;
                }
            }
            return true;
        }
        case ParamType::ByteSize: {
            std::uint64_t bytes = 0ULL;
            if (std::holds_alternative<std::int64_t>(entry.value)) {
                const std::int64_t raw = std::get<std::int64_t>(entry.value);
                if (raw < 0) {
                    push_err(out_diags, file, entry.line, entry.col, "invalid_byte_unit",
                             "negative byte size not allowed for '" + key + "'");
                    return false;
                }
                bytes = static_cast<std::uint64_t>(raw);
            } else if (std::holds_alternative<std::string>(entry.value)) {
                const auto & s = std::get<std::string>(entry.value);
                std::string err;
                if (!parse_byte_size_strict(s, bytes, err)) {
                    push_err(out_diags, file, entry.line, entry.col, "invalid_byte_unit", err);
                    return false;
                }
            } else {
                push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                         "ByteSize key '" + key + "' requires non-negative integer bytes or unit string");
                return false;
            }
            if (schema.has_byte_bounds && (bytes < schema.byte_min || bytes > schema.byte_max)) {
                push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                         "byte size " + std::to_string(bytes) + " out of range for '" + key + "'");
                return false;
            }
            if (bytes > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
                push_err(out_diags, file, entry.line, entry.col, "invalid_byte_unit",
                         "byte size exceeds signed 64-bit representation for '" + key + "'");
                return false;
            }
            entry.value = static_cast<std::int64_t>(bytes);
            return true;
        }
        case ParamType::AutoOrInt: {
            if (std::holds_alternative<std::int64_t>(entry.value)) {
                const std::int64_t v = std::get<std::int64_t>(entry.value);
                if (schema.has_int_bounds && (v < schema.int_min || v > schema.int_max)) {
                    push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                             "integer " + std::to_string(v) + " out of range for '" + key + "'");
                    return false;
                }
                return true;
            }
            if (std::holds_alternative<std::string>(entry.value)) {
                const auto & s = std::get<std::string>(entry.value);
                const bool is_allowed_keyword =
                    (schema.allow_auto_keyword && s == "auto") ||
                    (schema.allow_off_keyword && s == "off");
                if (!is_allowed_keyword) {
                    push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                             "AutoOrInt key '" + key + "' string value only accepts declared schema keywords; integers must be unquoted TOML integers");
                    return false;
                }
                if (entry.quote_kind != StringQuoteKind::BasicDouble) {
                    push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                             "keyword \"" + s + "\" for '" + key + "' must use double quotes");
                    return false;
                }
                return true;
            }
            push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                     "AutoOrInt key '" + key + "' requires integer or allowed keyword string");
            return false;
        }
        case ParamType::StringList: {
            if (!std::holds_alternative<std::vector<std::string>>(entry.value)) {
                push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                         "key '" + key + "' requires a string array");
                return false;
            }
            const auto & vec = std::get<std::vector<std::string>>(entry.value);
            if (vec.empty() && !schema.allow_empty_list) {
                push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                         "empty array is not allowed for '" + key + "'");
                return false;
            }
            return true;
        }
        case ParamType::IntList: {
            if (entry.is_empty_array) {
                if (!schema.allow_empty_list) {
                    push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                             "empty array is not allowed for '" + key + "'");
                    return false;
                }
                entry.value = std::vector<std::int64_t>{};
                return true;
            }
            // Special compatibility for guard.device_placement.device accepting "auto" or "0,1" or [0, 1].
            if (key == "device" && std::holds_alternative<std::string>(entry.value)) {
                const auto & s = std::get<std::string>(entry.value);
                if (entry.quote_kind != StringQuoteKind::BasicDouble) {
                    push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                             "string value for 'device' must use double quotes");
                    return false;
                }
                if (s == "auto") {
                    return true;
                }
                try {
                    const auto devs = parse_config_device_list("device", s);
                    std::vector<std::int64_t> iv;
                    iv.reserve(devs.size());
                    for (int d : devs) iv.push_back(static_cast<std::int64_t>(d));
                    entry.value = std::move(iv);
                    return true;
                } catch (const std::exception & e) {
                    push_err(out_diags, file, entry.line, entry.col, "invalid_value_type", e.what());
                    return false;
                }
            }
            if (!std::holds_alternative<std::vector<std::int64_t>>(entry.value)) {
                push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                         "key '" + key + "' requires an integer array");
                return false;
            }
            const auto & vec = std::get<std::vector<std::int64_t>>(entry.value);
            if (vec.empty() && !schema.allow_empty_list) {
                push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                         "empty array is not allowed for '" + key + "'");
                return false;
            }
            if (key == "device") {
                if (vec.size() > 16u) {
                    push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                             "too many devices in 'device' (max 16)");
                    return false;
                }
                std::set<std::int64_t> seen;
                for (std::int64_t idx : vec) {
                    if (idx < 0 || idx > 63 || !seen.insert(idx).second) {
                        push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                                 "device indices must be unique integers in [0, 63]");
                        return false;
                    }
                }
            }
            return true;
        }
        case ParamType::FloatList: {
            if (entry.is_empty_array) {
                if (!schema.allow_empty_list) {
                    push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                             "empty array is not allowed for '" + key + "'");
                    return false;
                }
                entry.value = std::vector<double>{};
                return true;
            }
            std::vector<double> vals;
            if (std::holds_alternative<std::vector<double>>(entry.value)) {
                vals = std::get<std::vector<double>>(entry.value);
            } else if (std::holds_alternative<std::vector<std::int64_t>>(entry.value)) {
                for (std::int64_t x : std::get<std::vector<std::int64_t>>(entry.value)) {
                    vals.push_back(static_cast<double>(x));
                }
                entry.value = vals;
            } else if (std::holds_alternative<std::string>(entry.value)) {
                const auto & s = std::get<std::string>(entry.value);
                if (entry.quote_kind != StringQuoteKind::BasicDouble) {
                    push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                             "legacy comma list string for '" + key + "' must use double quotes");
                    return false;
                }
                try {
                    const auto parsed = parse_config_tensor_split(key, s);
                    vals.reserve(parsed.size());
                    for (float f : parsed) vals.push_back(static_cast<double>(f));
                    entry.value = vals;
                } catch (const std::exception & e) {
                    push_err(out_diags, file, entry.line, entry.col, "invalid_value_type", e.what());
                    return false;
                }
            } else {
                push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                         "key '" + key + "' requires a numeric array");
                return false;
            }
            if (vals.empty() && !schema.allow_empty_list) {
                push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                         "empty array is not allowed for '" + key + "'");
                return false;
            }
            if (key == "tensor_split" && vals.size() > 16u) {
                push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                         "too many entries in tensor_split (max 16)");
                return false;
            }
            if (key == "tensor_split") {
                bool any_pos = false;
                for (double w : vals) {
                    if (!std::isfinite(w) || w < 0.0 || w > 1e6) {
                        push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                                 "weights in '" + key + "' must be finite non-negative numbers");
                        return false;
                    }
                    if (w > 0.0) {
                        any_pos = true;
                    }
                }
                if (!any_pos) {
                    push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                             "weights in '" + key + "' must contain at least one positive number");
                    return false;
                }
                return true;
            }
            for (double w : vals) {
                if (!std::isfinite(w) || w <= 0.0 || w > 1e6) {
                    push_err(out_diags, file, entry.line, entry.col, "invalid_value_type",
                             "weights in '" + key + "' must be finite positive numbers");
                    return false;
                }
            }
            return true;
        }
    }
    return true;
}

// Strict TOML 1.0 subset recursive-descent parser.
class StrictTomlParser {
public:
    StrictTomlParser(const std::string & text,
                     const std::string & file,
                     bool is_cfg_extension,
                     bool allow_rules,
                     TomlDocument & out_doc,
                     std::vector<ParseDiagnostic> & out_diags)
        : text_(text),
          file_(file),
          is_cfg_ext_(is_cfg_extension),
          allow_rules_(allow_rules),
          doc_(out_doc),
          diags_(out_diags) {}

    bool parse() {
        doc_.source_path = file_;
        doc_.detected_format = ConfigFormat::StrictToml;
        doc_.schema_version = 1;
        doc_.tables.clear();
        doc_.rules.clear();

        enum class SectionMode : std::uint8_t {
            None = 0,
            NormalTable = 1,
            RuleBody = 2,
            RuleSetTable = 3,
        };

        auto is_known_rule_key = [](std::string_view k) noexcept -> bool {
            return k == "name" || k == "stage" || k == "when" ||
                   k == "cooldown_steps" || k == "hold_ms" ||
                   k == "enable" || k == "disable";
        };

        bool seen_schema_version = false;
        bool in_section = false;
        SectionMode sec_mode = SectionMode::None;
        std::string current_table;
        std::string current_rule_set_pass;
        std::set<std::string> seen_sections;

        while (!eof()) {
            skip_hws();
            if (eof()) {
                break;
            }
            if (peek() == '#') {
                skip_comment();
                consume_eol_if_present();
                continue;
            }
            if (is_eol_start()) {
                consume_eol();
                continue;
            }
            if (peek() == '[') {
                std::string header;
                TableHeaderKind hdr_kind = TableHeaderKind::NormalTable;
                const std::uint32_t hdr_line = line_;
                const std::uint32_t hdr_col = col_;
                if (!parse_table_header(header, hdr_kind)) {
                    return false;
                }
                if (!expect_eol()) {
                    return false;
                }
                if (hdr_kind == TableHeaderKind::RuleArrayElement) {
                    if (!allow_rules_) {
                        push_err(diags_, file_, hdr_line, hdr_col, "rule_not_allowed_in_hot_switch",
                                 "[[rule]] declarative rules are not allowed in hot-switch patches");
                        return false;
                    }
                    if (doc_.rules.size() >= kMaxDeclarativeRules) {
                        push_err(diags_, file_, hdr_line, hdr_col, "config_limit_exceeded",
                                 "number of [[rule]] blocks exceeds maximum limit of " +
                                 std::to_string(kMaxDeclarativeRules));
                        return false;
                    }
                    TomlRuleBlock rb{};
                    rb.line = hdr_line;
                    rb.col = hdr_col;
                    doc_.rules.push_back(std::move(rb));
                    in_section = true;
                    sec_mode = SectionMode::RuleBody;
                    current_table = "rule";
                    current_rule_set_pass.clear();
                    continue;
                }
                if (header == "rule" || header.rfind("rule.", 0u) == 0u) {
                    if (!allow_rules_) {
                        push_err(diags_, file_, hdr_line, hdr_col, "rule_not_allowed_in_hot_switch",
                                 "declarative rule sections are not allowed in hot-switch patches");
                        return false;
                    }
                    if (header == "rule") {
                        push_err(diags_, file_, hdr_line, hdr_col, "unknown_section",
                                 "use [[rule]] array-of-tables header instead of [rule]");
                        return false;
                    }
                    if (header == "rule.set") {
                        push_err(diags_, file_, hdr_line, hdr_col, "invalid_rule",
                                 "[rule.set] requires a target pass id ([rule.set.<pass_id>])");
                        return false;
                    }
                    constexpr std::string_view kRuleSetPrefix = "rule.set.";
                    if (header.rfind(kRuleSetPrefix, 0u) == 0u) {
                        if (doc_.rules.empty()) {
                            push_err(diags_, file_, hdr_line, hdr_col, "invalid_rule",
                                     "[" + header + "] cannot appear before any [[rule]] block");
                            return false;
                        }
                        const std::string target_pass = header.substr(kRuleSetPrefix.size());
                        const PassDescriptor * desc = find_pass_descriptor(target_pass);
                        if (!desc || desc->is_meta_pass) {
                            push_err(diags_, file_, hdr_line, hdr_col, "unknown_section",
                                     "unknown or non-atomic pass '" + target_pass +
                                     "' in [rule.set." + target_pass + "]");
                            return false;
                        }
                        auto & cur_rule = doc_.rules.back();
                        if (cur_rule.set_tables.count(target_pass) > 0u) {
                            push_err(diags_, file_, hdr_line, hdr_col, "duplicate_section",
                                     "duplicate [rule.set." + target_pass + "] in the same [[rule]] block");
                            return false;
                        }
                        cur_rule.set_tables.emplace(target_pass, std::map<std::string, TomlEntry>{});
                        cur_rule.set_table_locs[target_pass] = {hdr_line, hdr_col};
                        in_section = true;
                        sec_mode = SectionMode::RuleSetTable;
                        current_rule_set_pass = target_pass;
                        current_table = "pass." + target_pass;
                        continue;
                    }
                    push_err(diags_, file_, hdr_line, hdr_col, "unknown_section",
                             "unknown rule sub-table '[" + header + "]'");
                    return false;
                }
                if (!is_registered_table_name(header)) {
                    push_err(diags_, file_, hdr_line, hdr_col, "unknown_section",
                             "unknown or unregistered section '[" + header + "]'");
                    return false;
                }
                if (!seen_sections.insert(header).second) {
                    push_err(diags_, file_, hdr_line, hdr_col, "duplicate_section",
                             "duplicate section '[" + header + "]' in the same file");
                    return false;
                }
                in_section = true;
                sec_mode = SectionMode::NormalTable;
                current_table = header;
                current_rule_set_pass.clear();
                doc_.tables.emplace(current_table, std::unordered_map<std::string, TomlEntry>{});
                continue;
            }

            // Key-value pair.
            const std::uint32_t key_line = line_;
            const std::uint32_t key_col = col_;
            std::string key;
            if (!parse_key(key, in_section)) {
                return false;
            }
            skip_hws();
            if (eof() || peek() != '=') {
                push_err(diags_, file_, line_, col_, "syntax_error",
                         "expected '=' after key '" + key + "'");
                return false;
            }
            advance(); // '='
            skip_hws();

            if (!in_section && key != "schema_version") {
                if (is_cfg_ext_ && find_legacy_alias_by_key(key) != nullptr) {
                    push_err(diags_, file_, key_line, key_col, "mixed_legacy_and_section_syntax",
                             "mixed flat legacy key '" + key + "' with TOML syntax in .cfg file");
                    return false;
                }
                if (is_retired_legacy_key(key)) {
                    push_err(diags_, file_, key_line, key_col, "retired_key",
                             "retired legacy key '" + key + "' is forbidden");
                    return false;
                }
                push_err(diags_, file_, key_line, key_col, "unexpected_top_level_key",
                         "unexpected top-level key '" + key + "' before first [section]");
                return false;
            }
            if (in_section && is_cfg_ext_ &&
                key != "schema_version" &&
                !is_retired_legacy_key(key)) {
                const bool known_in_cur = (sec_mode == SectionMode::RuleBody)
                    ? is_known_rule_key(key)
                    : (find_section_param_schema(current_table, key) != nullptr);
                if (!known_in_cur && find_legacy_alias_by_key(key) != nullptr) {
                    push_err(diags_, file_, key_line, key_col, "mixed_legacy_and_section_syntax",
                             "mixed flat legacy key '" + key + "' inside TOML section '[" +
                             current_table + "]' in .cfg file");
                    return false;
                }
            }

            TomlEntry entry{};
            entry.line = line_;
            entry.col = col_;
            if (!parse_value(entry)) {
                return false;
            }
            if (!expect_eol()) {
                return false;
            }

            if (!in_section) {
                if (key == "schema_version") {
                    if (seen_schema_version) {
                        push_err(diags_, file_, key_line, key_col, "duplicate_key",
                                 "duplicate top-level 'schema_version'");
                        return false;
                    }
                    seen_schema_version = true;
                    if (!std::holds_alternative<std::int64_t>(entry.value)) {
                        push_err(diags_, file_, entry.line, entry.col, "invalid_value_type",
                                 "schema_version must be integer 1");
                        return false;
                    }
                    const std::int64_t ver = std::get<std::int64_t>(entry.value);
                    if (ver != 1) {
                        push_err(diags_, file_, entry.line, entry.col, "unsupported_schema_version",
                                 "unsupported schema_version=" + std::to_string(ver) + " (expected 1)");
                        return false;
                    }
                    doc_.schema_version = ver;
                    continue;
                }
                if (is_cfg_ext_ && find_legacy_alias_by_key(key) != nullptr) {
                    push_err(diags_, file_, key_line, key_col, "mixed_legacy_and_section_syntax",
                             "mixed flat legacy key '" + key + "' with TOML syntax in .cfg file");
                    return false;
                }
                if (is_retired_legacy_key(key)) {
                    push_err(diags_, file_, key_line, key_col, "retired_key",
                             "retired legacy key '" + key + "' is forbidden");
                    return false;
                }
                push_err(diags_, file_, key_line, key_col, "unexpected_top_level_key",
                         "unexpected top-level key '" + key + "' before first [section]");
                return false;
            }

            if (key == "schema_version") {
                push_err(diags_, file_, key_line, key_col, "unexpected_top_level_key",
                         "'schema_version' is only permitted before the first [section]");
                return false;
            }
            if (is_retired_legacy_key(key)) {
                push_err(diags_, file_, key_line, key_col, "retired_key",
                         "retired key '" + key + "' is forbidden");
                return false;
            }

            if (sec_mode == SectionMode::RuleBody) {
                if (!is_known_rule_key(key)) {
                    push_err(diags_, file_, key_line, key_col, "unknown_key",
                             "unknown key '" + key + "' in [[rule]]");
                    return false;
                }
                auto & rmap = doc_.rules.back().entries;
                if (rmap.find(key) != rmap.end()) {
                    push_err(diags_, file_, key_line, key_col, "duplicate_key",
                             "duplicate key '" + key + "' in [[rule]]");
                    return false;
                }
                rmap.emplace(std::move(key), std::move(entry));
                continue;
            }

            if (sec_mode == SectionMode::RuleSetTable) {
                const PassParamSchema * schema = find_section_param_schema(current_table, key);
                if (!schema) {
                    push_err(diags_, file_, key_line, key_col, "unknown_key",
                             "unknown key '" + key + "' in [rule.set." + current_rule_set_pass + "]");
                    return false;
                }
                auto & stbl = doc_.rules.back().set_tables[current_rule_set_pass];
                if (stbl.find(key) != stbl.end()) {
                    push_err(diags_, file_, key_line, key_col, "duplicate_key",
                             "duplicate key '" + key + "' in [rule.set." + current_rule_set_pass + "]");
                    return false;
                }
                if (!validate_and_normalize_entry(current_table, key, *schema, entry, file_, diags_)) {
                    return false;
                }
                stbl.emplace(std::move(key), std::move(entry));
                continue;
            }

            const PassParamSchema * schema = find_section_param_schema(current_table, key);
            if (!schema) {
                push_err(diags_, file_, key_line, key_col, "unknown_key",
                         "unknown key '" + key + "' in section '[" + current_table + "]'");
                return false;
            }
            auto & tbl = doc_.tables[current_table];
            if (tbl.find(key) != tbl.end()) {
                push_err(diags_, file_, key_line, key_col, "duplicate_key",
                         "duplicate key '" + key + "' in section '[" + current_table + "]'");
                return false;
            }
            if (!validate_and_normalize_entry(current_table, key, *schema, entry, file_, diags_)) {
                return false;
            }
            tbl.emplace(std::move(key), std::move(entry));
        }

        // Statically compile and validate all [[rule]] blocks in the document (fail-closed).
        if (!doc_.rules.empty()) {
            std::set<std::string> seen_rule_names;
            for (const auto & rb : doc_.rules) {
                CompiledRule compiled{};
                if (!compile_toml_rule_block(rb, file_, compiled, diags_)) {
                    return false;
                }
                if (!seen_rule_names.insert(compiled.name).second) {
                    push_err(diags_, file_, rb.line, rb.col, "duplicate_rule_name",
                             "duplicate [[rule]] name '" + compiled.name + "' in the same file");
                    return false;
                }
            }
        }

        return !has_error_diag(diags_);
    }

private:
    bool eof() const noexcept { return pos_ >= text_.size(); }
    char peek(std::size_t off = 0u) const noexcept {
        return (pos_ + off < text_.size()) ? text_[pos_ + off] : '\0';
    }
    char advance() noexcept {
        const char c = text_[pos_++];
        if (c == '\n') {
            ++line_;
            col_ = 1u;
        } else {
            ++col_;
        }
        return c;
    }
    bool is_eol_start() const noexcept {
        return !eof() && (peek() == '\n' || (peek() == '\r' && peek(1u) == '\n'));
    }
    void consume_eol() noexcept {
        if (peek() == '\r' && peek(1u) == '\n') {
            ++pos_;
            advance();
        } else if (peek() == '\n') {
            advance();
        }
    }
    void consume_eol_if_present() noexcept {
        if (is_eol_start()) {
            consume_eol();
        }
    }
    void skip_hws() noexcept {
        while (!eof() && (peek() == ' ' || peek() == '\t')) {
            advance();
        }
    }
    void skip_comment() noexcept {
        if (!eof() && peek() == '#') {
            while (!eof() && !is_eol_start()) {
                advance();
            }
        }
    }
    void skip_ws_nl_and_comments() noexcept {
        while (!eof()) {
            skip_hws();
            if (peek() == '#') {
                skip_comment();
            }
            if (is_eol_start()) {
                consume_eol();
                continue;
            }
            break;
        }
    }
    bool expect_eol() {
        skip_hws();
        if (eof()) {
            return true;
        }
        if (peek() == '#') {
            skip_comment();
        }
        if (eof()) {
            return true;
        }
        if (is_eol_start()) {
            consume_eol();
            return true;
        }
        push_err(diags_, file_, line_, col_, "syntax_error",
                 std::string("unexpected trailing character '") + peek() + "'");
        return false;
    }

    enum class TableHeaderKind : std::uint8_t {
        NormalTable = 0,
        RuleArrayElement = 1,
    };

    bool parse_table_header(std::string & out_name, TableHeaderKind & out_kind) {
        out_kind = TableHeaderKind::NormalTable;
        const std::uint32_t start_line = line_;
        const std::uint32_t start_col = col_;
        advance(); // '['
        if (!eof() && peek() == '[') {
            advance(); // second '['
            skip_hws();
            const std::size_t name_start = pos_;
            while (!eof() && peek() != ']' && !is_eol_start()) {
                advance();
            }
            const std::string inner(trim_hws(std::string_view(text_).substr(name_start, pos_ - name_start)));
            if (eof() || peek() != ']' || peek(1u) != ']') {
                push_err(diags_, file_, start_line, start_col, "syntax_error",
                         "unterminated array-of-tables header '[['");
                return false;
            }
            advance();
            advance();
            if (inner == "rule") {
                out_kind = TableHeaderKind::RuleArrayElement;
                out_name = "rule";
                return true;
            }
            push_err(diags_, file_, start_line, start_col, "unknown_section",
                     "array-of-tables section '[['" + inner + "']]' is not supported");
            return false;
        }

        const std::size_t name_start = pos_;
        bool in_double_quotes = false;
        bool in_single_quotes = false;
        bool escaped = false;
        while (!eof() && !is_eol_start()) {
            const char c = peek();
            if (!in_double_quotes && !in_single_quotes && c == ']') {
                break;
            }
            if (in_double_quotes) {
                if (escaped) {
                    escaped = false;
                } else if (c == '\\') {
                    escaped = true;
                } else if (c == '"') {
                    in_double_quotes = false;
                }
            } else if (in_single_quotes) {
                if (c == '\'') {
                    in_single_quotes = false;
                }
            } else {
                if (c == '"') {
                    in_double_quotes = true;
                } else if (c == '\'') {
                    in_single_quotes = true;
                }
            }
            advance();
        }
        if (in_double_quotes || in_single_quotes || escaped || eof() || peek() != ']') {
            push_err(diags_, file_, start_line, start_col, "syntax_error",
                     "unterminated section header '['");
            return false;
        }
        const std::string_view raw = std::string_view(text_).substr(name_start, pos_ - name_start);
        advance(); // ']'
        std::string canon_dev_id;
        if (is_desktop_vram_device_table_name(raw, &canon_dev_id)) {
            out_kind = TableHeaderKind::NormalTable;
            out_name = "pass.guard.desktop_vram.device.\"" + canon_dev_id + "\"";
            return true;
        }
        // Disallow whitespace or empty segments inside header per strict EBNF.
        if (raw.empty() || raw.find(' ') != std::string_view::npos ||
            raw.find('\t') != std::string_view::npos ||
            raw.find('[') != std::string_view::npos) {
            push_err(diags_, file_, start_line, start_col, "unknown_section",
                     "malformed section header '[" + std::string(raw) + "]'");
            return false;
        }
        out_kind = TableHeaderKind::NormalTable;
        out_name = std::string(raw);
        return true;
    }

    bool parse_key(std::string & out_key, bool in_section) {
        const std::uint32_t start_line = line_;
        const std::uint32_t start_col = col_;
        if (eof() || (!is_ascii_alpha(peek()) && peek() != '-')) {
            push_err(diags_, file_, start_line, start_col, "syntax_error",
                     "expected identifier key");
            return false;
        }
        const std::size_t start = pos_;
        bool has_hyphen = false;
        while (!eof() && (is_key_char(peek()) || peek() == '-')) {
            if (peek() == '-') {
                has_hyphen = true;
            }
            advance();
        }
        out_key = text_.substr(start, pos_ - start);
        if (has_hyphen) {
            if (is_retired_legacy_key(out_key)) {
                push_err(diags_, file_, start_line, start_col, "retired_key",
                         "retired legacy key '" + out_key + "' is forbidden");
                return false;
            }
            if (is_cfg_ext_ && find_legacy_alias_by_key(out_key) != nullptr) {
                push_err(diags_, file_, start_line, start_col, "mixed_legacy_and_section_syntax",
                         "flat legacy key '" + out_key + "' cannot be mixed with TOML sections");
                return false;
            }
            if (!in_section) {
                push_err(diags_, file_, start_line, start_col, "unexpected_top_level_key",
                         "unexpected hyphenated key '" + out_key + "' in strict TOML");
                return false;
            }
            push_err(diags_, file_, start_line, start_col, "unknown_key",
                     "hyphenated key '" + out_key + "' is not a valid strict TOML key");
            return false;
        }
        return true;
    }

    static bool append_utf8_codepoint(std::uint32_t cp, std::string & out) {
        if ((cp >= 0xD800u && cp <= 0xDFFFu) || cp > 0x10FFFFu) {
            return false;
        }
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
        return true;
    }

    bool parse_hex_unicode_escape(std::size_t digits, std::string & out_str) {
        const std::uint32_t esc_line = line_;
        const std::uint32_t esc_col = col_;
        std::uint32_t cp = 0u;
        for (std::size_t i = 0u; i < digits; ++i) {
            if (eof()) {
                push_err(diags_, file_, esc_line, esc_col, "syntax_error",
                         "truncated unicode escape sequence in basic string");
                return false;
            }
            const char hc = advance();
            std::uint32_t nib = 0u;
            if (hc >= '0' && hc <= '9') {
                nib = static_cast<std::uint32_t>(hc - '0');
            } else if (hc >= 'a' && hc <= 'f') {
                nib = static_cast<std::uint32_t>(10 + (hc - 'a'));
            } else if (hc >= 'A' && hc <= 'F') {
                nib = static_cast<std::uint32_t>(10 + (hc - 'A'));
            } else {
                push_err(diags_, file_, esc_line, esc_col, "syntax_error",
                         "invalid hex digit in unicode escape sequence");
                return false;
            }
            cp = (cp << 4u) | nib;
        }
        if (!append_utf8_codepoint(cp, out_str)) {
            push_err(diags_, file_, esc_line, esc_col, "syntax_error",
                     "invalid unicode scalar value (surrogate or out of range) in escape sequence");
            return false;
        }
        return true;
    }

    bool parse_basic_string(std::string & out_str) {
        const std::uint32_t start_line = line_;
        const std::uint32_t start_col = col_;
        if (peek(1u) == '"' && peek(2u) == '"') {
            push_err(diags_, file_, start_line, start_col, "syntax_error",
                     "multiline triple-quoted basic strings (\"\"\") are forbidden in strict TOML subset");
            return false;
        }
        advance(); // opening '"'
        out_str.clear();
        while (!eof()) {
            const char c = peek();
            if (c == '"') {
                advance();
                return true;
            }
            if (is_eol_start()) {
                push_err(diags_, file_, start_line, start_col, "syntax_error",
                         "unterminated basic string literal");
                return false;
            }
            if (c == '\\') {
                advance();
                if (eof()) {
                    push_err(diags_, file_, line_, col_, "syntax_error",
                             "unterminated escape sequence in basic string");
                    return false;
                }
                const char esc = advance();
                switch (esc) {
                    case '\\': out_str.push_back('\\'); break;
                    case '"':  out_str.push_back('"');  break;
                    case 'b':  out_str.push_back('\b'); break;
                    case 'f':  out_str.push_back('\f'); break;
                    case 'n':  out_str.push_back('\n'); break;
                    case 'r':  out_str.push_back('\r'); break;
                    case 't':  out_str.push_back('\t'); break;
                    case 'u':
                        if (!parse_hex_unicode_escape(4u, out_str)) {
                            return false;
                        }
                        break;
                    case 'U':
                        if (!parse_hex_unicode_escape(8u, out_str)) {
                            return false;
                        }
                        break;
                    default:
                        push_err(diags_, file_, line_, col_, "syntax_error",
                                 std::string("unsupported escape sequence '\\") + esc +
                                 "' in basic string");
                        return false;
                }
                continue;
            }
            out_str.push_back(advance());
        }
        push_err(diags_, file_, start_line, start_col, "syntax_error",
                 "unterminated basic string literal at EOF");
        return false;
    }

    bool parse_literal_string(std::string & out_str) {
        const std::uint32_t start_line = line_;
        const std::uint32_t start_col = col_;
        if (peek(1u) == '\'' && peek(2u) == '\'') {
            push_err(diags_, file_, start_line, start_col, "syntax_error",
                     "multiline triple-quoted literal strings (''') are forbidden in strict TOML subset");
            return false;
        }
        advance(); // opening '\''
        out_str.clear();
        while (!eof()) {
            const char c = peek();
            if (c == '\'') {
                advance();
                return true;
            }
            if (is_eol_start()) {
                push_err(diags_, file_, start_line, start_col, "syntax_error",
                         "unterminated literal string");
                return false;
            }
            out_str.push_back(advance());
        }
        push_err(diags_, file_, start_line, start_col, "syntax_error",
                 "unterminated literal string at EOF");
        return false;
    }

    static bool is_token_delim(char c) noexcept {
        return c == '\0' || c == ' ' || c == '\t' || c == '\n' || c == '\r' ||
               c == ',' || c == ']' || c == '#';
    }

    bool parse_number(TomlValue & out_val) {
        const std::uint32_t start_line = line_;
        const std::uint32_t start_col = col_;
        const std::size_t start = pos_;
        while (!eof() && !is_token_delim(peek())) {
            advance();
        }
        const std::string_view tok = std::string_view(text_).substr(start, pos_ - start);
        if (tok.empty()) {
            push_err(diags_, file_, start_line, start_col, "syntax_error", "empty numeric token");
            return false;
        }

        // Reject nan / inf (with or without sign).
        if (tok == "nan" || tok == "+nan" || tok == "-nan" ||
            tok == "inf" || tok == "+inf" || tok == "-inf") {
            push_err(diags_, file_, start_line, start_col, "invalid_value_type",
                     "non-finite float literal '" + std::string(tok) + "' is forbidden");
            return false;
        }

        // Reject leading '+' (strict EBNF: integer = [ "-" ] int_part).
        if (tok[0] == '+') {
            push_err(diags_, file_, start_line, start_col, "syntax_error",
                     "leading '+' sign is forbidden in numeric literal '" + std::string(tok) + "'");
            return false;
        }

        // Reject datetime / time literals explicitly.
        if (tok.find(':') != std::string_view::npos ||
            (tok.size() >= 8u && tok.find('-', 1u) != std::string_view::npos)) {
            push_err(diags_, file_, start_line, start_col, "invalid_value_type",
                     "datetime literals ('" + std::string(tok) + "') are forbidden in strict TOML subset");
            return false;
        }

        // Reject hex/oct/bin prefixes and scientific exponent notation.
        for (const char c : tok) {
            if (c == 'x' || c == 'X' || c == 'o' || c == 'O' || c == 'b' || c == 'B' ||
                c == 'e' || c == 'E') {
                push_err(diags_, file_, start_line, start_col, "syntax_error",
                         "non-decimal or exponent numeric literal '" + std::string(tok) +
                         "' is forbidden in strict TOML subset");
                return false;
            }
        }

        const std::size_t dot = tok.find('.');
        if (dot != std::string_view::npos) {
            if (tok.find('.', dot + 1u) != std::string_view::npos) {
                push_err(diags_, file_, start_line, start_col, "syntax_error",
                         "malformed float literal '" + std::string(tok) + "'");
                return false;
            }
            // Validate [ "-" ] int_part "." frac_part strictly.
            std::size_t idx = (tok[0] == '-') ? 1u : 0u;
            const std::string_view int_part = tok.substr(idx, dot - idx);
            const std::string_view frac_part = tok.substr(dot + 1u);
            if (int_part.empty() || frac_part.empty()) {
                push_err(diags_, file_, start_line, start_col, "syntax_error",
                         "malformed float literal '" + std::string(tok) + "'");
                return false;
            }
            if (int_part[0] == '0' && int_part.size() > 1u) {
                push_err(diags_, file_, start_line, start_col, "syntax_error",
                         "leading zero not allowed in float literal '" + std::string(tok) + "'");
                return false;
            }
            std::string cleaned;
            cleaned.reserve(tok.size());
            if (tok[0] == '-') cleaned.push_back('-');
            auto copy_digits = [&](std::string_view part) -> bool {
                bool prev_u = false;
                for (std::size_t i = 0u; i < part.size(); ++i) {
                    const char c = part[i];
                    if (c == '_') {
                        if (i == 0u || i + 1u == part.size() || prev_u) {
                            return false;
                        }
                        prev_u = true;
                        continue;
                    }
                    prev_u = false;
                    if (!is_ascii_digit(c)) {
                        return false;
                    }
                    cleaned.push_back(c);
                }
                return true;
            };
            if (!copy_digits(int_part)) {
                push_err(diags_, file_, start_line, start_col, "syntax_error",
                         "invalid integer part in float literal '" + std::string(tok) + "'");
                return false;
            }
            cleaned.push_back('.');
            if (!copy_digits(frac_part)) {
                push_err(diags_, file_, start_line, start_col, "syntax_error",
                         "invalid fractional part in float literal '" + std::string(tok) + "'");
                return false;
            }
            double dv = 0.0;
            if (!parse_f64_classic(cleaned, dv)) {
                push_err(diags_, file_, start_line, start_col, "invalid_value_type",
                         "float literal overflow or invalid value '" + std::string(tok) + "'");
                return false;
            }
            out_val = dv;
            return true;
        }

        // Strict integer: [ "-" ] int_part.
        std::size_t idx = (tok[0] == '-') ? 1u : 0u;
        const bool neg = (tok[0] == '-');
        const std::string_view int_part = tok.substr(idx);
        if (int_part.empty()) {
            push_err(diags_, file_, start_line, start_col, "syntax_error",
                     "malformed integer literal '" + std::string(tok) + "'");
            return false;
        }
        if (int_part[0] == '0' && int_part.size() > 1u) {
            push_err(diags_, file_, start_line, start_col, "syntax_error",
                     "leading zero not allowed in integer literal '" + std::string(tok) + "'");
            return false;
        }
        const std::uint64_t limit = neg
            ? (static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) + 1ULL)
            : static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
        std::uint64_t acc = 0ULL;
        bool prev_u = false;
        for (std::size_t i = 0u; i < int_part.size(); ++i) {
            const char c = int_part[i];
            if (c == '_') {
                if (i == 0u || i + 1u == int_part.size() || prev_u) {
                    push_err(diags_, file_, start_line, start_col, "syntax_error",
                             "invalid underscore in integer literal '" + std::string(tok) + "'");
                    return false;
                }
                prev_u = true;
                continue;
            }
            prev_u = false;
            if (!is_ascii_digit(c)) {
                push_err(diags_, file_, start_line, start_col, "syntax_error",
                         "invalid character in integer literal '" + std::string(tok) + "'");
                return false;
            }
            const std::uint64_t d = static_cast<std::uint64_t>(c - '0');
            if (acc > (limit - d) / 10ULL) {
                push_err(diags_, file_, start_line, start_col, "invalid_value_type",
                         "64-bit signed integer overflow in '" + std::string(tok) + "'");
                return false;
            }
            acc = acc * 10ULL + d;
        }
        std::int64_t iv = 0;
        if (neg) {
            if (acc == static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) + 1ULL) {
                iv = std::numeric_limits<std::int64_t>::min();
            } else {
                iv = -static_cast<std::int64_t>(acc);
            }
        } else {
            iv = static_cast<std::int64_t>(acc);
        }
        out_val = iv;
        return true;
    }

    bool parse_array(TomlEntry & out_entry) {
        const std::uint32_t start_line = line_;
        const std::uint32_t start_col = col_;
        advance(); // '['
        skip_ws_nl_and_comments();
        if (!eof() && peek() == ']') {
            advance();
            out_entry.is_empty_array = true;
            out_entry.value = std::vector<std::string>{};
            return true;
        }

        enum class ElemKind { None, Str, Int, Float };
        ElemKind kind = ElemKind::None;
        std::vector<std::string> str_elems;
        std::vector<std::int64_t> int_elems;
        std::vector<double> float_elems;
        std::vector<StringQuoteKind> str_quotes;

        bool closed = false;
        while (!eof()) {
            skip_ws_nl_and_comments();
            if (eof()) {
                push_err(diags_, file_, start_line, start_col, "syntax_error",
                         "unterminated array literal");
                return false;
            }
            if (peek() == ']') {
                advance();
                closed = true;
                break;
            }
            if (peek() == '[') {
                push_err(diags_, file_, line_, col_, "invalid_value_type",
                         "nested arrays are forbidden in strict TOML subset");
                return false;
            }
            if (peek() == '{') {
                push_err(diags_, file_, line_, col_, "syntax_error",
                         "inline tables are forbidden in strict TOML subset");
                return false;
            }

            TomlEntry elem{};
            elem.line = line_;
            elem.col = col_;
            if (!parse_scalar_value(elem)) {
                return false;
            }
            if (std::holds_alternative<bool>(elem.value)) {
                push_err(diags_, file_, elem.line, elem.col, "invalid_value_type",
                         "boolean arrays are not supported in strict TOML subset");
                return false;
            }
            if (std::holds_alternative<std::string>(elem.value)) {
                if (kind == ElemKind::None) kind = ElemKind::Str;
                else if (kind != ElemKind::Str) {
                    push_err(diags_, file_, elem.line, elem.col, "invalid_value_type",
                             "heterogeneous array elements are forbidden");
                    return false;
                }
                str_elems.push_back(std::get<std::string>(elem.value));
                str_quotes.push_back(elem.quote_kind);
            } else if (std::holds_alternative<std::int64_t>(elem.value)) {
                if (kind == ElemKind::None) kind = ElemKind::Int;
                else if (kind != ElemKind::Int) {
                    push_err(diags_, file_, elem.line, elem.col, "invalid_value_type",
                             "heterogeneous array elements are forbidden");
                    return false;
                }
                int_elems.push_back(std::get<std::int64_t>(elem.value));
            } else if (std::holds_alternative<double>(elem.value)) {
                if (kind == ElemKind::None) kind = ElemKind::Float;
                else if (kind != ElemKind::Float) {
                    push_err(diags_, file_, elem.line, elem.col, "invalid_value_type",
                             "heterogeneous array elements are forbidden");
                    return false;
                }
                float_elems.push_back(std::get<double>(elem.value));
            }

            skip_ws_nl_and_comments();
            if (eof()) {
                push_err(diags_, file_, start_line, start_col, "syntax_error",
                         "unterminated array literal");
                return false;
            }
            if (peek() == ',') {
                advance();
                skip_ws_nl_and_comments();
                if (!eof() && peek() == ']') {
                    advance();
                    closed = true;
                    break;
                }
                continue;
            }
            if (peek() == ']') {
                advance();
                closed = true;
                break;
            }
            push_err(diags_, file_, line_, col_, "syntax_error",
                     "expected ',' or ']' in array literal");
            return false;
        }
        if (!closed) {
            push_err(diags_, file_, start_line, start_col, "syntax_error",
                     "unterminated array literal");
            return false;
        }

        if (kind == ElemKind::Str) {
            out_entry.value = std::move(str_elems);
            out_entry.element_quote_kinds = std::move(str_quotes);
        } else if (kind == ElemKind::Int) {
            out_entry.value = std::move(int_elems);
        } else if (kind == ElemKind::Float) {
            out_entry.value = std::move(float_elems);
        }
        return true;
    }

    bool parse_scalar_value(TomlEntry & out_entry) {
        if (eof() || is_eol_start()) {
            push_err(diags_, file_, line_, col_, "syntax_error", "expected value");
            return false;
        }
        const char c = peek();
        if (c == '"') {
            std::string s;
            if (!parse_basic_string(s)) {
                return false;
            }
            out_entry.value = std::move(s);
            out_entry.quote_kind = StringQuoteKind::BasicDouble;
            return true;
        }
        if (c == '\'') {
            std::string s;
            if (!parse_literal_string(s)) {
                return false;
            }
            out_entry.value = std::move(s);
            out_entry.quote_kind = StringQuoteKind::LiteralSingle;
            return true;
        }
        if (c == '{') {
            push_err(diags_, file_, line_, col_, "syntax_error",
                     "inline tables ({ ... }) are forbidden in strict TOML subset");
            return false;
        }
        if (c == '-' || c == '+' || is_ascii_digit(c) || c == '.') {
            if (c == '.') {
                push_err(diags_, file_, line_, col_, "syntax_error",
                         "leading dot float literal is invalid");
                return false;
            }
            return parse_number(out_entry.value);
        }
        if (is_ascii_alpha(c) || c == '_') {
            const std::uint32_t tok_line = line_;
            const std::uint32_t tok_col = col_;
            const std::size_t start = pos_;
            while (!eof() && !is_token_delim(peek())) {
                advance();
            }
            const std::string_view tok = std::string_view(text_).substr(start, pos_ - start);
            if (tok == "true") {
                out_entry.value = true;
                return true;
            }
            if (tok == "false") {
                out_entry.value = false;
                return true;
            }
            if (tok == "nan" || tok == "inf") {
                push_err(diags_, file_, tok_line, tok_col, "invalid_value_type",
                         "non-finite float literal '" + std::string(tok) + "' is forbidden");
                return false;
            }
            push_err(diags_, file_, tok_line, tok_col, "unquoted_value",
                     "unquoted bareword '" + std::string(tok) + "'; did you mean \"" +
                     std::string(tok) + "\"?");
            return false;
        }
        push_err(diags_, file_, line_, col_, "syntax_error",
                 std::string("unexpected character '") + c + "' in value");
        return false;
    }

    bool parse_value(TomlEntry & out_entry) {
        if (!eof() && peek() == '[') {
            return parse_array(out_entry);
        }
        return parse_scalar_value(out_entry);
    }

    const std::string & text_;
    const std::string & file_;
    bool is_cfg_ext_ = false;
    bool allow_rules_ = true;
    TomlDocument & doc_;
    std::vector<ParseDiagnostic> & diags_;
    std::size_t pos_ = 0u;
    std::uint32_t line_ = 1u;
    std::uint32_t col_ = 1u;
};

// Translates a single legacy (key, raw_value) into canonical (table, key, TomlValue) preserving
// exact legacy entrypoint masks and per-key parser rules.
bool translate_legacy_kv(std::string_view raw_key_in,
                         std::string_view raw_value_in,
                         const std::string & file,
                         std::uint32_t line,
                         std::uint32_t col,
                         LegacyEntrypointMask origin_mask,
                         std::string & out_table,
                         std::string & out_key,
                         TomlEntry & out_entry,
                         std::vector<ParseDiagnostic> & out_diags) {
    const bool is_env_origin = (origin_mask == kEntrypointEnv);
    const LegacyAliasEntry * alias = is_env_origin
        ? find_legacy_alias_by_env(raw_key_in)
        : find_legacy_alias_by_key(raw_key_in);
    if (!alias) {
        if ((!is_env_origin && is_retired_legacy_key(raw_key_in)) ||
            (is_env_origin && is_retired_legacy_env(raw_key_in))) {
            push_err(out_diags, file, line, col, "retired_key",
                     "retired legacy option '" + std::string(raw_key_in) + "' is forbidden");
            return false;
        }
        push_err(out_diags, file, line, col, "unknown_key",
                 "unknown legacy option '" + std::string(raw_key_in) + "'");
        return false;
    }
    if ((alias->available_entrypoints & static_cast<std::uint32_t>(origin_mask)) == 0u) {
        push_err(out_diags, file, line, col, "unknown_key",
                 "legacy option '" + std::string(raw_key_in) + "' is not accepted in this entrypoint");
        return false;
    }

    const std::string_view target = alias->canonical_target;
    const std::size_t last_dot = target.rfind('.');
    if (last_dot == std::string_view::npos) {
        push_err(out_diags, file, line, col, "unknown_key",
                 "malformed canonical target '" + std::string(target) + "'");
        return false;
    }
    out_table = std::string(target.substr(0u, last_dot));
    out_key = std::string(target.substr(last_dot + 1u));
    out_entry = TomlEntry{};
    out_entry.line = line;
    out_entry.col = col;
    out_entry.quote_kind = StringQuoteKind::UnquotedLegacy;

    const std::string_view val = trim_ascii_ws(raw_value_in);
    const std::string key_label = std::string(raw_key_in);

    try {
        // Special-case legacy parsers for 100% lossless compatibility.
        if (target == "plan.auto_opt") {
            const AutoOptMode m = parse_config_auto_opt(key_label, val);
            out_entry.value = std::string(m == AutoOptMode::on ? "on" : "off");
            return true;
        }
        if (target == "plan.passes") {
            // Legacy ppr-preset / PPR_PRESET preserves legacy rejection of "none".
            const PprPresetMode pm = parse_config_ppr_preset(key_label, val);
            out_entry.value = std::vector<std::string>{ppr_preset_mode_name(pm)};
            out_entry.element_quote_kinds = {StringQuoteKind::UnquotedLegacy};
            return true;
        }
        if (target == "match.arch") {
            reject_config_placeholder(key_label, val);
            out_entry.value = std::string(val);
            return true;
        }
        if (target == "match.backend") {
            const auto bp = parse_config_backend_preference(key_label, val, false);
            out_entry.value = std::string(backend_preference_name(bp));
            return true;
        }
        if (target == "match.env") {
            // Legacy profile-match-env preserves rejection of "cpu" (requires cpu_fallback).
            const auto ec = parse_config_env_class(key_label, val);
            out_entry.value = std::string(env_class_name(ec));
            return true;
        }
        if (target == "match.topology") {
            // Legacy profile-match-topology preserves rejection of "weak_igpu".
            reject_config_placeholder(key_label, val);
            const auto top = parse_device_topology_class(val);
            out_entry.value = std::string(device_topology_name(top));
            return true;
        }
        if (target == "match.os") {
            reject_config_placeholder(key_label, val);
            if (equals_ci(val, "linux"))        out_entry.value = std::string("linux");
            else if (equals_ci(val, "macos"))   out_entry.value = std::string("macos");
            else if (equals_ci(val, "android")) out_entry.value = std::string("android");
            else if (equals_ci(val, "windows")) out_entry.value = std::string("windows");
            else if (equals_ci(val, "other"))   out_entry.value = std::string("other");
            else {
                throw Error(Failure::invalid_group,
                            "invalid " + key_label + "='" + std::string(val) +
                            "' (expected linux|macos|android|windows|other)");
            }
            return true;
        }
        if (target == "match.layers" || target == "match.experts" || target == "match.topk") {
            const auto u = parse_config_u64(key_label, val, 1ULL, 100000ULL);
            out_entry.value = static_cast<std::int64_t>(u);
            return true;
        }
        if (target == "pass.guard.desktop_vram.guard") {
            reject_config_placeholder(key_label, val);
            const auto dm = parse_desktop_vram_guard_mode(val);
            out_entry.value = std::string(desktop_vram_guard_mode_name(dm));
            return true;
        }
        if (target == "pass.guard.desktop_vram.headroom_tier") {
            reject_config_placeholder(key_label, val);
            UmaHeadroomTier tier = UmaHeadroomTier::Auto;
            if (!parse_uma_headroom_tier(val, tier)) {
                throw Error(Failure::invalid_group,
                            "invalid " + key_label + "='" + std::string(val) +
                            "' (expected auto|low|medium|high)");
            }
            out_entry.value = std::string(uma_headroom_tier_name(tier));
            return true;
        }
        if (target == "pass.guard.desktop_vram.max_pct") {
            reject_config_placeholder(key_label, val);
            if (val == "0" || equals_ci(val, "off") || equals_ci(val, "auto") || equals_ci(val, "none")) {
                out_entry.value = 0.0;
            } else {
                out_entry.value = parse_config_double(key_label, val, 50.0, 99.5);
            }
            return true;
        }
        if (target == "pass.guard.desktop_vram.driver_reserve" ||
            target == "pass.cap.joint_solver.kv_ram_budget" ||
            target == "pass.cap.joint_solver.cs_budget" ||
            target == "pass.cap.joint_solver.hs_budget" ||
            target == "pass.moe.async_pipeline.vk_async_h2d_min_bytes" ||
            target == "pass.io.storage_engine.aos_pack_min_free_bytes") {
            const std::uint64_t bytes = parse_config_byte_size(
                key_label, val, 0ULL, static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()));
            out_entry.value = static_cast<std::int64_t>(bytes);
            return true;
        }
        if (target == "pass.kv.disk_spill.budget") {
            const std::uint64_t bytes = parse_config_byte_size(
                key_label, val, kMinKvDiskBudgetBytes, 4ULL << 40u);
            out_entry.value = static_cast<std::int64_t>(bytes);
            return true;
        }
        if (target == "pass.guard.hw_compat.uma_host_hs") {
            const bool b = parse_config_bool(key_label, val);
            out_entry.value = std::string(b ? "on" : "off");
            return true;
        }
        if (target == "pass.guard.hw_compat.adreno_max_ubatch") {
            const auto u = parse_config_u64(key_label, val, 0ULL, 512ULL);
            out_entry.value = static_cast<std::int64_t>(u);
            return true;
        }
        if (target == "pass.guard.hw_compat.metal_direct_shared") {
            if (is_env_origin) {
                if (raw_value_in == "0" || raw_value_in == "off" || raw_value_in == "OFF" ||
                    raw_value_in == "false" || raw_value_in == "FALSE") {
                    out_entry.value = std::string("off");
                } else if (equals_ci(val, "auto")) {
                    out_entry.value = std::string("auto");
                } else {
                    out_entry.value = std::string("on");
                }
                return true;
            }
            reject_config_placeholder(key_label, val);
            if (val == "0" || equals_ci(val, "off") || equals_ci(val, "false")) {
                out_entry.value = std::string("off");
            } else if (equals_ci(val, "auto")) {
                out_entry.value = std::string("auto");
            } else if (val == "1" || equals_ci(val, "on") || equals_ci(val, "true")) {
                out_entry.value = std::string("on");
            } else {
                throw Error(Failure::invalid_group, "invalid metal_direct_shared='" + std::string(val) + "'");
            }
            return true;
        }
        if (target == "pass.guard.device_placement.backend") {
            const auto bp = parse_config_backend_preference(key_label, val, true);
            out_entry.value = std::string(backend_preference_name(bp));
            return true;
        }
        if (target == "pass.guard.device_placement.device") {
            const auto devs = parse_config_device_list(key_label, val);
            if (devs.empty()) {
                out_entry.value = std::string("auto");
            } else {
                std::vector<std::int64_t> iv;
                iv.reserve(devs.size());
                for (int d : devs) iv.push_back(static_cast<std::int64_t>(d));
                out_entry.value = std::move(iv);
            }
            return true;
        }
        if (target == "pass.guard.device_placement.ngl") {
            reject_config_placeholder(key_label, val);
            if (val == "-1") {
                out_entry.value = static_cast<std::int64_t>(-1);
            } else {
                out_entry.value = static_cast<std::int64_t>(parse_config_u64(key_label, val, 0ULL, 10000ULL));
            }
            return true;
        }
        if (target == "pass.guard.device_placement.tensor_split") {
            const auto w = parse_config_tensor_split(key_label, val);
            std::vector<double> dv;
            dv.reserve(w.size());
            for (float f : w) dv.push_back(static_cast<double>(f));
            out_entry.value = std::move(dv);
            return true;
        }
        if (target == "pass.guard.device_placement.flash_attn") {
            const auto fa = parse_config_flash_attn_mode(key_label, val);
            out_entry.value = std::string(flash_attn_mode_name(fa));
            return true;
        }
        if (target == "pass.cap.joint_solver.kv_offload_mode") {
            const auto km = parse_config_kv_offload_mode(key_label, val);
            out_entry.value = std::string(kv_offload_mode_name(km));
            return true;
        }
        if (target == "pass.moe.paged_pool.slot_pool" ||
            target == "pass.io.storage_engine.prefetch_direct") {
            const bool b = parse_config_bool(key_label, val);
            out_entry.value = std::string(b ? "on" : "off");
            return true;
        }
        if (target == "pass.moe.paged_pool.slot_class_weights") {
            reject_config_placeholder(key_label, val);
            out_entry.value = parse_slot_class_weights(val);
            return true;
        }
        if (target == "pass.moe.paged_pool.resident_mode") {
            reject_config_placeholder(key_label, val);
            if (val == "auto" || val == "on" || val == "1") {
                out_entry.value = std::string("auto");
            } else if (val == "off" || val == "0") {
                out_entry.value = std::string("off");
            } else {
                throw Error(Failure::invalid_group, "invalid resident_mode='" + std::string(val) + "'");
            }
            return true;
        }
        if (target == "pass.moe.paged_pool.resident_routes") {
            reject_config_placeholder(key_label, val);
            if (val == "on" || val == "1") {
                out_entry.value = true;
            } else if (val == "off" || val == "0") {
                out_entry.value = false;
            } else {
                throw Error(Failure::invalid_group, "invalid resident_routes='" + std::string(val) + "'");
            }
            return true;
        }
        if (target == "pass.moe.paged_pool.adaptive_ubatch") {
            reject_config_placeholder(key_label, val);
            if (val == "on" || val == "1") {
                out_entry.value = std::string("on");
            } else if (val == "off" || val == "0") {
                out_entry.value = std::string("off");
            } else {
                throw Error(Failure::invalid_group, "invalid adaptive_ubatch='" + std::string(val) + "'");
            }
            return true;
        }
        if (target == "pass.moe.paged_pool.hs_tiering") {
            const auto ht = parse_config_hetero_hs_tiering(key_label, val);
            out_entry.value = std::string(hetero_hs_tiering_mode_name(ht));
            return true;
        }
        if (target == "pass.moe.paged_pool.slot_rebalance") {
            if (is_env_origin) {
                const bool off = (raw_value_in == "0" || raw_value_in == "off" || raw_value_in == "OFF" ||
                                  raw_value_in == "false" || raw_value_in == "FALSE");
                out_entry.value = !off;
                return true;
            }
            reject_config_placeholder(key_label, val);
            const bool off = (val == "0" || equals_ci(val, "off") || equals_ci(val, "false"));
            out_entry.value = !off;
            return true;
        }
        if (target == "pass.moe.paged_pool.multi_seq_place") {
            reject_config_placeholder(key_label, val);
            if (val == "1" || equals_ci(val, "on") || equals_ci(val, "true")) {
                out_entry.value = std::string("on");
            } else if (val == "0" || equals_ci(val, "off") || equals_ci(val, "false")) {
                out_entry.value = std::string("off");
            } else if (equals_ci(val, "auto")) {
                out_entry.value = std::string("auto");
            } else {
                throw Error(Failure::invalid_group, "invalid multi_seq_place='" + std::string(val) + "'");
            }
            return true;
        }
        if (target == "pass.moe.vram_policy.policy") {
            const auto vp = parse_config_hetero_vram_policy(key_label, val);
            out_entry.value = std::string(hetero_vram_policy_name(vp));
            return true;
        }
        if (target == "pass.moe.vram_policy.prefetch") {
            reject_config_placeholder(key_label, val);
            bool req = false;
            if (is_env_origin) {
                if (val == "1" || val == "on" || val == "true") {
                    req = true;
                } else if (val == "0" || val == "off" || val == "false") {
                    req = false;
                } else {
                    throw Error(Failure::invalid_group, "invalid PPR_HETERO_PREFETCH='" + std::string(val) + "'");
                }
            } else {
                req = parse_config_bool(key_label, val);
            }
            if (req) {
                push_warn(out_diags, file, line, col, "deprecated_option",
                          "legacy option 'hetero-prefetch' is deprecated and ignored (effective false)");
            }
            out_entry.value = false;
            return true;
        }
        if (target == "pass.moe.vram_policy.hotspot_prefill_vram" && is_env_origin) {
            const bool off = (raw_value_in == "0" || raw_value_in == "off" || raw_value_in == "OFF" ||
                              raw_value_in == "false" || raw_value_in == "no");
            out_entry.value = !off;
            return true;
        }
        if (target == "pass.moe.vram_policy.hs_warmer") {
            reject_config_placeholder(key_label, val);
            if (equals_ci(val, "auto")) {
                out_entry.value = std::string("auto");
            } else if (equals_ci(val, "off") || val == "0" || equals_ci(val, "false")) {
                out_entry.value = std::string("off");
            } else if (equals_ci(val, "sync")) {
                out_entry.value = std::string("sync");
            } else if (equals_ci(val, "on") || val == "1" || equals_ci(val, "true")) {
                out_entry.value = std::string("on");
            } else {
                throw Error(Failure::invalid_group, "invalid hs_warmer='" + std::string(val) + "' (expected off|auto|on|sync)");
            }
            return true;
        }
        if (target == "pass.moe.cold_cpu.mode") {
            const auto cc = parse_config_hetero_cold_cpu(key_label, val);
            out_entry.value = std::string(hetero_cold_cpu_mode_name(cc));
            return true;
        }
        if (target == "pass.moe.cold_cpu.nvme_async_path") {
            reject_config_placeholder(key_label, val);
            if (val == "auto" || val == "workers" || val == "uring_async" || val == "uring_legacy" ||
                val == "on" || val == "off") {
                out_entry.value = std::string(val);
            } else {
                throw Error(Failure::invalid_group, "invalid nvme_async_path='" + std::string(val) + "'");
            }
            return true;
        }
        if (target == "pass.moe.async_pipeline.overlap" || target == "pass.moe.async_pipeline.h2d") {
            const auto ao = parse_config_async_overlap_mode(key_label, val);
            out_entry.value = std::string(async_overlap_mode_name(ao));
            return true;
        }
        if (target == "pass.moe.async_pipeline.dual_branch") {
            if (is_env_origin) {
                if (raw_value_in == "0" || raw_value_in == "off" || raw_value_in == "false" || raw_value_in == "OFF") {
                    out_entry.value = std::string("off");
                } else if (equals_ci(val, "auto")) {
                    out_entry.value = std::string("auto");
                } else {
                    out_entry.value = std::string("on");
                }
                return true;
            }
            reject_config_placeholder(key_label, val);
            if (val == "0" || equals_ci(val, "off") || equals_ci(val, "false")) {
                out_entry.value = std::string("off");
            } else if (val == "1" || equals_ci(val, "on") || equals_ci(val, "true")) {
                out_entry.value = std::string("on");
            } else if (equals_ci(val, "auto")) {
                out_entry.value = std::string("auto");
            } else {
                throw Error(Failure::invalid_group, "invalid dual_branch='" + std::string(val) + "'");
            }
            return true;
        }
        if (target == "pass.moe.async_pipeline.pinned_hs_cap_mib") {
            if (is_env_origin) {
                if (equals_ci(raw_value_in, "auto")) {
                    out_entry.value = std::string("auto");
                    return true;
                }
                if (equals_ci(raw_value_in, "off") || equals_ci(raw_value_in, "false") || raw_value_in == "0") {
                    out_entry.value = (raw_value_in == "0") ? TomlValue{static_cast<std::int64_t>(0)}
                                                            : TomlValue{std::string("off")};
                    return true;
                }
                if (raw_value_in.empty() || raw_value_in[0] == '-' || raw_value_in[0] == '+' ||
                    raw_value_in[0] == ' ' || raw_value_in[0] == '\t') {
                    throw Error(Failure::invalid_group,
                                "invalid PPR_PINNED_HS_CAP_MIB value '" + std::string(raw_value_in) + "'");
                }
                constexpr std::uint64_t kMaxMib = std::numeric_limits<std::uint64_t>::max() >> 20u;
                const auto mib = parse_config_u64(key_label, raw_value_in, 0ULL, kMaxMib);
                out_entry.value = static_cast<std::int64_t>(mib);
                return true;
            }
            reject_config_placeholder(key_label, val);
            if (equals_ci(val, "auto")) {
                out_entry.value = std::string("auto");
            } else if (equals_ci(val, "off") || equals_ci(val, "false")) {
                out_entry.value = std::string("off");
            } else {
                constexpr std::uint64_t kMaxMib = std::numeric_limits<std::uint64_t>::max() >> 20u;
                const auto mib = parse_config_u64(key_label, val, 0ULL, kMaxMib);
                out_entry.value = static_cast<std::int64_t>(mib);
            }
            return true;
        }
        if (target == "pass.moe.async_pipeline.prefill_cs_retain") {
            const auto pr = parse_config_prefill_cs_retain(key_label, val);
            out_entry.value = std::string(prefill_cs_retain_name(pr));
            return true;
        }
        if (target == "pass.io.storage_engine.io_engine") {
            const auto eng = parse_config_io_engine(key_label, val);
            out_entry.value = std::string(io_engine_name(eng));
            return true;
        }
        if (target == "pass.io.storage_engine.direct_io") {
            const auto dm = parse_config_io_direct_mode(key_label, val);
            switch (dm) {
                case IoDirectMode::off:          out_entry.value = std::string("off"); break;
                case IoDirectMode::all:          out_entry.value = std::string("on"); break;
                case IoDirectMode::prefill_only: out_entry.value = std::string("prefill"); break;
                case IoDirectMode::auto_select:  out_entry.value = std::string("auto"); break;
            }
            return true;
        }
        if (target == "pass.io.storage_engine.aos_cache") {
            reject_config_placeholder(key_label, val);
            if (val.find('\0') != std::string_view::npos) {
                throw Error(Failure::invalid_group, "path option must not contain embedded NUL");
            }
            if (equals_ci(val, "auto")) {
                out_entry.value = std::string("auto");
            } else if (equals_ci(val, "auto_pack") || equals_ci(val, "auto-pack")) {
                out_entry.value = std::string("auto_pack");
            } else if (equals_ci(val, "off") || val == "0" || equals_ci(val, "none") || equals_ci(val, "false")) {
                out_entry.value = std::string("off");
            } else {
                out_entry.value = std::string(val);
            }
            return true;
        }
        if (target == "pass.io.storage_engine.aos_verify") {
            reject_config_placeholder(key_label, val);
            if (equals_ci(val, "auto") || val == "0" || equals_ci(val, "off") || equals_ci(val, "false")) {
                out_entry.value = std::string("auto");
            } else if (equals_ci(val, "full") || equals_ci(val, "strict") || val == "1" || equals_ci(val, "true")) {
                out_entry.value = std::string("full");
            } else {
                throw Error(Failure::invalid_group, "invalid aos-verify='" + std::string(val) + "'");
            }
            return true;
        }
        if (target == "pass.io.storage_engine.aos_pack_scope") {
            reject_config_placeholder(key_label, val);
            if (equals_ci(val, "all_moe") || equals_ci(val, "all-moe")) {
                out_entry.value = std::string("all_moe");
            } else if (equals_ci(val, "paged_only") || equals_ci(val, "paged-only")) {
                out_entry.value = std::string("paged_only");
            } else {
                throw Error(Failure::invalid_group, "invalid aos-pack-scope='" + std::string(val) + "'");
            }
            return true;
        }
        if (target == "pass.io.storage_engine.aos_cache_dir" ||
            target == "pass.io.storage_engine.nonexpert_pack" ||
            target == "pass.cap.joint_solver.capacity_config" ||
            target == "pass.moe.vram_policy.hotspot_profile" ||
            target == "pass.kv.disk_spill.dir" ||
            target == "obs.telemetry.slot_pool_stats_out" ||
            target == "obs.telemetry.hetero_trace_out" ||
            target == "pass.spec.auto_select.internal_auto_draft") {
            reject_config_placeholder(key_label, val);
            if (val.find('\0') != std::string_view::npos) {
                throw Error(Failure::invalid_group, "path option must not contain embedded NUL");
            }
            out_entry.value = std::string(val);
            return true;
        }
        if (target == "pass.kv.tiered_m3.pinned_scratch" && is_env_origin) {
            const bool disabled = (raw_value_in == "0" || raw_value_in == "off" || raw_value_in == "OFF" ||
                                   raw_value_in == "false" || raw_value_in == "FALSE");
            out_entry.value = !disabled;
            return true;
        }
        if (target == "pass.cap.joint_solver.kv_b1_cpu_layers") {
            // Legacy entrypoints accept integer [0..4096] only (reject "auto"/"off").
            const auto u = parse_config_u64(key_label, val, 0ULL, 4096ULL);
            out_entry.value = static_cast<std::int64_t>(u);
            return true;
        }
        if (target == "pass.kv.warm_cache.pages") {
            // Legacy entrypoints accept integer [0..1024] only (reject "auto"/"off").
            const auto u = parse_config_u64(key_label, val, 0ULL, 1024ULL);
            out_entry.value = static_cast<std::int64_t>(u);
            return true;
        }
        if (target == "pass.kv.tiered_m3.hot_pages") {
            // Legacy entrypoints accept integer [0..16384] only (reject "auto").
            const auto u = parse_config_u64(key_label, val, 0ULL, 16384ULL);
            out_entry.value = static_cast<std::int64_t>(u);
            return true;
        }
        if (target == "pass.kv.streaming_qsa.cs_tokens") {
            // Legacy entrypoints accept uint32 only (reject "auto").
            const auto u = parse_config_u64(key_label, val, 0ULL,
                                            static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()));
            out_entry.value = static_cast<std::int64_t>(u);
            return true;
        }
        // Strict 0|1 legacy booleans matching RuntimeOptions::parse_option / env_bool.
        if (target == "pass.guard.hw_compat.group_identity_check" ||
            target == "pass.moe.paged_pool.cs_pretouch" ||
            target == "pass.io.storage_engine.expert_fadv_random" ||
            target == "pass.io.storage_engine.expert_fadv_dontneed" ||
            target == "pass.io.storage_engine.nonexpert_pack_madv_seq" ||
            target == "pass.moe.async_pipeline.prefill_double_buffer" ||
            target == "pass.moe.async_pipeline.prefill_coalesce_read" ||
            target == "pass.io.storage_engine.sched_d21" ||
            target == "pass.io.storage_engine.p0_pause_p2" ||
            target == "pass.io.storage_engine.p2_cancel_roles" ||
            target == "pass.io.storage_engine.p2_role_ready") {
            out_entry.value = parse_config_bool(key_label, val);
            return true;
        }
        if (target == "pass.kv.tiered_m3.exec") {
            const auto em = parse_config_kv_b2_exec_mode(key_label, val);
            out_entry.value = std::string(kv_b2_exec_mode_name(em));
            return true;
        }
        if (target == "pass.kv.tiered_m3.cold_dtype") {
            const auto cd = parse_config_kv_b3_cold_dtype(key_label, val);
            out_entry.value = std::string(kv_b3_cold_dtype_name(cd));
            return true;
        }
        if (target == "pass.kv.tiered_m3.summary_dtype") {
            const auto sd = parse_config_kv_b3_summary_dtype(key_label, val);
            out_entry.value = std::string(kv_b3_summary_dtype_name(sd));
            return true;
        }
        if (target == "pass.kv.warm_cache.dtype") {
            const auto wd = parse_config_kv_b3_warm_dtype(key_label, val);
            out_entry.value = std::string(kv_b3_warm_dtype_name(wd));
            return true;
        }
        if (target == "pass.kv.streaming_qsa.granularity") {
            const auto gr = parse_config_kv_streaming_granularity(key_label, val);
            out_entry.value = std::string(kv_streaming_granularity_name(gr));
            return true;
        }
        if (target == "pass.kv.streaming_qsa.mode" || target == "pass.kv.disk_spill.direct_io") {
            reject_config_placeholder(key_label, val);
            // Legacy parse_config_flex_bool(..., allow_auto_true=true) maps "auto" -> true ("on").
            if (equals_ci(val, "auto") ||
                val == "1" || equals_ci(val, "on") || equals_ci(val, "true") || equals_ci(val, "yes")) {
                out_entry.value = std::string("on");
            } else if (val == "0" || equals_ci(val, "off") || equals_ci(val, "false") || equals_ci(val, "no")) {
                out_entry.value = std::string("off");
            } else {
                throw Error(Failure::invalid_group, "invalid tri-mode value '" + std::string(val) + "'");
            }
            return true;
        }
        if (target == "pass.kv.streaming_qsa.cs_ratio") {
            const double r = parse_config_double(key_label, val, 0.0, 1.0);
            if (!(r > 0.0 && r <= 1.0)) {
                throw Error(Failure::invalid_group, "invalid kv-streaming-cs-ratio='" + std::string(val) + "'");
            }
            out_entry.value = r;
            return true;
        }
        if (target == "pass.kv.elastic_tail.borrow") {
            reject_config_placeholder(key_label, val);
            if (equals_ci(val, "off") || val == "0" || equals_ci(val, "false")) {
                out_entry.value = std::string("off");
            } else if (equals_ci(val, "auto")) {
                out_entry.value = std::string("auto");
            } else if (equals_ci(val, "on") || val == "1" || equals_ci(val, "true")) {
                out_entry.value = std::string("on");
            } else {
                throw Error(Failure::invalid_group, "invalid kv-elastic-borrow='" + std::string(val) + "'");
            }
            return true;
        }
        if (target == "pass.spec.runtime_control.adaptive_policy") {
            reject_config_placeholder(key_label, val);
            if (equals_ci(val, "legacy_bytes") || equals_ci(val, "legacy") || equals_ci(val, "bytes")) {
                out_entry.value = std::string("legacy_bytes");
            } else if (equals_ci(val, "exposed_ratio") || equals_ci(val, "exposed") || equals_ci(val, "ratio")) {
                out_entry.value = std::string("exposed_ratio");
            } else if (equals_ci(val, "rel_acc")) {
                out_entry.value = std::string("rel_acc");
            } else {
                throw Error(Failure::invalid_group, "invalid spec adaptive policy '" + std::string(val) + "'");
            }
            return true;
        }
        if (target == "pass.sched.slot_batching.mixed_prefill_cap") {
            reject_config_placeholder(key_label, val);
            if (equals_ci(val, "auto")) {
                out_entry.value = std::string("auto");
            } else if (equals_ci(val, "off") || val == "0" || equals_ci(val, "false")) {
                out_entry.value = std::string("off");
            } else {
                const auto u = parse_config_u64(key_label, val, 1ULL, 1048576ULL);
                out_entry.value = static_cast<std::int64_t>(u);
            }
            return true;
        }

        // Generic handling via schema for remaining Bool / TriMode / Int64 / AutoOrInt keys.
        const PassParamSchema * schema = find_section_param_schema(out_table, out_key);
        if (!schema) {
            push_err(out_diags, file, line, col, "unknown_key",
                     "no schema found for canonical target '" + std::string(target) + "'");
            return false;
        }
        if (schema->type == ParamType::Bool) {
            reject_config_placeholder(key_label, val);
            if (val == "1" || equals_ci(val, "on") || equals_ci(val, "true") || equals_ci(val, "yes")) {
                out_entry.value = true;
            } else if (val == "0" || equals_ci(val, "off") || equals_ci(val, "false") || equals_ci(val, "no")) {
                out_entry.value = false;
            } else {
                throw Error(Failure::invalid_group, "invalid boolean '" + std::string(val) + "'");
            }
            return true;
        }
        if (schema->type == ParamType::TriMode) {
            reject_config_placeholder(key_label, val);
            if (equals_ci(val, "auto")) {
                out_entry.value = std::string("auto");
            } else if (val == "1" || equals_ci(val, "on") || equals_ci(val, "true")) {
                out_entry.value = std::string("on");
            } else if (val == "0" || equals_ci(val, "off") || equals_ci(val, "false")) {
                out_entry.value = std::string("off");
            } else {
                throw Error(Failure::invalid_group, "invalid tri-mode '" + std::string(val) + "'");
            }
            return true;
        }
        if (schema->type == ParamType::Int64 || schema->type == ParamType::AutoOrInt) {
            if (schema->type == ParamType::AutoOrInt && schema->allow_auto_keyword && equals_ci(val, "auto")) {
                out_entry.value = std::string("auto");
                return true;
            }
            if (schema->type == ParamType::AutoOrInt && schema->allow_off_keyword && equals_ci(val, "off")) {
                out_entry.value = std::string("off");
                return true;
            }
            const std::uint64_t lo = schema->has_int_bounds && schema->int_min > 0
                ? static_cast<std::uint64_t>(schema->int_min) : 0ULL;
            const std::uint64_t hi = schema->has_int_bounds
                ? static_cast<std::uint64_t>(schema->int_max) : std::numeric_limits<std::uint64_t>::max();
            const std::uint64_t u = parse_config_u64(key_label, val, lo, hi);
            if (out_key == "page_tokens" && u != 16 && u != 32 && u != 64 && u != 128 && u != 256) {
                throw Error(Failure::invalid_group, "invalid page_tokens (expected 16|32|64|128|256)");
            }
            if (out_key == "bypass_tokens" && u != 0 && u < 128) {
                throw Error(Failure::invalid_group, "invalid bypass_tokens (expected 0 or 128..262144)");
            }
            out_entry.value = static_cast<std::int64_t>(u);
            return true;
        }
        reject_config_placeholder(key_label, val);
        out_entry.value = std::string(val);
        return true;
    } catch (const std::exception & err) {
        push_err(out_diags, file, line, col, "invalid_value_type", err.what());
        return false;
    }
}

bool parse_legacy_flat_cfg(const std::string & text,
                           const std::string & file,
                           TomlDocument & out_doc,
                           std::vector<ParseDiagnostic> & out_diags) {
    out_doc = TomlDocument{};
    out_doc.source_path = file;
    out_doc.detected_format = ConfigFormat::LegacyFlatCfg;
    out_doc.schema_version = 1;

    std::set<std::string> seen_targets;
    std::uint32_t lineno = 0u;
    std::size_t pos = 0u;
    const std::size_t n = text.size();
    while (pos < n) {
        ++lineno;
        const std::size_t nl = text.find('\n', pos);
        const std::size_t line_end = (nl == std::string::npos) ? n : nl;
        std::string_view line_sv = std::string_view(text).substr(pos, line_end - pos);
        if (!line_sv.empty() && line_sv.back() == '\r') {
            line_sv.remove_suffix(1u);
        }
        pos = (nl == std::string::npos) ? n : (nl + 1u);

        const std::string_view trimmed = trim_hws(line_sv);
        if (trimmed.empty() || trimmed.front() == '#') {
            continue;
        }
        if (trimmed.front() == '[') {
            push_err(out_diags, file, lineno, 1u, "mixed_legacy_and_section_syntax",
                     "section header '" + std::string(trimmed) +
                     "' cannot be mixed with flat legacy .cfg syntax");
            return false;
        }
        const std::size_t eq = trimmed.find('=');
        if (eq == std::string_view::npos) {
            push_err(out_diags, file, lineno, 1u, "syntax_error",
                     "malformed flat .cfg line (missing '='): " + std::string(trimmed));
            return false;
        }
        const std::string_view raw_key = trim_hws(trimmed.substr(0u, eq));
        const std::string_view raw_val = trim_hws(trimmed.substr(eq + 1u));
        if (raw_key.empty()) {
            push_err(out_diags, file, lineno, 1u, "syntax_error", "empty key in flat .cfg line");
            return false;
        }
        if (raw_key == "schema_version") {
            push_err(out_diags, file, lineno, 1u, "mixed_legacy_and_section_syntax",
                     "'schema_version' cannot be mixed with flat legacy .cfg syntax");
            return false;
        }

        std::string table_name;
        std::string canon_key;
        TomlEntry entry{};
        if (!translate_legacy_kv(raw_key, raw_val, file, lineno,
                                 static_cast<std::uint32_t>(eq + 2u),
                                 kEntrypointLegacyCfg, table_name, canon_key, entry, out_diags)) {
            return false;
        }
        const std::string qualified = table_name + "." + canon_key;
        if (!seen_targets.insert(qualified).second) {
            push_err(out_diags, file, lineno, 1u, "duplicate_key",
                     "duplicate or conflicting alias option '" + std::string(raw_key) +
                     "' targeting '" + qualified + "'");
            return false;
        }
        out_doc.tables[table_name].emplace(std::move(canon_key), std::move(entry));
    }
    return !has_error_diag(out_diags);
}

// Auto-detect StrictToml vs LegacyFlatCfg (and detect mixed flat + section syntax in .cfg).
bool detect_config_format(const std::string & text,
                          const std::string & source_path,
                          ConfigFormat & out_fmt,
                          std::vector<ParseDiagnostic> & out_diags) {
    if (ends_with_ci(source_path, ".toml")) {
        out_fmt = ConfigFormat::StrictToml;
        return true;
    }

    bool saw_first_non_empty = false;
    bool first_is_toml = false;
    bool saw_section = false;
    bool saw_flat_before_section = false;
    std::uint32_t mixed_line = 0u;

    std::uint32_t lineno = 0u;
    std::size_t pos = 0u;
    while (pos < text.size()) {
        ++lineno;
        const std::size_t nl = text.find('\n', pos);
        const std::size_t end = (nl == std::string::npos) ? text.size() : nl;
        std::string_view line = std::string_view(text).substr(pos, end - pos);
        if (!line.empty() && line.back() == '\r') {
            line.remove_suffix(1u);
        }
        pos = (nl == std::string::npos) ? text.size() : (nl + 1u);

        const std::string_view trimmed = trim_hws(line);
        if (trimmed.empty() || trimmed.front() == '#') {
            continue;
        }
        const bool is_sec = (trimmed.front() == '[');
        const bool is_schema_ver =
            (trimmed.size() >= 14u && trimmed.substr(0u, 14u) == "schema_version" &&
             (trimmed.size() == 14u || trimmed[14u] == ' ' || trimmed[14u] == '\t' || trimmed[14u] == '='));

        if (!saw_first_non_empty) {
            saw_first_non_empty = true;
            first_is_toml = (is_sec || is_schema_ver);
        }
        if (is_sec) {
            saw_section = true;
            if (saw_flat_before_section && mixed_line == 0u) {
                mixed_line = lineno;
            }
        } else if (!is_schema_ver && !saw_section) {
            saw_flat_before_section = true;
            if (first_is_toml && mixed_line == 0u) {
                mixed_line = lineno;
            }
        }
    }

    if ((saw_section || first_is_toml) && saw_flat_before_section) {
        push_err(out_diags, source_path, mixed_line > 0u ? mixed_line : 1u, 1u,
                 "mixed_legacy_and_section_syntax",
                 "cannot mix flat legacy keys and TOML header/section syntax in the same .cfg file");
        return false;
    }

    out_fmt = first_is_toml ? ConfigFormat::StrictToml : ConfigFormat::LegacyFlatCfg;
    return true;
}

void split_qualified_key(std::string_view qualified, std::string & out_table, std::string & out_key) {
    const std::size_t dot = qualified.rfind('.');
    if (dot == std::string_view::npos) {
        out_table.clear();
        out_key = std::string(qualified);
    } else {
        out_table = std::string(qualified.substr(0u, dot));
        out_key = std::string(qualified.substr(dot + 1u));
    }
}

void apply_pass_delta(std::vector<PassId> & enables,
                      std::vector<PassId> & disables,
                      PassId pid,
                      bool is_enable) {
    auto erase_id = [](std::vector<PassId> & vec, PassId target) {
        vec.erase(std::remove(vec.begin(), vec.end(), target), vec.end());
    };
    auto insert_sorted_unique = [](std::vector<PassId> & vec, PassId target) {
        if (std::find(vec.begin(), vec.end(), target) == vec.end()) {
            vec.push_back(target);
            std::sort(vec.begin(), vec.end(), [](PassId a, PassId b) {
                return static_cast<std::uint8_t>(a) < static_cast<std::uint8_t>(b);
            });
        }
    };
    if (is_enable) {
        erase_id(disables, pid);
        insert_sorted_unique(enables, pid);
    } else {
        erase_id(enables, pid);
        insert_sorted_unique(disables, pid);
    }
}

bool is_auto_intent_value(const TomlValue & val) noexcept {
    if (std::holds_alternative<std::string>(val)) {
        return std::get<std::string>(val) == "auto";
    }
    return false;
}

bool is_pass_off_compatible_with_disable(std::string_view table_name,
                                         std::string_view key,
                                         const TomlValue & val) noexcept {
    if (std::holds_alternative<std::string>(val)) {
        const std::string_view s = std::get<std::string>(val);
        if (s == "off") {
            if (key == "mode" || key == "borrow" || key == "slot_pool" ||
                key == "overlap" || key == "h2d" || key == "dual_branch" ||
                key == "expert_aware" || key == "mixed_prefill_cap" ||
                key == "concurrency_gate" || key == "adaptive_d") {
                return true;
            }
            if (table_name == "pass.kv.tiered_m3" && key == "cold_dtype") {
                return true;
            }
            if (table_name == "pass.kv.warm_cache" && key == "pages") {
                return true;
            }
            if (table_name == "pass.guard.desktop_vram" && key == "guard") {
                return true;
            }
        }
        if (table_name == "pass.kv.disk_spill" && key == "dir" && s.empty()) {
            return true;
        }
    }
    if (std::holds_alternative<bool>(val) && !std::get<bool>(val)) {
        if (table_name == "pass.kv.tiered_m3" && key == "sparse") {
            return true;
        }
    }
    if (std::holds_alternative<std::int64_t>(val) && std::get<std::int64_t>(val) == 0) {
        if (table_name == "pass.kv.warm_cache" && key == "pages") {
            return true;
        }
    }
    return false;
}

bool is_pass_hard_disable_for_enable(std::string_view table_name,
                                     std::string_view key,
                                     const TomlValue & val) noexcept {
    if (std::holds_alternative<std::string>(val)) {
        const std::string_view s = std::get<std::string>(val);
        if (s == "off") {
            if (key == "mode" || key == "borrow" || key == "slot_pool" || key == "overlap") {
                return true;
            }
            if (table_name == "pass.kv.warm_cache" && key == "pages") {
                return true;
            }
            if (table_name == "pass.guard.desktop_vram" && key == "guard") {
                return true;
            }
        }
        if (table_name == "pass.kv.disk_spill" && key == "dir" && s.empty()) {
            return true;
        }
    }
    if (std::holds_alternative<std::int64_t>(val) && std::get<std::int64_t>(val) == 0) {
        if (table_name == "pass.kv.warm_cache" && key == "pages") {
            return true;
        }
    }
    return false;
}

std::optional<PassId> classify_control_field(std::string_view table_name,
                                             std::string_view key,
                                             const TomlValue & val,
                                             ControlFieldIntent & out_intent) noexcept {
    return classify_pass_control_field(table_name, key, val, out_intent);
}

void erase_pass_id(std::vector<PassId> & vec, PassId target) {
    vec.erase(std::remove(vec.begin(), vec.end(), target), vec.end());
}

void shadow_disabled_pass_fields(RequestedConfig & req, PassId pid) {
    const std::string prefix = "pass." + std::string(pass_id_name(pid)) + ".";
    for (auto it = req.field_intents.begin(); it != req.field_intents.end();) {
        if (it->first.size() > prefix.size() &&
            it->first.compare(0u, prefix.size(), prefix) == 0) {
            it = req.field_intents.erase(it);
        } else {
            ++it;
        }
    }
}

void clear_lower_hard_disable_fields_on_enable(RequestedConfig & req, PassId pid) {
    auto erase_if_matches = [&](const std::string & qk, const std::function<bool(const std::string &)> & pred) {
        if (const auto it = req.field_intents.find(qk); it != req.field_intents.end()) {
            if (pred(it->second.resolved_literal)) {
                req.field_intents.erase(it);
            }
        }
    };
    auto is_off = [](const std::string & v) { return v == "off"; };
    switch (pid) {
        case PassId::MoeColdCpu:
            erase_if_matches("pass.moe.cold_cpu.mode", is_off);
            break;
        case PassId::MoeAsyncPipeline:
            erase_if_matches("pass.moe.async_pipeline.overlap", is_off);
            break;
        case PassId::KvWarmCache:
            erase_if_matches("pass.kv.warm_cache.pages", [](const std::string & v) { return v == "off" || v == "0"; });
            break;
        case PassId::KvDiskSpill:
            erase_if_matches("pass.kv.disk_spill.dir", [](const std::string & v) { return v.empty(); });
            break;
        case PassId::KvStreamingQsa:
            erase_if_matches("pass.kv.streaming_qsa.mode", is_off);
            break;
        case PassId::KvElasticTail:
            erase_if_matches("pass.kv.elastic_tail.borrow", is_off);
            break;
        case PassId::SpecAutoSelect:
            erase_if_matches("pass.spec.auto_select.mode", is_off);
            break;
        case PassId::KvTieredM3:
            erase_if_matches("pass.cap.joint_solver.kv_offload_mode",
                             [](const std::string & v) { return v == "tier_a" || v == "off" || v == "b1_hybrid"; });
            break;
        case PassId::GuardDesktopVram:
            erase_if_matches("pass.guard.desktop_vram.guard", is_off);
            break;
        case PassId::BackendKernelTuning:
            erase_if_matches("pass.backend.kernel_tuning.hip_rdna3_mmvq_mode",
                             [](const std::string & v) { return v == "standard"; });
            erase_if_matches("pass.backend.kernel_tuning.vk_inkling2_fusion", is_off);
            erase_if_matches("pass.backend.kernel_tuning.vk_mmid_small_batch", is_off);
            break;
        default:
            break;
    }
}

void record_pass_directive(RequestedConfig & req,
                           PassId pid,
                           bool is_enable,
                           ValueSource src,
                           const std::string & src_file,
                           std::uint32_t line) {
    apply_pass_delta(req.explicit_enable_passes, req.explicit_disable_passes, pid, is_enable);
    req.pass_directive_provenance[pid] = PassDirectiveProvenance{pid, is_enable, src, src_file, line};
    if (!is_enable) {
        if (pid == PassId::GuardDesktopVram) {
            // -guard.desktop_vram requests disabling gui_delta only; preserve max_pct / uma_reserve / driver_reserve.
            if (const auto git = req.field_intents.find("pass.guard.desktop_vram.guard");
                git != req.field_intents.end() && git->second.resolved_literal != "off") {
                req.field_intents.erase(git);
            }
            req.desktop_guard_off_via_minus_pass = true;
            req.desktop_guard_off_via_legacy_entrypoint = false;
        } else {
            shadow_disabled_pass_fields(req, pid);
        }
        if (pid == PassId::KvTieredM3) {
            constexpr std::string_view kWarmPrefix = "pass.kv.warm_cache.";
            for (auto it = req.field_intents.begin(); it != req.field_intents.end();) {
                const bool earlier = static_cast<int>(it->second.source) < static_cast<int>(src) ||
                    (it->second.source == src && it->second.source_file != src_file);
                const bool is_warm = it->first.size() > kWarmPrefix.size() &&
                    it->first.compare(0u, kWarmPrefix.size(), kWarmPrefix) == 0;
                const bool is_b2_mode =
                    (it->first == "pass.cap.joint_solver.kv_offload_mode" &&
                     it->second.resolved_literal == "b2_paged");
                if (earlier && (is_warm || is_b2_mode)) {
                    it = req.field_intents.erase(it);
                } else {
                    ++it;
                }
            }
            if (const auto pit = req.pass_directive_provenance.find(PassId::KvWarmCache);
                pit != req.pass_directive_provenance.end() && pit->second.is_enable &&
                (static_cast<int>(pit->second.source) < static_cast<int>(src) ||
                 (pit->second.source == src && pit->second.source_file != src_file))) {
                erase_pass_id(req.explicit_enable_passes, PassId::KvWarmCache);
                req.pass_directive_provenance.erase(pit);
            }
        }
    } else {
        clear_lower_hard_disable_fields_on_enable(req, pid);
        if (pid == PassId::GuardDesktopVram) {
            if (const auto git = req.field_intents.find("pass.guard.desktop_vram.guard");
                git != req.field_intents.end() && git->second.resolved_literal != "on") {
                req.field_intents.erase(git);
            }
            req.desktop_guard_off_via_minus_pass = false;
            req.desktop_guard_off_via_legacy_entrypoint = false;
        }
    }
}

void reconcile_field_with_pass_directives(RequestedConfig & req,
                                          std::string_view table_name,
                                          std::string_view key,
                                          const TomlValue & val,
                                          ValueSource src,
                                          bool skip_self_pass_reconcile = false) {
    if (table_name == "pass.cap.joint_solver" && key == "kv_offload_mode" &&
        std::holds_alternative<std::string>(val)) {
        const std::string_view mode_s = std::get<std::string>(val);
        if (mode_s != "auto") {
            auto clear_strictly_lower_enable = [&](PassId target_pid) {
                const auto pit = req.pass_directive_provenance.find(target_pid);
                if (pit != req.pass_directive_provenance.end() && pit->second.is_enable &&
                    static_cast<int>(src) > static_cast<int>(pit->second.source)) {
                    erase_pass_id(req.explicit_enable_passes, target_pid);
                    req.pass_directive_provenance.erase(pit);
                }
            };
            clear_strictly_lower_enable(PassId::KvStreamingQsa);
            if (mode_s == "tier_a" || mode_s == "off" || mode_s == "b1_hybrid") {
                clear_strictly_lower_enable(PassId::KvWarmCache);
            }
        }
    }
    if (skip_self_pass_reconcile) {
        return;
    }
    ControlFieldIntent intent = ControlFieldIntent::None;
    const auto pid = classify_control_field(table_name, key, val, intent);
    if (!pid.has_value() || intent == ControlFieldIntent::None) {
        return;
    }
    const auto it = req.pass_directive_provenance.find(*pid);
    if (it == req.pass_directive_provenance.end()) {
        return;
    }
    // Higher-precedence (or later file in same tier) activating/auto control field overrides lower -<pass>;
    // higher-precedence disabling control field overrides lower +<pass>.
    if (static_cast<int>(src) >= static_cast<int>(it->second.source)) {
        if (!it->second.is_enable &&
            (intent == ControlFieldIntent::Enable || intent == ControlFieldIntent::Auto)) {
            erase_pass_id(req.explicit_disable_passes, *pid);
            req.pass_directive_provenance.erase(it);
        } else if (it->second.is_enable && intent == ControlFieldIntent::Disable) {
            erase_pass_id(req.explicit_enable_passes, *pid);
            req.pass_directive_provenance.erase(it);
        }
    }
}

// Shared environment-variable merge helper used by both merge_config_layers()
// and build_requested_config_from_legacy_layers() to guarantee uniform legacy env semantics.
bool merge_env_layer(const std::map<std::string, std::string> & env_vars,
                     RequestedConfig & out_request,
                     std::vector<ParseDiagnostic> & out_diags,
                     bool defer_pinned_sync_env_conflict = false) {
    for (const auto & kv : env_vars) {
        if (!kv.second.empty() && is_retired_legacy_env(kv.first)) {
            push_err(out_diags, "<env>", 0u, 0u, "retired_key",
                     "retired environment variable '" + kv.first + "' is forbidden");
            return false;
        }
    }

    std::map<std::string, std::vector<std::pair<std::string, std::string>>> env_by_target;
    for (const auto & kv : env_vars) {
        if (kv.second.empty()) {
            continue;
        }
        const LegacyAliasEntry * alias = find_legacy_alias_by_env(kv.first);
        if (!alias) {
            continue;
        }
        env_by_target[std::string(alias->canonical_target)].emplace_back(kv.first, kv.second);
    }

    auto is_pass_explicitly_disabled = [&](PassId pid) noexcept -> bool {
        return std::find(out_request.explicit_disable_passes.begin(),
                         out_request.explicit_disable_passes.end(),
                         pid) != out_request.explicit_disable_passes.end();
    };

    // Check if a higher layer already fixed kv_offload_mode to a non-auto value.
    bool higher_non_auto_kv_mode = false;
    if (const auto km_it = out_request.field_intents.find("pass.cap.joint_solver.kv_offload_mode");
        km_it != out_request.field_intents.end() && km_it->second.resolved_literal != "auto") {
        higher_non_auto_kv_mode = true;
    }
    // Check if a higher layer already fixed io_engine=pread or direct_io=off.
    bool higher_direct_slots_suppressed = false;
    if (const auto ie_it = out_request.field_intents.find("pass.io.storage_engine.io_engine");
        ie_it != out_request.field_intents.end() && ie_it->second.resolved_literal == "pread") {
        higher_direct_slots_suppressed = true;
    }
    if (const auto di_it = out_request.field_intents.find("pass.io.storage_engine.direct_io");
        di_it != out_request.field_intents.end() && di_it->second.resolved_literal == "off") {
        higher_direct_slots_suppressed = true;
    }

    for (const auto & tkv : env_by_target) {
        const std::string & target = tkv.first;
        const bool is_direct_io_target = (target == "pass.io.storage_engine.direct_io");
        const bool is_pinned_sync_target = (target == "pass.moe.async_pipeline.pinned_sync");
        const bool is_kv_streaming_target = (target == "pass.kv.streaming_qsa.mode");
        const bool is_direct_slots_target = (target == "pass.io.storage_engine.io_uring_direct_slots");

        const bool higher_field_set =
            (target == "plan.auto_opt" && out_request.auto_opt_explicit.has_value()) ||
            (target == "plan.passes" && !out_request.meta_preset_base.empty()) ||
            (out_request.field_intents.find(target) != out_request.field_intents.end());

        bool pass_disabled = false;
        {
            std::string tname;
            std::string tkey;
            split_qualified_key(target, tname, tkey);
            constexpr std::string_view kPassPrefix = "pass.";
            if (tname.size() > kPassPrefix.size() &&
                tname.compare(0u, kPassPrefix.size(), kPassPrefix) == 0) {
                const auto pid = parse_pass_id(tname.substr(kPassPrefix.size()));
                if (pid.has_value() && is_pass_explicitly_disabled(*pid) &&
                    !(*pid == PassId::GuardDesktopVram && tkey != "guard")) {
                    pass_disabled = true;
                }
            }
        }

        // Legacy parity rules for env validation timing:
        // 1. PPR_DIRECT_IO / PPR_IO_URING_DIRECT conflict is ALWAYS validated even if CLI overrides direct-io.
        // 2. PPR_KV_STREAMING is skipped when higher layer set non-auto kv_offload_mode.
        // 3. PPR_HIP_PINNED_SYNC / PPR_CUDA_PINNED_SYNC is G6 process-immutable: only skipped when a higher
        //    layer explicitly set pinned_sync itself (NEVER bypassed by -moe.async_pipeline).
        // 4. PPR_IO_URING_DIRECT_SLOTS is skipped when higher layer set io_engine=pread or direct_io=off.
        if (is_kv_streaming_target && (higher_field_set || higher_non_auto_kv_mode || pass_disabled)) {
            continue;
        }
        if (is_direct_slots_target && (higher_field_set || higher_direct_slots_suppressed || pass_disabled)) {
            continue;
        }
        if (is_pinned_sync_target) {
            if (higher_field_set || defer_pinned_sync_env_conflict) {
                continue;
            }
            // Do NOT skip on pass_disabled (-moe.async_pipeline) so conflicting HIP/CUDA pinned-sync still fails closed.
        } else if (!is_direct_io_target) {
            if (higher_field_set || pass_disabled) {
                continue;
            }
        }

        std::optional<std::string> first_lit;
        std::string first_env_name;
        TomlEntry winning_entry{};
        for (const auto & ev : tkv.second) {
            std::string tname;
            std::string ckey;
            TomlEntry parsed_entry{};
            if (!translate_legacy_kv(ev.first, ev.second, "<env>", 0u, 0u, kEntrypointEnv,
                                     tname, ckey, parsed_entry, out_diags)) {
                return false;
            }
            const std::string lit = format_toml_value_literal(parsed_entry.value);
            if (!first_lit.has_value()) {
                first_lit = lit;
                first_env_name = ev.first;
                winning_entry = std::move(parsed_entry);
            } else if (*first_lit != lit) {
                push_err(out_diags, "<env>", 0u, 0u, "duplicate_key",
                         "conflicting environment variables '" + first_env_name + "' ('" + *first_lit +
                         "') and '" + ev.first + "' ('" + lit + "') for '" + target + "'");
                return false;
            }
        }

        // For direct_io (validated unconditionally above) or pinned_sync under disabled pass,
        // do not overwrite higher-precedence value or re-inject fields into a disabled pass.
        if (!first_lit.has_value() || higher_field_set || pass_disabled) {
            continue;
        }
        if (target == "plan.auto_opt") {
            out_request.auto_opt_explicit = (std::get<std::string>(winning_entry.value) == "on");
            out_request.auto_opt_source = ValueSource::Env;
            out_request.auto_opt_source_file = first_env_name;
            continue;
        }
        if (target == "plan.passes") {
            const auto & list = std::get<std::vector<std::string>>(winning_entry.value);
            if (!list.empty()) {
                out_request.meta_preset_base = list[0];
                out_request.meta_preset_source = ValueSource::Env;
                out_request.meta_preset_source_file = first_env_name;
            }
            continue;
        }
        FieldProvenance prov{};
        prov.qualified_key = target;
        prov.intent_state = is_auto_intent_value(winning_entry.value)
            ? ValueIntentState::ExplicitAuto
            : ValueIntentState::ExplicitValue;
        prov.source = ValueSource::Env;
        prov.source_file = first_env_name;
        prov.resolved_literal = *first_lit;
        prov.reason = "env:" + first_env_name;
        out_request.field_intents[target] = std::move(prov);
        if (target == "pass.guard.desktop_vram.guard") {
            out_request.desktop_guard_off_via_legacy_entrypoint = (*first_lit == "off");
            if (*first_lit != "off") {
                out_request.desktop_guard_off_via_minus_pass = false;
            }
        }

        if (target == "pass.guard.device_placement.tensor_split" &&
            std::holds_alternative<std::vector<double>>(winning_entry.value)) {
            out_request.explicit_tensor_split = std::get<std::vector<double>>(winning_entry.value);
        }
    }
    return true;
}

bool parse_i64_checked(const std::string & text, std::int64_t & out_val) noexcept {
    if (text.empty()) {
        return false;
    }
    char * end = nullptr;
    errno = 0;
    const long long v = std::strtoll(text.c_str(), &end, 10);
    if (errno != 0 || end != text.c_str() + text.size()) {
        return false;
    }
    out_val = static_cast<std::int64_t>(v);
    return true;
}

bool parse_f64_checked(const std::string & text, double & out_val) noexcept {
    try {
        return parse_f64_classic(text, out_val);
    } catch (...) {
        return false;
    }
}

} // namespace

std::string format_parse_diagnostic(const ParseDiagnostic & diag) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << "[ppr-cfg] " << (diag.is_warning ? "WARN " : "ERROR ");
    if (!diag.file.empty()) {
        oss << diag.file;
    } else {
        oss << "<input>";
    }
    if (diag.line > 0u) {
        oss << ':' << diag.line << ':' << (diag.col > 0u ? diag.col : 1u);
    }
    oss << ": " << diag.code << ": " << diag.message;
    return oss.str();
}

std::optional<PassId> classify_pass_control_field(std::string_view table_name,
                                                  std::string_view key,
                                                  const TomlValue & val,
                                                  ControlFieldIntent & out_intent) noexcept {
    out_intent = ControlFieldIntent::None;
    // Cross-pass control key: cap.joint_solver.kv_offload_mode governs kv.tiered_m3 activation.
    if (table_name == "pass.cap.joint_solver" && key == "kv_offload_mode") {
        if (std::holds_alternative<std::string>(val)) {
            const std::string_view s = std::get<std::string>(val);
            if (s == "b2_paged") {
                out_intent = ControlFieldIntent::Enable;
                return PassId::KvTieredM3;
            }
            if (s == "tier_a" || s == "off" || s == "b1_hybrid") {
                out_intent = ControlFieldIntent::Disable;
                return PassId::KvTieredM3;
            }
            if (s == "auto") {
                out_intent = ControlFieldIntent::Auto;
                return PassId::KvTieredM3;
            }
        }
        return std::nullopt;
    }

    constexpr std::string_view kPassPrefix = "pass.";
    if (table_name.size() <= kPassPrefix.size() ||
        table_name.compare(0u, kPassPrefix.size(), kPassPrefix) != 0) {
        return std::nullopt;
    }
    std::optional<PassId> pid;
    if (is_desktop_vram_device_table_name(table_name)) {
        pid = PassId::GuardDesktopVram;
    } else {
        pid = parse_pass_id(table_name.substr(kPassPrefix.size()));
    }
    if (!pid.has_value()) {
        return std::nullopt;
    }

    if (std::holds_alternative<std::string>(val)) {
        const std::string_view s = std::get<std::string>(val);
        if ((*pid == PassId::MoeColdCpu && key == "mode") ||
            (*pid == PassId::KvStreamingQsa && key == "mode") ||
            (*pid == PassId::SpecAutoSelect && key == "mode") ||
            (*pid == PassId::KvElasticTail && key == "borrow") ||
            (*pid == PassId::MoeAsyncPipeline && key == "overlap") ||
            (*pid == PassId::GuardDesktopVram && key == "guard")) {
            if (s == "on") out_intent = ControlFieldIntent::Enable;
            else if (s == "auto") out_intent = ControlFieldIntent::Auto;
            else if (s == "off") out_intent = ControlFieldIntent::Disable;
            return pid;
        }
        if (*pid == PassId::KvTieredM3 && key == "cold_dtype") {
            out_intent = (s != "off") ? ControlFieldIntent::Enable : ControlFieldIntent::None;
            return pid;
        }
        if (*pid == PassId::KvWarmCache && key == "pages") {
            if (s == "off") out_intent = ControlFieldIntent::Disable;
            else if (s == "auto") out_intent = ControlFieldIntent::Auto;
            return pid;
        }
        if (*pid == PassId::KvDiskSpill && key == "dir") {
            out_intent = s.empty() ? ControlFieldIntent::Disable : ControlFieldIntent::Enable;
            return pid;
        }
        if (*pid == PassId::SchedSlotBatching && (key == "expert_aware" || key == "mixed_prefill_cap")) {
            if (s == "on") out_intent = ControlFieldIntent::Enable;
            else if (s == "auto") out_intent = ControlFieldIntent::Auto;
            return pid;
        }
        if (*pid == PassId::SpecRuntimeControl && (key == "concurrency_gate" || key == "adaptive_d")) {
            if (s == "on") out_intent = ControlFieldIntent::Enable;
            else if (s == "auto") out_intent = ControlFieldIntent::Auto;
            return pid;
        }
        if (*pid == PassId::BackendKernelTuning) {
            if (key == "hip_rdna3_mmvq_mode") {
                if (s == "tuned") out_intent = ControlFieldIntent::Enable;
                else if (s == "auto") out_intent = ControlFieldIntent::Auto;
            } else if (key == "vk_inkling2_fusion" || key == "vk_mmid_small_batch") {
                if (s == "on") out_intent = ControlFieldIntent::Enable;
                else if (s == "auto") out_intent = ControlFieldIntent::Auto;
            }
            return pid;
        }
    } else if (std::holds_alternative<bool>(val)) {
        if (*pid == PassId::KvTieredM3 && key == "sparse") {
            out_intent = std::get<bool>(val) ? ControlFieldIntent::Enable : ControlFieldIntent::None;
            return pid;
        }
    } else if (std::holds_alternative<std::int64_t>(val)) {
        const std::int64_t iv = std::get<std::int64_t>(val);
        if (*pid == PassId::KvWarmCache && key == "pages") {
            out_intent = (iv == 0) ? ControlFieldIntent::Disable : ControlFieldIntent::Enable;
            return pid;
        }
        if (*pid == PassId::SchedSlotBatching && key == "mixed_prefill_cap") {
            out_intent = (iv > 0) ? ControlFieldIntent::Enable : ControlFieldIntent::None;
            return pid;
        }
    }
    return pid;
}

bool validate_toml_param_value(std::string_view table_name,
                               std::string_view key,
                               TomlValue & value,
                               const std::string & source_file,
                               std::uint32_t line,
                               std::uint32_t col,
                               std::vector<ParseDiagnostic> & out_diags) {
    const std::string tstr(table_name);
    const std::string kstr(key);
    const PassParamSchema * schema = find_section_param_schema(tstr, kstr);
    if (!schema || schema->internal_only) {
        push_err(out_diags, source_file, line, col, "unknown_key",
                 "unknown parameter '" + kstr + "' in [" + tstr + "]");
        return false;
    }
    TomlEntry ent{};
    ent.value = value;
    ent.line = line;
    ent.col = col;
    if (std::holds_alternative<std::string>(value)) {
        ent.quote_kind = StringQuoteKind::BasicDouble;
    } else if (std::holds_alternative<std::vector<std::string>>(value)) {
        const auto & sv = std::get<std::vector<std::string>>(value);
        ent.is_empty_array = sv.empty();
        ent.element_quote_kinds.assign(sv.size(), StringQuoteKind::BasicDouble);
    } else if (std::holds_alternative<std::vector<std::int64_t>>(value)) {
        ent.is_empty_array = std::get<std::vector<std::int64_t>>(value).empty();
    } else if (std::holds_alternative<std::vector<double>>(value)) {
        ent.is_empty_array = std::get<std::vector<double>>(value).empty();
    }
    if (!validate_and_normalize_entry(tstr, kstr, *schema, ent, source_file, out_diags)) {
        return false;
    }
    value = std::move(ent.value);
    return true;
}

std::string format_toml_value_literal(const TomlValue & value) {
    if (std::holds_alternative<std::string>(value)) {
        return std::get<std::string>(value);
    }
    if (std::holds_alternative<std::int64_t>(value)) {
        return std::to_string(std::get<std::int64_t>(value));
    }
    if (std::holds_alternative<double>(value)) {
        return format_double_clean(std::get<double>(value));
    }
    if (std::holds_alternative<bool>(value)) {
        return std::get<bool>(value) ? "true" : "false";
    }
    if (std::holds_alternative<std::vector<std::string>>(value)) {
        const auto & vec = std::get<std::vector<std::string>>(value);
        std::string out = "[";
        for (std::size_t i = 0u; i < vec.size(); ++i) {
            if (i > 0u) out += ",";
            out += vec[i];
        }
        out += "]";
        return out;
    }
    if (std::holds_alternative<std::vector<std::int64_t>>(value)) {
        const auto & vec = std::get<std::vector<std::int64_t>>(value);
        std::string out;
        for (std::size_t i = 0u; i < vec.size(); ++i) {
            if (i > 0u) out += ",";
            out += std::to_string(vec[i]);
        }
        return out;
    }
    if (std::holds_alternative<std::vector<double>>(value)) {
        const auto & vec = std::get<std::vector<double>>(value);
        std::string out;
        for (std::size_t i = 0u; i < vec.size(); ++i) {
            if (i > 0u) out += ",";
            out += format_double_clean(vec[i]);
        }
        return out;
    }
    return {};
}

namespace {

bool parse_config_text_impl(const std::string & text,
                            const std::string & source_path,
                            std::optional<ConfigFormat> forced_format,
                            bool allow_rules,
                            TomlDocument & out_doc,
                            std::vector<ParseDiagnostic> & out_diags) {
    out_doc = TomlDocument{};
    out_doc.source_path = source_path;
    if (text.size() > kMaxConfigFileBytes) {
        push_err(out_diags, source_path, 1u, 1u, "config_limit_exceeded",
                 "configuration size (" + std::to_string(text.size()) +
                 " bytes) exceeds maximum limit of " + std::to_string(kMaxConfigFileBytes) + " bytes");
        return false;
    }
    if (!validate_utf8_and_control_chars(text, source_path, out_diags)) {
        return false;
    }

    ConfigFormat fmt = ConfigFormat::StrictToml;
    if (forced_format.has_value()) {
        fmt = *forced_format;
    } else {
        if (!detect_config_format(text, source_path, fmt, out_diags)) {
            return false;
        }
    }

    if (fmt == ConfigFormat::StrictToml) {
        const bool is_cfg = ends_with_ci(source_path, ".cfg");
        StrictTomlParser parser(text, source_path, is_cfg, allow_rules, out_doc, out_diags);
        return parser.parse();
    }
    return parse_legacy_flat_cfg(text, source_path, out_doc, out_diags);
}

} // namespace

bool parse_config_text(const std::string & text,
                       const std::string & source_path,
                       std::optional<ConfigFormat> forced_format,
                       TomlDocument & out_doc,
                       std::vector<ParseDiagnostic> & out_diags) {
    return parse_config_text_impl(text, source_path, forced_format, /*allow_rules=*/true, out_doc, out_diags);
}

bool parse_config_file(const std::string & path,
                       TomlDocument & out_doc,
                       std::vector<ParseDiagnostic> & out_diags) {
    const std::filesystem::path fp(path);
    std::error_code lstat_ec;
    const auto lst = std::filesystem::symlink_status(fp, lstat_ec);
    if (lstat_ec) {
        const bool is_loop = (lstat_ec == std::errc::too_many_symbolic_link_levels);
        push_err(out_diags, path, 0u, 0u,
                 is_loop ? "config_limit_exceeded" : "io_error",
                 "cannot stat configuration file '" + path + "': " + lstat_ec.message());
        return false;
    }

    const bool is_sym = std::filesystem::is_symlink(lst);
    std::error_code stat_ec;
    const auto st = std::filesystem::status(fp, stat_ec);
    if (stat_ec) {
        const bool is_symlink_fail =
            (stat_ec == std::errc::too_many_symbolic_link_levels) ||
            (is_sym && stat_ec == std::errc::no_such_file_or_directory);
        push_err(out_diags, path, 0u, 0u,
                 is_symlink_fail ? "config_limit_exceeded" : "io_error",
                 "cannot resolve configuration file '" + path + "': " + stat_ec.message());
        return false;
    }
    if (!std::filesystem::is_regular_file(st)) {
        push_err(out_diags, path, 0u, 0u,
                 is_sym ? "config_limit_exceeded" : "io_error",
                 "configuration path is not a regular file: '" + path + "'");
        return false;
    }

    std::error_code sz_ec;
    const auto fsz = std::filesystem::file_size(fp, sz_ec);
    if (sz_ec || fsz > kMaxConfigFileBytes) {
        push_err(out_diags, path, 0u, 0u, "config_limit_exceeded",
                 "configuration file '" + path + "' exceeds maximum size of " +
                 std::to_string(kMaxConfigFileBytes) + " bytes");
        return false;
    }

    std::ifstream ifs(fp, std::ios::binary);
    if (!ifs.is_open()) {
        push_err(out_diags, path, 0u, 0u, "io_error",
                 "could not open configuration file '" + path + "'");
        return false;
    }

    std::string content;
    content.reserve(static_cast<std::size_t>(fsz));
    char buf[4096];
    while (ifs.good()) {
        ifs.read(buf, sizeof(buf));
        const std::streamsize got = ifs.gcount();
        if (got > 0) {
            if (content.size() + static_cast<std::size_t>(got) > kMaxConfigFileBytes) {
                push_err(out_diags, path, 0u, 0u, "config_limit_exceeded",
                         "configuration file '" + path + "' exceeded " +
                         std::to_string(kMaxConfigFileBytes) + " bytes while reading");
                return false;
            }
            content.append(buf, static_cast<std::size_t>(got));
        }
    }
    if (!ifs.eof() && ifs.fail()) {
        push_err(out_diags, path, 0u, 0u, "io_error",
                 "I/O failure reading configuration file '" + path + "'");
        return false;
    }

    return parse_config_text(content, path, std::nullopt, out_doc, out_diags);
}

bool parse_hot_switch_toml(const std::string & toml_text,
                           TomlDocument & out_patch,
                           std::vector<ParseDiagnostic> & out_diags) {
    const std::size_t prev_sz = out_diags.size();
    const bool ok = parse_config_text_impl(
        toml_text, "<hot-switch.toml>", ConfigFormat::StrictToml, /*allow_rules=*/false, out_patch, out_diags);
    if (!ok) {
        for (std::size_t i = prev_sz; i < out_diags.size(); ++i) {
            if (out_diags[i].code == "unexpected_top_level_key") {
                out_diags[i].code = "unknown_key";
            }
        }
    }
    return ok;
}

MatchSnapshot freeze_match_snapshot(const ExecutionFacts & facts) {
    MatchSnapshot snap{};
    if (!facts.gguf_arch_tag.empty()) {
        snap.arch = facts.gguf_arch_tag;
    }
    if (facts.topology.physical_topology != PhysicalTopology::Unknown || !facts.topology.devices.empty()) {
        snap.backend = facts.topology.backend;
    }
    if (facts.topology.physical_topology != PhysicalTopology::Unknown) {
        snap.topology = facts.topology.physical_topology;
    }
    snap.os = std::string(classify_host_os_name(facts.host));
    if (facts.model.n_layer_logical > 0u) {
        snap.layers = facts.model.n_layer_logical;
    }
    if (facts.model.n_expert > 0u) {
        snap.experts = facts.model.n_expert;
    }
    if (facts.model.n_expert_used > 0u) {
        snap.topk = facts.model.n_expert_used;
    }
    return snap;
}

MatchEvalResult evaluate_document_match(const TomlDocument & doc,
                                        const MatchSnapshot & snapshot) {
    MatchEvalResult res{};
    res.matched = true;
    const auto tbl_it = doc.tables.find("match");
    if (tbl_it == doc.tables.end() || tbl_it->second.empty()) {
        return res;
    }

    // Sort keys for deterministic evaluation order.
    std::vector<std::string> keys;
    keys.reserve(tbl_it->second.size());
    for (const auto & kv : tbl_it->second) {
        keys.push_back(kv.first);
    }
    std::sort(keys.begin(), keys.end());

    for (const auto & k : keys) {
        const auto & entry = tbl_it->second.at(k);
        if (k == "env") {
            if (std::holds_alternative<std::string>(entry.value)) {
                res.post_budget_env_assertion = std::get<std::string>(entry.value);
            }
            continue;
        }
        if (k == "arch") {
            const auto & expected = std::get<std::string>(entry.value);
            if (expected == "*") {
                continue;
            }
            if (!snapshot.arch.has_value()) {
                res.matched = false;
                res.reason = "match_unknown: arch expected '" + expected + "' but snapshot arch is unknown";
                return res;
            }
            if (*snapshot.arch != expected) {
                res.matched = false;
                res.reason = "match_mismatch: arch expected '" + expected + "' actual '" + *snapshot.arch + "'";
                return res;
            }
        } else if (k == "backend") {
            const auto & expected = std::get<std::string>(entry.value);
            if (!snapshot.backend.has_value()) {
                res.matched = false;
                res.reason = "match_unknown: backend expected '" + expected + "' but snapshot backend is unknown";
                return res;
            }
            const std::string actual = backend_kind_name(*snapshot.backend);
            if (actual != expected) {
                res.matched = false;
                res.reason = "match_mismatch: backend expected '" + expected + "' actual '" + actual + "'";
                return res;
            }
        } else if (k == "topology") {
            const auto & expected = std::get<std::string>(entry.value);
            if (!snapshot.topology.has_value() || *snapshot.topology == PhysicalTopology::Unknown) {
                res.matched = false;
                res.reason = "match_unknown: topology expected '" + expected + "' but snapshot topology is unknown";
                return res;
            }
            const std::string actual = physical_topology_name(*snapshot.topology);
            if (actual != expected) {
                res.matched = false;
                res.reason = "match_mismatch: topology expected '" + expected + "' actual '" + actual + "'";
                return res;
            }
        } else if (k == "os") {
            const auto & expected = std::get<std::string>(entry.value);
            if (!snapshot.os.has_value() || snapshot.os->empty()) {
                res.matched = false;
                res.reason = "match_unknown: os expected '" + expected + "' but snapshot os is unknown";
                return res;
            }
            if (*snapshot.os != expected) {
                res.matched = false;
                res.reason = "match_mismatch: os expected '" + expected + "' actual '" + *snapshot.os + "'";
                return res;
            }
        } else if (k == "layers") {
            const std::int64_t expected = std::get<std::int64_t>(entry.value);
            if (!snapshot.layers.has_value()) {
                res.matched = false;
                res.reason = "match_unknown: layers expected " + std::to_string(expected) + " but unknown";
                return res;
            }
            if (static_cast<std::int64_t>(*snapshot.layers) != expected) {
                res.matched = false;
                res.reason = "match_mismatch: layers expected " + std::to_string(expected) +
                             " actual " + std::to_string(*snapshot.layers);
                return res;
            }
        } else if (k == "experts") {
            const std::int64_t expected = std::get<std::int64_t>(entry.value);
            if (!snapshot.experts.has_value()) {
                res.matched = false;
                res.reason = "match_unknown: experts expected " + std::to_string(expected) + " but unknown";
                return res;
            }
            if (static_cast<std::int64_t>(*snapshot.experts) != expected) {
                res.matched = false;
                res.reason = "match_mismatch: experts expected " + std::to_string(expected) +
                             " actual " + std::to_string(*snapshot.experts);
                return res;
            }
        } else if (k == "topk") {
            const std::int64_t expected = std::get<std::int64_t>(entry.value);
            if (!snapshot.topk.has_value()) {
                res.matched = false;
                res.reason = "match_unknown: topk expected " + std::to_string(expected) + " but unknown";
                return res;
            }
            if (static_cast<std::int64_t>(*snapshot.topk) != expected) {
                res.matched = false;
                res.reason = "match_mismatch: topk expected " + std::to_string(expected) +
                             " actual " + std::to_string(*snapshot.topk);
                return res;
            }
        }
    }
    return res;
}

bool load_config_dir(const std::string & dir_path,
                     const MatchSnapshot & snapshot,
                     ConfigDirLoadResult & out_result,
                     std::vector<ParseDiagnostic> & out_diags) {
    out_result = ConfigDirLoadResult{};
    const std::filesystem::path dp(dir_path);

    std::error_code lstat_ec;
    const auto dlstat = std::filesystem::symlink_status(dp, lstat_ec);
    if (lstat_ec) {
        const bool is_loop = (lstat_ec == std::errc::too_many_symbolic_link_levels);
        push_err(out_diags, dir_path, 0u, 0u,
                 is_loop ? "config_limit_exceeded" : "io_error",
                 "cannot stat config-dir path: '" + dir_path + "' (" + lstat_ec.message() + ")");
        return false;
    }
    const bool dir_is_sym = std::filesystem::is_symlink(dlstat);
    std::error_code ec;
    const auto dst = std::filesystem::status(dp, ec);
    if (ec || !std::filesystem::is_directory(dst)) {
        const bool is_sym_fail =
            (ec == std::errc::too_many_symbolic_link_levels) ||
            (dir_is_sym && (ec == std::errc::no_such_file_or_directory || !std::filesystem::is_directory(dst)));
        push_err(out_diags, dir_path, 0u, 0u,
                 is_sym_fail ? "config_limit_exceeded" : "io_error",
                 "config-dir path does not exist or is not a readable directory: '" + dir_path + "'");
        return false;
    }

    std::filesystem::directory_iterator dit(dp, ec);
    if (ec) {
        push_err(out_diags, dir_path, 0u, 0u, "config_limit_exceeded",
                 "cannot enumerate config-dir '" + dir_path + "': " + ec.message());
        return false;
    }

    std::vector<std::pair<std::string, std::filesystem::path>> candidates;
    std::filesystem::directory_iterator end_it;
    while (!ec && dit != end_it) {
        const auto entry_path = dit->path();
        const std::string name = entry_path.filename().string();
        if (!name.empty() && name.front() != '.') {
            const bool is_toml = (name.size() >= 5u && name.compare(name.size() - 5u, 5u, ".toml") == 0);
            const bool is_cfg = (name.size() >= 4u && name.compare(name.size() - 4u, 4u, ".cfg") == 0);
            if (is_toml || is_cfg) {
                // Fail closed on symlink loops (ELOOP), dangling symlinks (ENOENT), or unreadable links.
                std::error_code entry_lstat_ec;
                const auto lst = std::filesystem::symlink_status(entry_path, entry_lstat_ec);
                if (entry_lstat_ec) {
                    push_err(out_diags, entry_path.string(), 0u, 0u, "config_limit_exceeded",
                             "cannot stat config-dir entry '" + entry_path.string() + "': " + entry_lstat_ec.message());
                    return false;
                }
                const bool is_sym = std::filesystem::is_symlink(lst);
                std::error_code stat_ec;
                const auto st = std::filesystem::status(entry_path, stat_ec);
                if (stat_ec) {
                    push_err(out_diags, entry_path.string(), 0u, 0u, "config_limit_exceeded",
                             "broken or cyclic symlink in config-dir: '" + entry_path.string() +
                             "' (" + stat_ec.message() + ")");
                    return false;
                }
                if (std::filesystem::is_directory(st)) {
                    if (is_sym) {
                        push_err(out_diags, entry_path.string(), 0u, 0u, "config_limit_exceeded",
                                 "symlink in config-dir does not target a regular file: '" + entry_path.string() + "'");
                        return false;
                    }
                    // Ignore plain subdirectories
                } else if (!std::filesystem::is_regular_file(st)) {
                    push_err(out_diags, entry_path.string(), 0u, 0u, "config_limit_exceeded",
                             "non-regular file in config-dir: '" + entry_path.string() + "'");
                    return false;
                } else {
                    // Enforce 64-file cap immediately upon discovering the 65th valid config file.
                    if (candidates.size() >= kMaxConfigDirFiles) {
                        push_err(out_diags, dir_path, 0u, 0u, "config_limit_exceeded",
                                 "config-dir '" + dir_path + "' exceeds maximum of " +
                                 std::to_string(kMaxConfigDirFiles) + " config files");
                        return false;
                    }
                    candidates.emplace_back(name, entry_path);
                }
            }
        }
        dit.increment(ec);
    }
    if (ec) {
        push_err(out_diags, dir_path, 0u, 0u, "config_limit_exceeded",
                 "error iterating config-dir '" + dir_path + "': " + ec.message());
        return false;
    }

    // Strict ASCII lexicographical order.
    std::sort(candidates.begin(), candidates.end(),
              [](const auto & a, const auto & b) { return a.first < b.first; });

    // Warn when both <stem>.cfg and <stem>.toml exist in the same directory.
    std::set<std::string> cfg_stems;
    std::set<std::string> toml_stems;
    for (const auto & item : candidates) {
        const std::string & fn = item.first;
        if (fn.size() >= 4u && fn.compare(fn.size() - 4u, 4u, ".cfg") == 0) {
            cfg_stems.insert(fn.substr(0u, fn.size() - 4u));
        } else if (fn.size() >= 5u && fn.compare(fn.size() - 5u, 5u, ".toml") == 0) {
            toml_stems.insert(fn.substr(0u, fn.size() - 5u));
        }
    }
    for (const auto & stem : cfg_stems) {
        if (toml_stems.count(stem) > 0u) {
            push_warn(out_diags, dir_path, 0u, 0u, "duplicate_stem_warning",
                      "config-dir contains both '" + stem + ".cfg' and '" + stem +
                      ".toml'; both will be evaluated in ASCII lex order");
        }
    }

    for (const auto & item : candidates) {
        TomlDocument doc{};
        const std::size_t before_diags = out_diags.size();
        if (!parse_config_file(item.second.string(), doc, out_diags)) {
            // Normalize unreadable / disappeared config-dir entry I/O failures to config_limit_exceeded.
            for (std::size_t i = before_diags; i < out_diags.size(); ++i) {
                if (!out_diags[i].is_warning && out_diags[i].code == "io_error") {
                    out_diags[i].code = "config_limit_exceeded";
                }
            }
            return false;
        }
        const auto mres = evaluate_document_match(doc, snapshot);
        ConfigDirFileAudit audit{};
        audit.path = item.second.string();
        audit.detected_format = doc.detected_format;
        audit.matched = mres.matched;
        audit.skip_reason = mres.matched ? "" : mres.reason;
        out_result.audit.push_back(std::move(audit));
        if (mres.matched) {
            out_result.matched_docs.push_back(std::move(doc));
        }
    }
    return !has_error_diag(out_diags);
}

bool parse_cli_passes_shortcut(std::string_view expr,
                               CliPassesParseResult & out_result,
                               std::vector<ParseDiagnostic> & out_diags) {
    out_result = CliPassesParseResult{};
    const std::string file = "<cli:--ppr-passes>";
    const std::string_view trimmed = trim_ascii_ws(expr);
    if (trimmed.empty()) {
        push_err(out_diags, file, 1u, 1u, "syntax_error", "empty --ppr-passes expression");
        return false;
    }

    // Split top-level comma-separated directives while tracking balanced parentheses (max depth 1).
    std::vector<std::string_view> tokens;
    std::size_t tok_start = 0u;
    int depth = 0;
    for (std::size_t i = 0u; i < trimmed.size(); ++i) {
        const char c = trimmed[i];
        if (c == '(') {
            ++depth;
            if (depth > 1) {
                push_err(out_diags, file, 1u, static_cast<std::uint32_t>(i + 1u),
                         "syntax_error", "nested parentheses are forbidden in --ppr-passes");
                return false;
            }
        } else if (c == ')') {
            --depth;
            if (depth < 0) {
                push_err(out_diags, file, 1u, static_cast<std::uint32_t>(i + 1u),
                         "syntax_error", "unmatched ')' in --ppr-passes");
                return false;
            }
        } else if (c == ',' && depth == 0) {
            tokens.push_back(trim_ascii_ws(trimmed.substr(tok_start, i - tok_start)));
            tok_start = i + 1u;
        }
    }
    if (depth != 0) {
        push_err(out_diags, file, 1u, static_cast<std::uint32_t>(trimmed.size()),
                 "syntax_error", "unclosed '(' in --ppr-passes");
        return false;
    }
    tokens.push_back(trim_ascii_ws(trimmed.substr(tok_start)));

    std::set<PassId> enabled_set;
    std::set<PassId> disabled_set;
    std::map<std::string, std::string> seen_tuning_vals;

    for (const std::string_view raw_tok : tokens) {
        if (raw_tok.empty()) {
            push_err(out_diags, file, 1u, 1u, "syntax_error", "empty directive in --ppr-passes");
            return false;
        }
        const std::size_t lp = raw_tok.find('(');
        std::string_view head = raw_tok;
        std::string_view args_body;
        bool has_args = false;
        if (lp != std::string_view::npos) {
            if (raw_tok.back() != ')') {
                push_err(out_diags, file, 1u, 1u, "syntax_error",
                         "unexpected trailing text after ')' in '" + std::string(raw_tok) + "'");
                return false;
            }
            head = trim_hws(raw_tok.substr(0u, lp));
            args_body = raw_tok.substr(lp + 1u, raw_tok.size() - lp - 2u);
            has_args = true;
        }

        // Meta-Pass base check.
        const std::string norm_meta = normalize_meta_base_token(head);
        if (is_meta_base_token(norm_meta)) {
            if (has_args) {
                push_err(out_diags, file, 1u, 1u, "syntax_error",
                         "meta-pass '" + norm_meta + "' does not accept (...) arguments");
                return false;
            }
            if (!out_result.meta_preset_base.empty()) {
                push_err(out_diags, file, 1u, 1u, "cli_same_tier_conflict",
                         "cannot specify multiple Meta-Passes ('" + out_result.meta_preset_base +
                         "' and '" + norm_meta + "') in --ppr-passes");
                return false;
            }
            out_result.meta_preset_base = norm_meta;
            continue;
        }

        bool is_enable = true;
        std::string_view pname = head;
        if (!head.empty() && head[0] == '+') {
            is_enable = true;
            pname = head.substr(1u);
        } else if (!head.empty() && head[0] == '-') {
            is_enable = false;
            pname = head.substr(1u);
            if (has_args) {
                push_err(out_diags, file, 1u, 1u, "syntax_error",
                         "disable directive '-" + std::string(pname) + "' cannot carry (...) arguments");
                return false;
            }
        }

        const auto pid = parse_pass_id(pname);
        if (!pid.has_value()) {
            push_err(out_diags, file, 1u, 1u, "unknown_key",
                     "unknown pass '" + std::string(pname) + "' in --ppr-passes");
            return false;
        }
        const PassDescriptor * desc = find_pass_descriptor(*pid);
        if (!desc || desc->is_meta_pass) {
            push_err(out_diags, file, 1u, 1u, "invalid_value_type",
                     "meta-pass '" + std::string(pname) + "' cannot be prefixed with +/-");
            return false;
        }
        if (!is_enable && desc->is_non_bypassable_core && *pid != PassId::GuardDesktopVram) {
            push_err(out_diags, file, 1u, 1u, "guard_cannot_disable",
                     "non-bypassable core pass '" + std::string(pname) + "' cannot be disabled");
            return false;
        }
        if (is_enable) {
            if (disabled_set.count(*pid) > 0u) {
                push_err(out_diags, file, 1u, 1u, "cli_same_tier_conflict",
                         "contradictory -/" + std::string(pname) + " in --ppr-passes");
                return false;
            }
            enabled_set.insert(*pid);
        } else {
            if (enabled_set.count(*pid) > 0u) {
                push_err(out_diags, file, 1u, 1u, "cli_same_tier_conflict",
                         "contradictory +/-" + std::string(pname) + " in --ppr-passes");
                return false;
            }
            disabled_set.insert(*pid);
        }

        CliPassDirective dir{};
        dir.pass_id = *pid;
        dir.is_enable = is_enable;

        if (has_args) {
            if (args_body.find('[') != std::string_view::npos ||
                args_body.find(']') != std::string_view::npos ||
                args_body.find('{') != std::string_view::npos ||
                args_body.find('}') != std::string_view::npos) {
                push_err(out_diags, file, 1u, 1u, "invalid_value_type",
                         "array/table literals are forbidden in --ppr-passes(...) shortcut syntax");
                return false;
            }
            std::size_t kv_pos = 0u;
            while (kv_pos <= args_body.size()) {
                const std::size_t comma = args_body.find(',', kv_pos);
                const std::string_view kv_sv = (comma == std::string_view::npos)
                    ? args_body.substr(kv_pos)
                    : args_body.substr(kv_pos, comma - kv_pos);
                kv_pos = (comma == std::string_view::npos) ? (args_body.size() + 1u) : (comma + 1u);

                const std::string_view kv = trim_hws(kv_sv);
                if (kv.empty()) {
                    push_err(out_diags, file, 1u, 1u, "syntax_error",
                             "empty key=value item inside --ppr-passes(...)");
                    return false;
                }
                const std::size_t eq = kv.find('=');
                if (eq == std::string_view::npos) {
                    push_err(out_diags, file, 1u, 1u, "syntax_error",
                             "missing '=' in --ppr-passes argument '" + std::string(kv) + "'");
                    return false;
                }
                const std::string_view k = trim_hws(kv.substr(0u, eq));
                const std::string_view v = trim_hws(kv.substr(eq + 1u));
                if (v.find(' ') != std::string_view::npos || v.find('\t') != std::string_view::npos) {
                    push_err(out_diags, file, 1u, 1u, "invalid_value_type",
                             "values containing spaces are forbidden in --ppr-passes(...) shortcut syntax");
                    return false;
                }
                const PassParamSchema * schema = find_pass_param_schema(*pid, k);
                if (!schema || schema->internal_only) {
                    push_err(out_diags, file, 1u, 1u, "unknown_key",
                             "unknown parameter '" + std::string(k) + "' for pass '" + std::string(pname) + "'");
                    return false;
                }
                if (schema->type == ParamType::StringList ||
                    schema->type == ParamType::IntList ||
                    schema->type == ParamType::FloatList) {
                    push_err(out_diags, file, 1u, 1u, "invalid_value_type",
                             "list parameter '" + std::string(k) +
                             "' is not allowed in --ppr-passes(...) shortcut syntax; use TOML or dedicated flag");
                    return false;
                }
                const auto vr = validate_param_value(*schema, v, false, true);
                if (!vr.ok) {
                    push_err(out_diags, file, 1u, 1u, vr.code, vr.message);
                    return false;
                }
                if (vr.is_warning) {
                    push_warn(out_diags, file, 1u, 1u, vr.code, vr.message);
                }

                TomlValue parsed_val;
                if (schema->type == ParamType::Bool) {
                    parsed_val = (vr.normalized_literal == "true");
                } else if (schema->type == ParamType::Int64 || schema->type == ParamType::ByteSize) {
                    std::int64_t iv = 0;
                    if (!parse_i64_checked(vr.normalized_literal, iv)) {
                        push_err(out_diags, file, 1u, 1u,
                                 schema->type == ParamType::ByteSize ? "invalid_byte_unit" : "invalid_value_type",
                                 "integer overflow for '" + std::string(k) + "' in --ppr-passes");
                        return false;
                    }
                    parsed_val = iv;
                } else if (schema->type == ParamType::Float64) {
                    double dv = 0.0;
                    if (!parse_f64_checked(vr.normalized_literal, dv)) {
                        push_err(out_diags, file, 1u, 1u, "invalid_value_type",
                                 "invalid float for '" + std::string(k) + "' in --ppr-passes");
                        return false;
                    }
                    parsed_val = dv;
                } else if (schema->type == ParamType::AutoOrInt) {
                    if (vr.normalized_literal == "auto" || vr.normalized_literal == "off") {
                        parsed_val = vr.normalized_literal;
                    } else {
                        std::int64_t iv = 0;
                        if (!parse_i64_checked(vr.normalized_literal, iv)) {
                            push_err(out_diags, file, 1u, 1u, "invalid_value_type",
                                     "integer overflow for '" + std::string(k) + "' in --ppr-passes");
                            return false;
                        }
                        parsed_val = iv;
                    }
                } else {
                    std::string norm_s = vr.normalized_literal;
                    if (*pid == PassId::MoeVramPolicy && k == "policy" && norm_s == "2q") {
                        norm_s = "freq";
                    }
                    parsed_val = std::move(norm_s);
                }

                const std::string tname = "pass." + std::string(pname);
                if (is_enable && is_pass_hard_disable_for_enable(tname, k, parsed_val)) {
                    push_err(out_diags, file, 1u, 1u, "cli_same_tier_conflict",
                             "contradictory enable directive '+" + std::string(pname) +
                             "' with disabling argument '" + std::string(k) + "=" +
                             format_toml_value_literal(parsed_val) + "' in --ppr-passes");
                    return false;
                }

                const std::string qk = tname + "." + std::string(k);
                const std::string lit = format_toml_value_literal(parsed_val);
                const auto prev = seen_tuning_vals.find(qk);
                if (prev != seen_tuning_vals.end() && prev->second != lit) {
                    push_err(out_diags, file, 1u, 1u, "cli_same_tier_conflict",
                             "contradictory values for '" + qk + "' in --ppr-passes");
                    return false;
                }
                seen_tuning_vals[qk] = lit;
                dir.tunings.push_back(CliPassTuning{std::string(k), std::move(parsed_val), lit});
            }
        }
        out_result.directives.push_back(std::move(dir));
    }

    return !has_error_diag(out_diags);
}

bool merge_config_layers(const ConfigMergeInput & input,
                         RequestedConfig & out_request,
                         std::vector<ParseDiagnostic> & out_diags) {
    out_request = RequestedConfig{};
    out_request.legacy_entrypoint_compat = input.legacy_entrypoint_compat;
    out_request.config_dir_skipped_files = input.config_dir_skipped_files;

    // 1. Validate retired env vars immediately (fail-closed, even before precedence).
    for (const auto & kv : input.env_vars) {
        if (!kv.second.empty() && is_retired_legacy_env(kv.first)) {
            push_err(out_diags, "<env>", 0u, 0u, "retired_key",
                     "retired environment variable '" + kv.first + "' is forbidden");
            return false;
        }
    }

    auto apply_policy_lock_key = [&](const std::string & source_label,
                                     std::uint32_t line,
                                     std::uint32_t col,
                                     const std::string & device_id,
                                     const std::string & key,
                                     bool req_val,
                                     PolicySourceTrust trust) {
        const std::size_t prev_cnt =
            out_request.desktop_policy_locks.self_grant_denied_diagnostics.size();
        if (device_id.empty()) {
            if (key == "allow_headless_override") {
                out_request.desktop_policy_locks.apply_policy_layer(
                    trust, source_label, req_val, std::nullopt, {});
            } else if (key == "allow_uma_relax") {
                out_request.desktop_policy_locks.apply_policy_layer(
                    trust, source_label, std::nullopt, req_val, {});
            }
        } else {
            std::map<std::string, DesktopPolicyLockDeviceEntry> per_dev;
            if (key == "allow_headless_override") {
                per_dev[device_id].allow_headless_override = req_val;
            } else if (key == "allow_uma_relax") {
                per_dev[device_id].allow_uma_relax = req_val;
            }
            out_request.desktop_policy_locks.apply_policy_layer(
                trust, source_label, std::nullopt, std::nullopt, per_dev);
        }
        const auto & all_pdiags = out_request.desktop_policy_locks.self_grant_denied_diagnostics;
        for (std::size_t pi = prev_cnt; pi < all_pdiags.size(); ++pi) {
            const std::string & pd = all_pdiags[pi];
            out_request.policy_diagnostics.push_back(pd);
            if (pd.rfind("policy_self_grant_denied", 0u) == 0u) {
                push_warn(out_diags, source_label, line, col, "policy_self_grant_denied",
                          "untrusted source '" + source_label + "' cannot grant " + key + "=true (" + pd + ")");
            } else if (pd.rfind("policy_global_false_dominates", 0u) == 0u) {
                push_warn(out_diags, source_label, line, col, "policy_global_false_dominates",
                          "global policy false dominates " + key + "=true (" + pd + ")");
            }
        }
    };

    // 1b. Merge policy documents (system /etc/ppr/policy.toml + --ppr-policy-file) into tighten-only lock lattice.
    for (const auto & pdoc : input.policy_docs) {
        const std::string psrc = !pdoc.source_path.empty() ? pdoc.source_path : pdoc.doc.source_path;
        std::vector<std::string> ptables;
        for (const auto & tkv : pdoc.doc.tables) ptables.push_back(tkv.first);
        std::sort(ptables.begin(), ptables.end());
        for (const auto & tname : ptables) {
            std::string dev_id;
            const bool is_global_guard = (tname == "pass.guard.desktop_vram");
            const bool is_dev_guard = is_desktop_vram_device_table_name(tname, &dev_id);
            if (!is_global_guard && !is_dev_guard) {
                continue;
            }
            const auto & tbl = pdoc.doc.tables.at(tname);
            std::vector<std::string> klist;
            for (const auto & kv : tbl) klist.push_back(kv.first);
            std::sort(klist.begin(), klist.end());
            for (const auto & k : klist) {
                if (k != "allow_headless_override" && k != "allow_uma_relax") {
                    continue;
                }
                const auto & ent = tbl.at(k);
                if (std::holds_alternative<bool>(ent.value)) {
                    apply_policy_lock_key(psrc, ent.line, ent.col, is_dev_guard ? dev_id : std::string{},
                                          k, std::get<bool>(ent.value), pdoc.trust);
                }
            }
        }
    }

    std::set<std::string> seen_merged_rule_names;
    std::uint64_t merge_seq = 0u;
    std::uint64_t entry_mode_seq = 0u;
    std::uint64_t entry_pass_seq = 0u;
    std::uint64_t meta_preset_seq = 0u;
    std::uint64_t auto_opt_seq = 0u;
    std::unordered_map<std::string, std::uint64_t> field_seq;
    auto is_auto_or_soft_meta_base = [](std::string_view b) noexcept -> bool {
        return b == "auto" || b == "balanced" || b == "throughput";
    };

    auto apply_doc = [&](const TomlDocument & doc, ValueSource src) -> bool {
        const std::uint64_t doc_seq = ++merge_seq;
        // Explicit --config files with [match] must match snapshot (or persist per-file predicates for PlanSession).
        if (const auto mt = doc.tables.find("match"); mt != doc.tables.end() && !mt->second.empty()) {
            if (src == ValueSource::ConfigFile && input.explicit_match_snapshot.has_value()) {
                const auto mres = evaluate_document_match(doc, *input.explicit_match_snapshot);
                if (!mres.matched) {
                    push_err(out_diags, doc.source_path, 0u, 0u, "hard_conflict",
                             "explicit --config [match] failed: " + mres.reason);
                    return false;
                }
                if (mres.post_budget_env_assertion.has_value()) {
                    out_request.post_budget_env_assertions.emplace_back(
                        doc.source_path, *mres.post_budget_env_assertion);
                }
            } else {
                const auto env_it = mt->second.find("env");
                if (env_it != mt->second.end() && std::holds_alternative<std::string>(env_it->second.value)) {
                    out_request.post_budget_env_assertions.emplace_back(
                        doc.source_path, std::get<std::string>(env_it->second.value));
                }
            }

            std::vector<std::string> mkeys;
            for (const auto & kv : mt->second) mkeys.push_back(kv.first);
            std::sort(mkeys.begin(), mkeys.end());
            MatchFileSpec file_spec{};
            file_spec.source_file = doc.source_path;
            for (const auto & k : mkeys) {
                const auto & v = mt->second.at(k).value;
                out_request.match_predicates[k] = v;
                file_spec.predicates[k] = v;
            }
            if (src == ValueSource::ConfigFile) {
                out_request.explicit_match_specs.push_back(std::move(file_spec));
            }
        }

        // Collect same-document [plan].passes directives to detect intra-document contradictions.
        std::set<PassId> doc_enabled;
        std::set<PassId> doc_disabled;
        if (const auto pt = doc.tables.find("plan"); pt != doc.tables.end()) {
            if (const auto it = pt->second.find("passes"); it != pt->second.end()) {
                for (const auto & item : std::get<std::vector<std::string>>(it->second.value)) {
                    if (!item.empty() && (item[0] == '+' || item[0] == '-')) {
                        if (const auto pid = parse_pass_id(item.substr(1u)); pid.has_value()) {
                            if (item[0] == '+') doc_enabled.insert(*pid);
                            else doc_disabled.insert(*pid);
                        }
                    }
                }
            }
        }
        // Check same-document contradictions between [plan].passes and [pass.*] / cross-pass control keys.
        if (!doc_enabled.empty() || !doc_disabled.empty()) {
            std::vector<std::string> check_tables;
            for (const auto & tkv : doc.tables) {
                if (tkv.first != "match" && tkv.first != "plan") check_tables.push_back(tkv.first);
            }
            std::sort(check_tables.begin(), check_tables.end());
            for (const auto & tname : check_tables) {
                const auto & tbl = doc.tables.at(tname);
                std::vector<std::string> klist;
                for (const auto & kv : tbl) klist.push_back(kv.first);
                std::sort(klist.begin(), klist.end());
                for (const auto & k : klist) {
                    const auto & entry = tbl.at(k);
                    ControlFieldIntent intent = ControlFieldIntent::None;
                    const auto ctrl_pid = classify_control_field(tname, k, entry.value, intent);
                    if (ctrl_pid.has_value() && doc_disabled.count(*ctrl_pid) > 0u) {
                        if (intent == ControlFieldIntent::Enable) {
                            push_err(out_diags, doc.source_path, entry.line, entry.col, "cli_same_tier_conflict",
                                     "key '" + tname + "." + k + "' contradicts disabled pass '-" +
                                     std::string(pass_id_name(*ctrl_pid)) + "' in the same file");
                            return false;
                        }
                    }
                    if (ctrl_pid.has_value() && doc_enabled.count(*ctrl_pid) > 0u) {
                        if (intent == ControlFieldIntent::Disable ||
                            is_pass_hard_disable_for_enable(tname, k, entry.value)) {
                            push_err(out_diags, doc.source_path, entry.line, entry.col, "cli_same_tier_conflict",
                                     "key '" + tname + "." + k + "' contradicts enabled pass '+" +
                                     std::string(pass_id_name(*ctrl_pid)) + "' in the same file");
                            return false;
                        }
                    }
                }
            }
        }

        // Apply [plan].
        if (const auto pt = doc.tables.find("plan"); pt != doc.tables.end()) {
            const auto & tbl = pt->second;
            std::optional<EntryMode> doc_entry_mode;
            std::uint32_t doc_em_line = 0u;
            std::uint32_t doc_em_col = 0u;
            std::optional<std::string> doc_entry_pass;
            std::uint32_t doc_ep_line = 0u;
            std::uint32_t doc_ep_col = 0u;
            std::string doc_meta_base;
            std::uint32_t doc_passes_line = 0u;
            std::uint32_t doc_passes_col = 0u;

            if (const auto it = tbl.find("entry_mode"); it != tbl.end()) {
                const std::string & em_s = std::get<std::string>(it->second.value);
                if (em_s == "manual") {
                    doc_entry_mode = EntryMode::Manual;
                } else if (em_s == "auto") {
                    doc_entry_mode = EntryMode::Auto;
                } else {
                    push_err(out_diags, doc.source_path, it->second.line, it->second.col,
                             "invalid_value_type",
                             "invalid [plan].entry_mode '" + em_s + "' (expected \"auto\" or \"manual\")");
                    return false;
                }
                doc_em_line = it->second.line;
                doc_em_col = it->second.col;
            }
            if (const auto it = tbl.find("entry_pass"); it != tbl.end()) {
                const std::string & ep_s = std::get<std::string>(it->second.value);
                if (!is_registered_entry_pass(ep_s)) {
                    push_err(out_diags, doc.source_path, it->second.line, it->second.col,
                             "unknown_entry_pass",
                             "unrecognized [plan].entry_pass '" + ep_s +
                             "' (built-in entry passes: \"entry.auto\", \"entry.manual\")");
                    return false;
                }
                doc_entry_pass = ep_s;
                doc_ep_line = it->second.line;
                doc_ep_col = it->second.col;
            }
            if (doc_entry_mode.has_value() && doc_entry_pass.has_value()) {
                EntryPassDescriptor ep_desc{};
                const bool has_desc = find_entry_pass_descriptor(*doc_entry_pass, ep_desc);
                const bool pass_is_manual = has_desc ? ep_desc.is_strict_manual : (*doc_entry_pass == "entry.manual");
                const bool mode_is_manual = (*doc_entry_mode == EntryMode::Manual);
                if ((!has_desc || ep_desc.is_builtin) && pass_is_manual != mode_is_manual) {
                    push_err(out_diags, doc.source_path, doc_ep_line, doc_ep_col,
                             "conflicting_entry_mode_and_pass",
                             "[plan].entry_mode='" + std::string(entry_mode_name(*doc_entry_mode)) +
                             "' conflicts with [plan].entry_pass='" + *doc_entry_pass + "' in the same file");
                    return false;
                }
            }
            if (const auto it = tbl.find("passes"); it != tbl.end()) {
                doc_passes_line = it->second.line;
                doc_passes_col = it->second.col;
                const auto & list = std::get<std::vector<std::string>>(it->second.value);
                for (const auto & item : list) {
                    const std::string norm = normalize_meta_base_token(item);
                    if (is_meta_base_token(norm)) {
                        doc_meta_base = norm;
                    }
                }
            }
            const bool doc_declares_manual =
                (doc_entry_mode.has_value() && *doc_entry_mode == EntryMode::Manual) ||
                (doc_entry_pass.has_value() && *doc_entry_pass == "entry.manual");
            if (doc_declares_manual && is_auto_or_soft_meta_base(doc_meta_base)) {
                push_err(out_diags, doc.source_path,
                         doc_passes_line != 0u ? doc_passes_line : doc_em_line,
                         doc_passes_col != 0u ? doc_passes_col : doc_em_col,
                         "manual_mode_forbids_auto_base",
                         "[plan].entry_mode=\"manual\" cannot be combined with automatic/soft preset base '" +
                         doc_meta_base + "' in [plan].passes");
                return false;
            }
            if (doc_entry_mode.has_value()) {
                out_request.entry_mode = *doc_entry_mode;
                out_request.entry_mode_explicit = true;
                out_request.entry_mode_source = src;
                out_request.entry_mode_source_file = doc.source_path;
                entry_mode_seq = doc_seq;
            }
            if (doc_entry_pass.has_value()) {
                out_request.entry_pass = *doc_entry_pass;
                out_request.entry_pass_explicit = true;
                out_request.entry_pass_source = src;
                out_request.entry_pass_source_file = doc.source_path;
                entry_pass_seq = doc_seq;
            }
            if (const auto it = tbl.find("auto_opt"); it != tbl.end()) {
                out_request.auto_opt_explicit = (std::get<std::string>(it->second.value) == "on");
                out_request.auto_opt_source = src;
                out_request.auto_opt_source_file = doc.source_path;
                auto_opt_seq = doc_seq;
            }
            if (const auto it = tbl.find("strict_tuning"); it != tbl.end()) {
                out_request.strict_tuning = std::get<bool>(it->second.value);
                out_request.strict_tuning_explicit = true;
                out_request.strict_tuning_source = src;
            }
            if (const auto it = tbl.find("strict_exact"); it != tbl.end()) {
                out_request.strict_exact = std::get<bool>(it->second.value);
                out_request.strict_exact_explicit = true;
                out_request.strict_exact_source = src;
            }
            if (const auto it = tbl.find("hot_switch_api"); it != tbl.end()) {
                out_request.hot_switch_api = std::get<bool>(it->second.value);
                out_request.hot_switch_api_explicit = true;
                out_request.hot_switch_api_source = src;
            }
            if (const auto it = tbl.find("passes"); it != tbl.end()) {
                const auto & list = std::get<std::vector<std::string>>(it->second.value);
                for (const auto & item : list) {
                    const std::string norm = normalize_meta_base_token(item);
                    if (is_meta_base_token(norm)) {
                        if (!out_request.meta_preset_base.empty() && out_request.meta_preset_base != norm) {
                            out_request.base_reset_by = doc.source_path;
                        }
                        out_request.meta_preset_base = norm;
                        out_request.meta_preset_source = src;
                        out_request.meta_preset_source_file = doc.source_path;
                        meta_preset_seq = doc_seq;
                    } else if (!item.empty() && (item[0] == '+' || item[0] == '-')) {
                        const auto pid = parse_pass_id(item.substr(1u));
                        if (pid.has_value()) {
                            const bool en = (item[0] == '+');
                            record_pass_directive(out_request, *pid, en, src, doc.source_path, it->second.line);
                            if (*pid == PassId::GuardDesktopVram && en) {
                                out_request.desktop_vram_global_seqs["guard"] = doc_seq;
                            }
                        }
                    }
                }
            }
        }

        // Apply [pass.*] and [obs.telemetry] deterministically (sorted tables and keys).
        std::vector<std::string> tnames;
        for (const auto & tkv : doc.tables) {
            if (tkv.first != "match" && tkv.first != "plan") {
                tnames.push_back(tkv.first);
            }
        }
        std::sort(tnames.begin(), tnames.end());
        for (const auto & tname : tnames) {
            const auto & tbl = doc.tables.at(tname);
            std::vector<std::string> klist;
            klist.reserve(tbl.size());
            for (const auto & kv : tbl) klist.push_back(kv.first);
            std::sort(klist.begin(), klist.end());

            std::string dev_id;
            const bool is_dev_guard_table = is_desktop_vram_device_table_name(tname, &dev_id);

            for (const auto & k : klist) {
                const auto & entry = tbl.at(k);
                const std::string qk = tname + "." + k;

                // Policy lock permissions in normal user config files are strictly tighten-only.
                if ((tname == "pass.guard.desktop_vram" || is_dev_guard_table) &&
                    (k == "allow_headless_override" || k == "allow_uma_relax") &&
                    std::holds_alternative<bool>(entry.value)) {
                    const bool req_grant = std::get<bool>(entry.value);
                    apply_policy_lock_key(doc.source_path, entry.line, entry.col,
                                          is_dev_guard_table ? dev_id : std::string{},
                                          k, req_grant, PolicySourceTrust::UntrustedUser);
                    if (req_grant) {
                        // Denied self-grant must NOT be recorded as an effective true intent.
                        continue;
                    }
                }

                if (is_dev_guard_table) {
                    FieldProvenance prov{};
                    prov.qualified_key = qk;
                    prov.intent_state = is_auto_intent_value(entry.value)
                        ? ValueIntentState::ExplicitAuto
                        : ValueIntentState::ExplicitValue;
                    prov.source = src;
                    prov.source_file = doc.source_path;
                    prov.line = entry.line;
                    prov.resolved_literal = format_toml_value_literal(entry.value);
                    prov.reason = (src == ValueSource::ConfigDir) ? "config_dir" : "config_file";
                    out_request.desktop_vram_device_intents[dev_id][k] = std::move(prov);
                    out_request.desktop_vram_device_seqs[dev_id][k] = doc_seq;
                    continue;
                }

                ControlFieldIntent doc_field_intent = ControlFieldIntent::None;
                const auto doc_ctrl_pid = classify_control_field(tname, k, entry.value, doc_field_intent);
                const bool same_doc_directive = doc_ctrl_pid.has_value() &&
                    (doc_enabled.count(*doc_ctrl_pid) > 0u || doc_disabled.count(*doc_ctrl_pid) > 0u);
                reconcile_field_with_pass_directives(
                    out_request, tname, k, entry.value, src, same_doc_directive);
                FieldProvenance prov{};
                prov.qualified_key = qk;
                prov.intent_state = is_auto_intent_value(entry.value)
                    ? ValueIntentState::ExplicitAuto
                    : ValueIntentState::ExplicitValue;
                prov.source = src;
                prov.source_file = doc.source_path;
                prov.line = entry.line;
                prov.resolved_literal = format_toml_value_literal(entry.value);
                prov.reason = (src == ValueSource::ConfigDir) ? "config_dir" : "config_file";
                if (tname == "pass.guard.desktop_vram") {
                    out_request.desktop_vram_global_seqs[k] = doc_seq;
                    if (k == "guard") {
                        out_request.desktop_guard_off_via_legacy_entrypoint =
                            (doc.detected_format == ConfigFormat::LegacyFlatCfg &&
                             prov.resolved_literal == "off");
                        if (prov.resolved_literal != "off") {
                            out_request.desktop_guard_off_via_minus_pass = false;
                        }
                    }
                }
                out_request.field_intents[qk] = std::move(prov);
                field_seq[qk] = doc_seq;

                if (qk == "pass.guard.device_placement.tensor_split" &&
                    std::holds_alternative<std::vector<double>>(entry.value)) {
                    out_request.explicit_tensor_split = std::get<std::vector<double>>(entry.value);
                }
            }
        }

        // Compile and merge declarative [[rule]] blocks in declaration order (config_dir -> config_file).
        for (const auto & rb : doc.rules) {
            if (out_request.rules.size() >= kMaxDeclarativeRules) {
                push_err(out_diags, doc.source_path, rb.line, rb.col, "config_limit_exceeded",
                         "merged [[rule]] count exceeds maximum limit of " +
                         std::to_string(kMaxDeclarativeRules));
                return false;
            }
            CompiledRule compiled{};
            std::vector<ParseDiagnostic> rule_diags;
            if (!compile_toml_rule_block(rb, doc.source_path, compiled, rule_diags)) {
                out_diags.insert(out_diags.end(), rule_diags.begin(), rule_diags.end());
                return false;
            }
            // Deduplicate warnings already recorded during parse_config_file/text into the same vector.
            for (auto & rd : rule_diags) {
                if (!rd.is_warning) {
                    out_diags.push_back(std::move(rd));
                    continue;
                }
                const bool dup = std::any_of(out_diags.begin(), out_diags.end(), [&](const ParseDiagnostic & ex) {
                    return ex.is_warning && ex.file == rd.file && ex.line == rd.line &&
                           ex.col == rd.col && ex.code == rd.code;
                });
                if (!dup) {
                    out_diags.push_back(std::move(rd));
                }
            }
            if (!seen_merged_rule_names.insert(compiled.name).second) {
                push_err(out_diags, doc.source_path, rb.line, rb.col, "duplicate_rule_name",
                         "duplicate [[rule]] name '" + compiled.name + "' across merged configuration layers");
                return false;
            }
            compiled.from_config_dir = (src == ValueSource::ConfigDir);
            out_request.rules.push_back(std::move(compiled));
        }
        return true;
    };

    // 2. Apply ConfigDir docs (already sorted ASCII lex order) and then Explicit ConfigFile docs.
    for (const auto & doc : input.config_dir_docs) {
        if (!apply_doc(doc, ValueSource::ConfigDir)) {
            return false;
        }
    }
    for (const auto & doc : input.explicit_config_docs) {
        if (!apply_doc(doc, ValueSource::ConfigFile)) {
            return false;
        }
    }

    // 3. Parse CLI --ppr-passes and CLI legacy options, detecting CLI same-tier conflicts.
    CliPassesParseResult cli_passes{};
    bool has_cli_passes = false;
    if (input.cli_passes_expr.has_value()) {
        if (!parse_cli_passes_shortcut(*input.cli_passes_expr, cli_passes, out_diags)) {
            return false;
        }
        has_cli_passes = true;
    }

    std::set<PassId> cli_passes_enabled;
    std::set<PassId> cli_passes_disabled;
    std::map<std::string, std::string> cli_passes_tunings;
    if (has_cli_passes) {
        for (const auto & d : cli_passes.directives) {
            if (d.is_enable) cli_passes_enabled.insert(d.pass_id);
            else cli_passes_disabled.insert(d.pass_id);
            const std::string pname = pass_id_name(d.pass_id);
            for (const auto & t : d.tunings) {
                cli_passes_tunings["pass." + pname + "." + t.key] = t.raw_literal;
            }
        }
    }

    std::map<std::string, std::pair<std::string, TomlEntry>> cli_legacy_resolved;
    for (const auto & kv : input.cli_legacy_options) {
        std::string tname;
        std::string ckey;
        TomlEntry entry{};
        if (!translate_legacy_kv(kv.first, kv.second, "<cli>", 0u, 0u, kEntrypointCli,
                                 tname, ckey, entry, out_diags)) {
            return false;
        }
        const std::string qk = tname + "." + ckey;
        const std::string lit = format_toml_value_literal(entry.value);

        // Same-tier legacy CLI conflict check (e.g. --direct-io on --io-uring-direct off).
        if (const auto prev = cli_legacy_resolved.find(qk); prev != cli_legacy_resolved.end()) {
            if (prev->second.first != lit) {
                push_err(out_diags, "<cli>", 0u, 0u, "cli_same_tier_conflict",
                         "conflicting CLI flags for '" + qk + "': '" + prev->second.first +
                         "' vs '" + lit + "'");
                return false;
            }
        }

        // Cross-check against --ppr-passes in the same CLI tier (intra-pass & cross-pass control keys).
        if (has_cli_passes) {
            if (qk == "plan.passes" && !cli_passes.meta_preset_base.empty()) {
                const auto & v = std::get<std::vector<std::string>>(entry.value);
                if (!v.empty() && v[0] != cli_passes.meta_preset_base) {
                    push_err(out_diags, "<cli>", 0u, 0u, "cli_same_tier_conflict",
                             "CLI --ppr-preset='" + v[0] + "' conflicts with --ppr-passes base '" +
                             cli_passes.meta_preset_base + "'");
                    return false;
                }
            }
            if (const auto pt = cli_passes_tunings.find(qk); pt != cli_passes_tunings.end()) {
                if (pt->second != lit) {
                    push_err(out_diags, "<cli>", 0u, 0u, "cli_same_tier_conflict",
                             "CLI flag '" + kv.first + "=" + lit + "' contradicts --ppr-passes tuning '" +
                             qk + "=" + pt->second + "'");
                    return false;
                }
            }
            // Check e.g. --ppr-passes "auto,-moe.cold_cpu" + --hetero-cold-cpu on,
            // AND cross-pass --ppr-passes "auto,-kv.tiered_m3" + --kv-offload-mode b2_paged!
            ControlFieldIntent ctrl_intent = ControlFieldIntent::None;
            const auto ctrl_pid = classify_control_field(tname, ckey, entry.value, ctrl_intent);
            if (ctrl_pid.has_value() && cli_passes_disabled.count(*ctrl_pid) > 0u) {
                const bool is_same_table = (tname == "pass." + std::string(pass_id_name(*ctrl_pid)));
                if (ctrl_intent == ControlFieldIntent::Enable ||
                    (is_same_table && !is_pass_off_compatible_with_disable(tname, ckey, entry.value))) {
                    push_err(out_diags, "<cli>", 0u, 0u, "cli_same_tier_conflict",
                             "CLI flag '" + kv.first + "=" + lit + "' conflicts with disabled pass '-" +
                             std::string(pass_id_name(*ctrl_pid)) + "' in --ppr-passes");
                    return false;
                }
            }
            if (ctrl_pid.has_value() && cli_passes_enabled.count(*ctrl_pid) > 0u) {
                if (ctrl_intent == ControlFieldIntent::Disable ||
                    is_pass_hard_disable_for_enable(tname, ckey, entry.value)) {
                    push_err(out_diags, "<cli>", 0u, 0u, "cli_same_tier_conflict",
                             "CLI flag '" + kv.first + "=" + lit + "' conflicts with enabled pass '+" +
                             std::string(pass_id_name(*ctrl_pid)) + "' in --ppr-passes");
                    return false;
                }
            }
        }
        cli_legacy_resolved[qk] = {lit, std::move(entry)};
    }

    // Apply CLI --ppr-entry-mode, --ppr-entry-pass, and --ppr-passes onto out_request.
    const std::uint64_t cli_seq = ++merge_seq;
    std::optional<EntryMode> cli_em;
    std::optional<std::string> cli_ep;
    if (input.cli_entry_mode.has_value()) {
        if (*input.cli_entry_mode == "manual") {
            cli_em = EntryMode::Manual;
        } else if (*input.cli_entry_mode == "auto") {
            cli_em = EntryMode::Auto;
        } else {
            push_err(out_diags, "<cli>", 0u, 0u, "invalid_value_type",
                     "invalid --ppr-entry-mode='" + *input.cli_entry_mode + "' (expected auto or manual)");
            return false;
        }
    }
    if (input.cli_entry_pass.has_value()) {
        if (!is_registered_entry_pass(*input.cli_entry_pass)) {
            push_err(out_diags, "<cli>", 0u, 0u, "unknown_entry_pass",
                     "unrecognized --ppr-entry-pass='" + *input.cli_entry_pass +
                     "' (built-in entry passes: \"entry.auto\", \"entry.manual\")");
            return false;
        }
        cli_ep = *input.cli_entry_pass;
    }
    if (cli_em.has_value() && cli_ep.has_value()) {
        EntryPassDescriptor ep_desc{};
        const bool has_desc = find_entry_pass_descriptor(*cli_ep, ep_desc);
        const bool pass_is_manual = has_desc ? ep_desc.is_strict_manual : (*cli_ep == "entry.manual");
        const bool mode_is_manual = (*cli_em == EntryMode::Manual);
        if ((!has_desc || ep_desc.is_builtin) && pass_is_manual != mode_is_manual) {
            push_err(out_diags, "<cli>", 0u, 0u, "conflicting_entry_mode_and_pass",
                     "CLI --ppr-entry-mode='" + std::string(entry_mode_name(*cli_em)) +
                     "' conflicts with --ppr-entry-pass='" + *cli_ep + "'");
            return false;
        }
    }
    const bool cli_declares_manual =
        (cli_em.has_value() && *cli_em == EntryMode::Manual) ||
        (cli_ep.has_value() && *cli_ep == "entry.manual");
    if (cli_declares_manual && has_cli_passes && is_auto_or_soft_meta_base(cli_passes.meta_preset_base)) {
        push_err(out_diags, "<cli>", 0u, 0u, "manual_mode_forbids_auto_base",
                 "CLI manual entry mode cannot be combined with automatic/soft base '" +
                 cli_passes.meta_preset_base + "' in --ppr-passes");
        return false;
    }
    if (cli_em.has_value()) {
        out_request.entry_mode = *cli_em;
        out_request.entry_mode_explicit = true;
        out_request.entry_mode_source = ValueSource::Cli;
        out_request.entry_mode_source_file = "<cli>";
        entry_mode_seq = cli_seq;
    }
    if (cli_ep.has_value()) {
        out_request.entry_pass = *cli_ep;
        out_request.entry_pass_explicit = true;
        out_request.entry_pass_source = ValueSource::Cli;
        out_request.entry_pass_source_file = "<cli>";
        entry_pass_seq = cli_seq;
    }
    if (has_cli_passes) {
        if (!cli_passes.meta_preset_base.empty()) {
            if (!out_request.meta_preset_base.empty() &&
                out_request.meta_preset_base != cli_passes.meta_preset_base) {
                out_request.base_reset_by = "<cli>";
            }
            out_request.meta_preset_base = cli_passes.meta_preset_base;
            out_request.meta_preset_source = ValueSource::Cli;
            out_request.meta_preset_source_file = "<cli>";
            meta_preset_seq = cli_seq;
        }
        for (const auto & d : cli_passes.directives) {
            record_pass_directive(out_request, d.pass_id, d.is_enable, ValueSource::Cli, "<cli>", 0u);
            if (d.pass_id == PassId::GuardDesktopVram && d.is_enable) {
                out_request.desktop_vram_global_seqs["guard"] = cli_seq;
            }
            const std::string pname = pass_id_name(d.pass_id);
            for (const auto & t : d.tunings) {
                const std::string qk = "pass." + pname + "." + t.key;
                if (d.pass_id == PassId::GuardDesktopVram &&
                    (t.key == "allow_headless_override" || t.key == "allow_uma_relax") &&
                    std::holds_alternative<bool>(t.value)) {
                    const bool req_grant = std::get<bool>(t.value);
                    apply_policy_lock_key("<cli>", 0u, 0u, {}, t.key, req_grant, PolicySourceTrust::UntrustedUser);
                    if (req_grant) {
                        continue;
                    }
                }
                FieldProvenance prov{};
                prov.qualified_key = qk;
                prov.intent_state = is_auto_intent_value(t.value)
                    ? ValueIntentState::ExplicitAuto
                    : ValueIntentState::ExplicitValue;
                prov.source = ValueSource::Cli;
                prov.source_file = "<cli>";
                prov.resolved_literal = t.raw_literal;
                prov.reason = "cli_ppr_passes";
                if (d.pass_id == PassId::GuardDesktopVram) {
                    out_request.desktop_vram_global_seqs[t.key] = cli_seq;
                    if (t.key == "guard") {
                        out_request.desktop_guard_off_via_legacy_entrypoint = false;
                        if (t.raw_literal != "off") {
                            out_request.desktop_guard_off_via_minus_pass = false;
                        }
                    }
                }
                out_request.field_intents[qk] = std::move(prov);
                field_seq[qk] = cli_seq;
            }
        }
    }

    // Apply CLI legacy options onto out_request.
    TomlDocument cli_match_doc{};
    cli_match_doc.source_path = "<cli>";
    MatchFileSpec cli_match_spec{};
    cli_match_spec.source_file = "<cli>";
    for (const auto & kv : cli_legacy_resolved) {
        const std::string & qk = kv.first;
        const TomlEntry & entry = kv.second.second;
        if (qk == "plan.auto_opt") {
            out_request.auto_opt_explicit = (std::get<std::string>(entry.value) == "on");
            out_request.auto_opt_source = ValueSource::Cli;
            out_request.auto_opt_source_file = "<cli>";
            auto_opt_seq = cli_seq;
            continue;
        }
        if (qk == "plan.passes") {
            const auto & list = std::get<std::vector<std::string>>(entry.value);
            if (!list.empty()) {
                if (cli_declares_manual && is_auto_or_soft_meta_base(list[0])) {
                    push_err(out_diags, "<cli>", 0u, 0u, "manual_mode_forbids_auto_base",
                             "CLI manual entry mode conflicts with --ppr-preset='" + list[0] + "'");
                    return false;
                }
                if (!out_request.meta_preset_base.empty() && out_request.meta_preset_base != list[0]) {
                    out_request.base_reset_by = "<cli>";
                }
                out_request.meta_preset_base = list[0];
                out_request.meta_preset_source = ValueSource::Cli;
                out_request.meta_preset_source_file = "<cli>";
                meta_preset_seq = cli_seq;
            }
            continue;
        }
        constexpr std::string_view kMatchPrefix = "match.";
        if (qk.size() > kMatchPrefix.size() && qk.compare(0u, kMatchPrefix.size(), kMatchPrefix) == 0) {
            const std::string mkey = qk.substr(kMatchPrefix.size());
            out_request.match_predicates[mkey] = entry.value;
            cli_match_doc.tables["match"][mkey] = entry;
            cli_match_spec.predicates[mkey] = entry.value;
            if (mkey == "env" && std::holds_alternative<std::string>(entry.value)) {
                out_request.post_budget_env_assertions.emplace_back("<cli>", std::get<std::string>(entry.value));
            }
            continue;
        }
        std::string tname;
        std::string ckey;
        split_qualified_key(qk, tname, ckey);
        ControlFieldIntent cli_field_intent = ControlFieldIntent::None;
        const auto cli_ctrl_pid = classify_control_field(tname, ckey, entry.value, cli_field_intent);
        const bool same_cli_directive = cli_ctrl_pid.has_value() &&
            (cli_passes_enabled.count(*cli_ctrl_pid) > 0u || cli_passes_disabled.count(*cli_ctrl_pid) > 0u);
        reconcile_field_with_pass_directives(
            out_request, tname, ckey, entry.value, ValueSource::Cli, same_cli_directive);

        FieldProvenance prov{};
        prov.qualified_key = qk;
        prov.intent_state = is_auto_intent_value(entry.value)
            ? ValueIntentState::ExplicitAuto
            : ValueIntentState::ExplicitValue;
        prov.source = ValueSource::Cli;
        prov.source_file = "<cli>";
        prov.resolved_literal = kv.second.first;
        prov.reason = "cli";
        if (tname == "pass.guard.desktop_vram") {
            out_request.desktop_vram_global_seqs[ckey] = cli_seq;
        }
        out_request.field_intents[qk] = std::move(prov);
        field_seq[qk] = cli_seq;

        if (qk == "pass.guard.device_placement.tensor_split" &&
            std::holds_alternative<std::vector<double>>(entry.value)) {
            out_request.explicit_tensor_split = std::get<std::vector<double>>(entry.value);
        }
    }
    if (!cli_match_spec.predicates.empty()) {
        out_request.explicit_match_specs.push_back(std::move(cli_match_spec));
    }
    if (!cli_match_doc.tables.empty() && input.explicit_match_snapshot.has_value()) {
        const auto mres = evaluate_document_match(cli_match_doc, *input.explicit_match_snapshot);
        if (!mres.matched) {
            push_err(out_diags, "<cli>", 0u, 0u, "hard_conflict",
                     "explicit CLI --profile-match-* failed: " + mres.reason);
            return false;
        }
    }

    // 4. Process Environment Variables using the unified env-merge helper.
    if (!merge_env_layer(input.env_vars, out_request, out_diags, input.defer_pinned_sync_env_conflict)) {
        return false;
    }

    // 5. Reconcile dual-entry mode (entry_mode / entry_pass) and plan_base_intent across layers.
    auto resolve_entry_mode_for_pass = [](const std::string & ep) -> EntryMode {
        EntryPassDescriptor desc{};
        if (find_entry_pass_descriptor(ep, desc)) {
            return desc.is_strict_manual ? EntryMode::Manual : EntryMode::Auto;
        }
        return (ep == "entry.manual") ? EntryMode::Manual : EntryMode::Auto;
    };
    std::uint64_t winning_entry_seq = 0u;
    if (out_request.entry_pass_explicit && !out_request.entry_mode_explicit) {
        out_request.entry_mode = resolve_entry_mode_for_pass(out_request.entry_pass);
        out_request.entry_mode_source = out_request.entry_pass_source;
        out_request.entry_mode_source_file = out_request.entry_pass_source_file;
        winning_entry_seq = entry_pass_seq;
    } else if (out_request.entry_mode_explicit && out_request.entry_pass_explicit) {
        if (entry_pass_seq > entry_mode_seq) {
            out_request.entry_mode = resolve_entry_mode_for_pass(out_request.entry_pass);
            out_request.entry_mode_source = out_request.entry_pass_source;
            out_request.entry_mode_source_file = out_request.entry_pass_source_file;
            winning_entry_seq = entry_pass_seq;
        } else {
            out_request.entry_pass = (out_request.entry_mode == EntryMode::Manual)
                ? "entry.manual"
                : "entry.auto";
            winning_entry_seq = entry_mode_seq;
        }
    } else if (out_request.entry_mode_explicit) {
        out_request.entry_pass = (out_request.entry_mode == EntryMode::Manual)
            ? "entry.manual"
            : "entry.auto";
        winning_entry_seq = entry_mode_seq;
    } else {
        out_request.entry_mode = EntryMode::Auto;
        out_request.entry_pass = "entry.auto";
    }

    if (out_request.entry_mode == EntryMode::Manual) {
        // Strict manual mode suppresses strictly-lower soft defaults (balanced/throughput/auto
        // preset base and lower auto_opt), while failing closed if a strictly-higher layer
        // specifies an automatic/soft preset base without returning entry_mode to "auto".
        if (is_auto_or_soft_meta_base(out_request.meta_preset_base)) {
            const bool meta_is_lower =
                (out_request.meta_preset_source == ValueSource::Env) ||
                (meta_preset_seq < winning_entry_seq);
            if (meta_is_lower) {
                out_request.base_reset_by = out_request.entry_mode_source_file.empty()
                    ? std::string("entry.manual")
                    : out_request.entry_mode_source_file;
                out_request.meta_preset_base = "none";
                out_request.meta_preset_source = out_request.entry_mode_source;
                out_request.meta_preset_source_file = out_request.entry_mode_source_file;
                out_request.manual_suppressed_lower_soft_defaults = true;
            } else {
                push_err(out_diags,
                         out_request.meta_preset_source_file.empty() ? "<config>" : out_request.meta_preset_source_file,
                         0u, 0u, "manual_mode_forbids_auto_base",
                         "automatic/soft preset base '" + out_request.meta_preset_base +
                         "' conflicts with active entry_mode=\"manual\" (set entry_mode=\"auto\" to re-enable auto mode)");
                return false;
            }
        }
        if (!out_request.auto_opt_explicit.has_value() ||
            (*out_request.auto_opt_explicit &&
             (out_request.auto_opt_source == ValueSource::Env || auto_opt_seq < winning_entry_seq))) {
            out_request.auto_opt_explicit = false;
            out_request.manual_suppressed_lower_soft_defaults = true;
        }
        // Suppress strictly-lower soft "auto" defaults (e.g. lower balanced file setting spec mode="auto"),
        // while preserving same-tier/higher unresolved "auto" (which must fail closed) and lower hard locks.
        for (auto it = out_request.field_intents.begin(); it != out_request.field_intents.end(); ) {
            const auto & fp = it->second;
            const auto sit = field_seq.find(it->first);
            const std::uint64_t fseq = (sit != field_seq.end()) ? sit->second : 0u;
            const bool is_strictly_lower =
                (fp.source == ValueSource::Env) ||
                (fp.source == ValueSource::MetaPresetLayer) ||
                (fseq < winning_entry_seq);
            if (fp.intent_state == ValueIntentState::ExplicitAuto && is_strictly_lower) {
                it = out_request.field_intents.erase(it);
                out_request.manual_suppressed_lower_soft_defaults = true;
            } else {
                ++it;
            }
        }
    }

    if (out_request.entry_pass_explicit && !is_builtin_entry_pass(out_request.entry_pass)) {
        out_request.plan_base_intent = PlanBaseIntent::CustomEntryPass;
    } else if (out_request.entry_mode == EntryMode::Manual) {
        out_request.plan_base_intent = PlanBaseIntent::ManualEntry;
    } else if (out_request.meta_preset_base == "exact" ||
               out_request.meta_preset_base == "balanced" ||
               out_request.meta_preset_base == "throughput") {
        out_request.plan_base_intent = PlanBaseIntent::ExplicitMetaPreset;
    } else if (out_request.meta_preset_base == "none") {
        out_request.plan_base_intent = PlanBaseIntent::LegacyNone;
    } else if (out_request.meta_preset_base == "auto") {
        out_request.plan_base_intent = PlanBaseIntent::ExplicitAuto;
    } else {
        out_request.plan_base_intent = PlanBaseIntent::NoBaseDefault;
    }

    // Suppress unused constant warnings while documenting tracked synonym env constants.
    (void) kEnvHipPinnedSync;
    (void) kEnvCudaPinnedSync;
    (void) kEnvMixedPrefillCap;
    (void) kEnvMixedBatchPrefillCap;
    (void) kEnvDirectIo;
    (void) kEnvIoUringDirect;
    (void) kEnvCsBudget;
    (void) kEnvVramCsBudget;
    (void) kEnvHsBudget;
    (void) kEnvHostHsBudget;
    (void) kEnvPreset;
    (void) kEnvAutoOpt;

    return !has_error_diag(out_diags);
}

bool build_requested_config_from_legacy_layers(const RuntimeConfigLayers & layers,
                                               const std::map<std::string, std::string> & env_vars,
                                               RequestedConfig & out_request,
                                               std::vector<ParseDiagnostic> & out_diags,
                                               bool legacy_entrypoint_compat) {
    auto runtime_opts_to_doc = [](const RuntimeOptions & opts,
                                  const std::unordered_map<std::string, std::string> & src_files,
                                  const std::string & default_path) -> TomlDocument {
        TomlDocument doc{};
        doc.source_path = default_path;
        doc.detected_format = ConfigFormat::LegacyFlatCfg;
        doc.schema_version = 1;

        auto put = [&](const std::string & tbl, const std::string & key, TomlValue val) {
            TomlEntry e{};
            e.value = std::move(val);
            e.quote_kind = StringQuoteKind::UnquotedLegacy;
            doc.tables[tbl][key] = std::move(e);
        };
        (void) src_files;

        if (opts.entry_mode.has_value()) {
            put("plan", "entry_mode", *opts.entry_mode);
        }
        if (opts.entry_pass.has_value()) {
            put("plan", "entry_pass", *opts.entry_pass);
        }
        if (opts.auto_opt.has_value()) {
            put("plan", "auto_opt", std::string(auto_opt_mode_name(*opts.auto_opt)));
        }
        if (opts.plan_base_token.has_value() && !opts.plan_base_token->empty()) {
            put("plan", "passes", std::vector<std::string>{*opts.plan_base_token});
        } else if (opts.ppr_preset.has_value() && *opts.ppr_preset != PprPresetMode::none) {
            put("plan", "passes", std::vector<std::string>{ppr_preset_mode_name(*opts.ppr_preset)});
        }
        if (opts.backend.has_value()) {
            put("pass.guard.device_placement", "backend", std::string(backend_preference_name(*opts.backend)));
        }
        if (opts.devices.has_value()) {
            if (opts.devices->empty()) {
                put("pass.guard.device_placement", "device", std::string("auto"));
            } else {
                std::vector<std::int64_t> iv;
                for (int d : *opts.devices) iv.push_back(d);
                put("pass.guard.device_placement", "device", std::move(iv));
            }
        }
        if (opts.tensor_split.has_value()) {
            std::vector<double> dv;
            for (float f : *opts.tensor_split) dv.push_back(static_cast<double>(f));
            put("pass.guard.device_placement", "tensor_split", std::move(dv));
        }
        if (opts.flash_attn.has_value()) {
            put("pass.guard.device_placement", "flash_attn", std::string(flash_attn_mode_name(*opts.flash_attn)));
        }
        if (opts.io_engine.has_value()) {
            put("pass.io.storage_engine", "io_engine", std::string(io_engine_name(*opts.io_engine)));
        }
        if (opts.io_uring_qd.has_value()) {
            put("pass.io.storage_engine", "io_uring_qd", static_cast<std::int64_t>(*opts.io_uring_qd));
        }
        if (opts.io_uring_direct.has_value()) {
            std::string ds = "off";
            switch (*opts.io_uring_direct) {
                case IoDirectMode::off: ds = "off"; break;
                case IoDirectMode::all: ds = "on"; break;
                case IoDirectMode::prefill_only: ds = "prefill"; break;
                case IoDirectMode::auto_select: ds = "auto"; break;
            }
            put("pass.io.storage_engine", "direct_io", std::move(ds));
        }
        if (opts.io_uring_direct_slots.has_value()) {
            put("pass.io.storage_engine", "io_uring_direct_slots",
                static_cast<std::int64_t>(*opts.io_uring_direct_slots));
        }
        if (opts.cs_pretouch.has_value()) {
            put("pass.moe.paged_pool", "cs_pretouch", *opts.cs_pretouch);
        }
        if (opts.expert_fadv_random.has_value()) {
            put("pass.io.storage_engine", "expert_fadv_random", *opts.expert_fadv_random);
        }
        if (opts.expert_fadv_dontneed.has_value()) {
            put("pass.io.storage_engine", "expert_fadv_dontneed", *opts.expert_fadv_dontneed);
        }
        if (opts.nonexpert_pack.has_value()) {
            put("pass.io.storage_engine", "nonexpert_pack", *opts.nonexpert_pack);
        }
        if (opts.nonexpert_pack_madv_seq.has_value()) {
            put("pass.io.storage_engine", "nonexpert_pack_madv_seq", *opts.nonexpert_pack_madv_seq);
        }
        if (opts.prefill_cs_retain.has_value()) {
            put("pass.moe.async_pipeline", "prefill_cs_retain",
                std::string(prefill_cs_retain_name(*opts.prefill_cs_retain)));
        }
        if (opts.prefill_double_buffer.has_value()) {
            put("pass.moe.async_pipeline", "prefill_double_buffer", *opts.prefill_double_buffer);
        }
        if (opts.prefill_coalesce_read.has_value()) {
            put("pass.moe.async_pipeline", "prefill_coalesce_read", *opts.prefill_coalesce_read);
        }
        if (opts.group_identity_check.has_value()) {
            put("pass.guard.hw_compat", "group_identity_check", *opts.group_identity_check);
        }
        if (opts.p0_io_threads.has_value()) {
            put("pass.io.storage_engine", "p0_io_threads", static_cast<std::int64_t>(*opts.p0_io_threads));
        }
        if (opts.p0_max_rounds.has_value()) {
            put("pass.io.storage_engine", "p0_max_rounds", static_cast<std::int64_t>(*opts.p0_max_rounds));
        }
        if (opts.p0_coalesce_us.has_value()) {
            put("pass.io.storage_engine", "p0_coalesce_us", static_cast<std::int64_t>(*opts.p0_coalesce_us));
        }
        if (opts.p0_coalesce_min.has_value()) {
            put("pass.io.storage_engine", "p0_coalesce_min", static_cast<std::int64_t>(*opts.p0_coalesce_min));
        }
        if (opts.p0_tail_wait_us.has_value()) {
            put("pass.io.storage_engine", "p0_tail_wait_us", static_cast<std::int64_t>(*opts.p0_tail_wait_us));
        }
        if (opts.sched_d21.has_value()) {
            put("pass.io.storage_engine", "sched_d21", *opts.sched_d21);
        }
        if (opts.p0_pause_p2.has_value()) {
            put("pass.io.storage_engine", "p0_pause_p2", *opts.p0_pause_p2);
        }
        if (opts.p2_cancel_roles.has_value()) {
            put("pass.io.storage_engine", "p2_cancel_roles", *opts.p2_cancel_roles);
        }
        if (opts.p2_role_ready.has_value()) {
            put("pass.io.storage_engine", "p2_role_ready", *opts.p2_role_ready);
        }
        if (opts.slot_pool.enabled.has_value()) {
            put("pass.moe.paged_pool", "slot_pool", std::string(*opts.slot_pool.enabled ? "on" : "off"));
        }
        if (opts.slot_pool.class_weights.has_value()) {
            put("pass.moe.paged_pool", "slot_class_weights", *opts.slot_pool.class_weights);
        }
        if (opts.slot_pool.stats_out.has_value()) {
            put("obs.telemetry", "slot_pool_stats_out", *opts.slot_pool.stats_out);
        }
        if (opts.prefetch_direct.has_value()) {
            put("pass.io.storage_engine", "prefetch_direct", std::string(*opts.prefetch_direct ? "on" : "off"));
        }
        if (opts.desktop_vram_guard.has_value()) {
            put("pass.guard.desktop_vram", "guard",
                std::string(desktop_vram_guard_mode_name(*opts.desktop_vram_guard)));
        }
        if (opts.desktop_vram_headroom_tier.has_value()) {
            put("pass.guard.desktop_vram", "headroom_tier", *opts.desktop_vram_headroom_tier);
        }
        if (opts.desktop_vram_max_pct.has_value()) {
            put("pass.guard.desktop_vram", "max_pct", *opts.desktop_vram_max_pct);
        }
        if (opts.aos_cache.has_value()) {
            put("pass.io.storage_engine", "aos_cache", *opts.aos_cache);
        }
        if (opts.aos_verify.has_value()) {
            put("pass.io.storage_engine", "aos_verify", *opts.aos_verify);
        }
        if (opts.aos_cache_dir.has_value()) {
            put("pass.io.storage_engine", "aos_cache_dir", *opts.aos_cache_dir);
        }
        if (opts.aos_pack_scope.has_value()) {
            put("pass.io.storage_engine", "aos_pack_scope", *opts.aos_pack_scope);
        }
        if (opts.aos_pack_min_free_bytes.has_value()) {
            put("pass.io.storage_engine", "aos_pack_min_free_bytes",
                static_cast<std::int64_t>(*opts.aos_pack_min_free_bytes));
        }
        if (opts.hetero_io_threads.has_value()) {
            put("pass.io.storage_engine", "io_threads", static_cast<std::int64_t>(*opts.hetero_io_threads));
        }
        if (opts.hetero_vram_policy.has_value()) {
            put("pass.moe.vram_policy", "policy", std::string(hetero_vram_policy_name(*opts.hetero_vram_policy)));
        }
        if (opts.hetero_cold_cpu.has_value()) {
            put("pass.moe.cold_cpu", "mode", std::string(hetero_cold_cpu_mode_name(*opts.hetero_cold_cpu)));
        }
        if (opts.hetero_cold_threads.has_value()) {
            put("pass.moe.cold_cpu", "threads", static_cast<std::int64_t>(*opts.hetero_cold_threads));
        }
        if (opts.hetero_hs_tiering.has_value()) {
            put("pass.moe.paged_pool", "hs_tiering",
                std::string(hetero_hs_tiering_mode_name(*opts.hetero_hs_tiering)));
        }
        if (opts.hetero_prefetch.has_value()) {
            put("pass.moe.vram_policy", "prefetch", false);
        }
        if (opts.hetero_max_promo_per_layer.has_value()) {
            put("pass.moe.vram_policy", "max_promo_per_layer",
                static_cast<std::int64_t>(*opts.hetero_max_promo_per_layer));
        }
        if (opts.hetero_promo_hysteresis.has_value()) {
            put("pass.moe.vram_policy", "promo_hysteresis",
                static_cast<std::int64_t>(*opts.hetero_promo_hysteresis));
        }
        if (opts.hetero_promo_grace.has_value()) {
            put("pass.moe.vram_policy", "promo_grace", static_cast<std::int64_t>(*opts.hetero_promo_grace));
        }
        if (opts.hetero_evict_cooldown.has_value()) {
            put("pass.moe.vram_policy", "evict_cooldown",
                static_cast<std::int64_t>(*opts.hetero_evict_cooldown));
        }
        if (opts.hetero_prefill_protect_decode_hot.has_value()) {
            put("pass.moe.vram_policy", "prefill_protect_decode_hot",
                *opts.hetero_prefill_protect_decode_hot);
        }
        if (opts.hetero_uma_host_hs.has_value()) {
            put("pass.guard.hw_compat", "uma_host_hs", std::string(*opts.hetero_uma_host_hs ? "on" : "off"));
        }
        if (opts.hetero_resident_mode.has_value()) {
            put("pass.moe.paged_pool", "resident_mode",
                std::string(*opts.hetero_resident_mode ? "auto" : "off"));
        }
        if (opts.hetero_paged_floor_pct.has_value()) {
            put("pass.moe.paged_pool", "paged_floor_pct",
                static_cast<std::int64_t>(*opts.hetero_paged_floor_pct));
        }
        if (opts.hetero_resident_routes.has_value()) {
            put("pass.moe.paged_pool", "resident_routes", *opts.hetero_resident_routes);
        }
        if (opts.hetero_adaptive_ubatch.has_value()) {
            put("pass.moe.paged_pool", "adaptive_ubatch",
                std::string(*opts.hetero_adaptive_ubatch ? "on" : "off"));
        }
        if (opts.hetero_driver_reserve.has_value()) {
            put("pass.guard.desktop_vram", "driver_reserve",
                static_cast<std::int64_t>(*opts.hetero_driver_reserve));
        }
        if (opts.kv_offload_mode.has_value()) {
            put("pass.cap.joint_solver", "kv_offload_mode",
                std::string(kv_offload_mode_name(*opts.kv_offload_mode)));
        }
        if (opts.kv_auto_exact.has_value()) {
            put("pass.cap.joint_solver", "kv_auto_exact", *opts.kv_auto_exact);
        }
        if (opts.kv_ram_budget.has_value()) {
            put("pass.cap.joint_solver", "kv_ram_budget", static_cast<std::int64_t>(*opts.kv_ram_budget));
        }
        if (opts.kv_disk_dir.has_value()) {
            put("pass.kv.disk_spill", "dir", *opts.kv_disk_dir);
        }
        if (opts.kv_disk_budget.has_value()) {
            put("pass.kv.disk_spill", "budget", static_cast<std::int64_t>(*opts.kv_disk_budget));
        }
        if (opts.kv_disk_coalesce_mib.has_value()) {
            put("pass.kv.disk_spill", "coalesce_mib", static_cast<std::int64_t>(*opts.kv_disk_coalesce_mib));
        }
        if (opts.kv_disk_min_tokens.has_value()) {
            put("pass.kv.disk_spill", "min_tokens", static_cast<std::int64_t>(*opts.kv_disk_min_tokens));
        }
        if (opts.kv_disk_flush_on_exit.has_value()) {
            put("pass.kv.disk_spill", "flush_on_exit", *opts.kv_disk_flush_on_exit);
        }
        if (opts.kv_spill_direct_io.has_value()) {
            put("pass.kv.disk_spill", "direct_io", std::string(*opts.kv_spill_direct_io ? "on" : "off"));
        }
        if (opts.kv_b1_cpu_layers.has_value()) {
            put("pass.cap.joint_solver", "kv_b1_cpu_layers",
                static_cast<std::int64_t>(*opts.kv_b1_cpu_layers));
        }
        if (opts.kv_b2_exec_mode.has_value()) {
            put("pass.kv.tiered_m3", "exec", std::string(kv_b2_exec_mode_name(*opts.kv_b2_exec_mode)));
        }
        if (opts.kv_b2_page_tokens.has_value()) {
            put("pass.kv.tiered_m3", "page_tokens", static_cast<std::int64_t>(*opts.kv_b2_page_tokens));
        }
        if (opts.kv_b2_bypass_tokens.has_value()) {
            put("pass.kv.tiered_m3", "bypass_tokens", static_cast<std::int64_t>(*opts.kv_b2_bypass_tokens));
        }
        if (opts.kv_b2_sparse.has_value()) {
            put("pass.kv.tiered_m3", "sparse", *opts.kv_b2_sparse);
        }
        if (opts.kv_b2_topk_pages.has_value()) {
            put("pass.kv.tiered_m3", "topk_pages", static_cast<std::int64_t>(*opts.kv_b2_topk_pages));
        }
        if (opts.kv_b2_sink_pages.has_value()) {
            put("pass.kv.tiered_m3", "sink_pages", static_cast<std::int64_t>(*opts.kv_b2_sink_pages));
        }
        if (opts.kv_b2_recent_pages.has_value()) {
            put("pass.kv.tiered_m3", "recent_pages", static_cast<std::int64_t>(*opts.kv_b2_recent_pages));
        }
        if (opts.kv_b3_cold_dtype.has_value()) {
            put("pass.kv.tiered_m3", "cold_dtype",
                std::string(kv_b3_cold_dtype_name(*opts.kv_b3_cold_dtype)));
        }
        if (opts.kv_b3_hot_pages.has_value()) {
            put("pass.kv.tiered_m3", "hot_pages", static_cast<std::int64_t>(*opts.kv_b3_hot_pages));
        }
        if (opts.kv_b3_summary_dtype.has_value()) {
            put("pass.kv.tiered_m3", "summary_dtype",
                std::string(kv_b3_summary_dtype_name(*opts.kv_b3_summary_dtype)));
        }
        if (opts.kv_b3_warm_pages.has_value()) {
            put("pass.kv.warm_cache", "pages", static_cast<std::int64_t>(*opts.kv_b3_warm_pages));
        }
        if (opts.kv_b3_warm_lag1.has_value()) {
            put("pass.kv.warm_cache", "lag1", *opts.kv_b3_warm_lag1);
        }
        if (opts.kv_b3_warm_dtype.has_value()) {
            put("pass.kv.warm_cache", "dtype", std::string(kv_b3_warm_dtype_name(*opts.kv_b3_warm_dtype)));
        }
        if (opts.kv_streaming.has_value()) {
            put("pass.kv.streaming_qsa", "mode", std::string(*opts.kv_streaming ? "on" : "off"));
        }
        if (opts.kv_streaming_granularity.has_value()) {
            put("pass.kv.streaming_qsa", "granularity",
                std::string(kv_streaming_granularity_name(*opts.kv_streaming_granularity)));
        }
        if (opts.kv_streaming_cs_tokens.has_value()) {
            put("pass.kv.streaming_qsa", "cs_tokens",
                static_cast<std::int64_t>(*opts.kv_streaming_cs_tokens));
        }
        if (opts.kv_streaming_cs_ratio.has_value()) {
            put("pass.kv.streaming_qsa", "cs_ratio", *opts.kv_streaming_cs_ratio);
        }
        if (opts.stream_kv_profile.has_value()) {
            put("obs.telemetry", "stream_kv_profile", *opts.stream_kv_profile);
        }
        if (opts.kv_elastic_borrow.has_value()) {
            put("pass.kv.elastic_tail", "borrow",
                std::string(elastic_kv_borrow_mode_name(*opts.kv_elastic_borrow)));
        }
        if (opts.kv_elastic_floor_pct.has_value()) {
            put("pass.kv.elastic_tail", "floor_pct", static_cast<std::int64_t>(*opts.kv_elastic_floor_pct));
        }
        if (opts.kv_elastic_step_pct.has_value()) {
            put("pass.kv.elastic_tail", "step_pct", static_cast<std::int64_t>(*opts.kv_elastic_step_pct));
        }
        if (opts.kv_elastic_headroom_pct.has_value()) {
            put("pass.kv.elastic_tail", "headroom_pct",
                static_cast<std::int64_t>(*opts.kv_elastic_headroom_pct));
        }
        if (opts.kv_elastic_reclaim_hyst_pct.has_value()) {
            put("pass.kv.elastic_tail", "reclaim_hyst_pct",
                static_cast<std::int64_t>(*opts.kv_elastic_reclaim_hyst_pct));
        }
        if (opts.kv_elastic_reclaim_hold_ms.has_value()) {
            put("pass.kv.elastic_tail", "reclaim_hold_ms",
                static_cast<std::int64_t>(*opts.kv_elastic_reclaim_hold_ms));
        }
        if (opts.async_overlap.has_value()) {
            put("pass.moe.async_pipeline", "overlap",
                std::string(async_overlap_mode_name(*opts.async_overlap)));
        }
        if (opts.async_h2d.has_value()) {
            put("pass.moe.async_pipeline", "h2d", std::string(async_overlap_mode_name(*opts.async_h2d)));
        }
        if (opts.l1l2_antipingpong.has_value()) {
            put("pass.moe.vram_policy", "l1l2_antipingpong", *opts.l1l2_antipingpong);
        }
        if (opts.spec_adaptive_d.has_value()) {
            put("pass.spec.runtime_control", "adaptive_d", *opts.spec_adaptive_d);
        }
        if (opts.spec_auto.has_value()) {
            put("pass.spec.auto_select", "mode", *opts.spec_auto);
        }
        if (opts.spec_strategy.has_value()) {
            put("pass.spec.auto_select", "strategy", *opts.spec_strategy);
        }
        if (opts.spec_concurrency_gate.has_value()) {
            put("pass.spec.runtime_control", "concurrency_gate", *opts.spec_concurrency_gate);
        }
        if (opts.mixed_batch_prefill_cap.has_value()) {
            const auto & cap = *opts.mixed_batch_prefill_cap;
            if (cap == "auto" || cap == "off") {
                put("pass.sched.slot_batching", "mixed_prefill_cap", cap);
            } else {
                std::int64_t cap_i = 0;
                if (parse_i64_checked(cap, cap_i)) {
                    put("pass.sched.slot_batching", "mixed_prefill_cap", cap_i);
                } else {
                    put("pass.sched.slot_batching", "mixed_prefill_cap", cap);
                }
            }
        }
        if (opts.slot_sched_expert_aware.has_value()) {
            put("pass.sched.slot_batching", "expert_aware", *opts.slot_sched_expert_aware);
        }
        if (opts.pinned_sync.has_value()) {
            put("pass.moe.async_pipeline", "pinned_sync", *opts.pinned_sync);
        }
        return doc;
    };

    // 1. Merge ConfigDir + ConfigFile FIRST (without env_vars yet), so CLI overrides are
    //    installed BEFORE env validation (preserving CLI > ConfigFile > ConfigDir > Env).
    ConfigMergeInput mi{};
    mi.legacy_entrypoint_compat = legacy_entrypoint_compat;
    mi.cli_entry_mode = layers.cli_entry_mode;
    mi.cli_entry_pass = layers.cli_entry_pass;

    const auto dir_doc = runtime_opts_to_doc(
        layers.config_dir.options, layers.config_dir.source_files,
        layers.config_dir_path.empty() ? "<config-dir>" : layers.config_dir_path);
    if (!dir_doc.tables.empty()) {
        mi.config_dir_docs.push_back(dir_doc);
    }

    const std::string file_label = layers.loaded_files.empty() ? "<config-file>" : layers.loaded_files.back();
    const auto file_doc = runtime_opts_to_doc(layers.files.options, layers.files.source_files, file_label);
    if (!file_doc.tables.empty()) {
        mi.explicit_config_docs.push_back(file_doc);
    }

    if (!merge_config_layers(mi, out_request, out_diags)) {
        return false;
    }

    // Refine per-field source_file attribution from legacy source_files maps when available.
    auto apply_source_files = [&](const std::unordered_map<std::string, std::string> & src_map,
                                  ValueSource expected_src) {
        std::vector<std::string> keys;
        keys.reserve(src_map.size());
        for (const auto & kv : src_map) keys.push_back(kv.first);
        std::sort(keys.begin(), keys.end());
        for (const auto & raw_k : keys) {
            const LegacyAliasEntry * alias = find_legacy_alias_by_key(raw_k);
            if (!alias) continue;
            const std::string target(alias->canonical_target);
            const std::string & sfile = src_map.at(raw_k);
            if (target == "plan.auto_opt" && out_request.auto_opt_source == expected_src) {
                out_request.auto_opt_source_file = sfile;
            } else if (target == "plan.passes" && out_request.meta_preset_source == expected_src) {
                out_request.meta_preset_source_file = sfile;
            } else if (auto it = out_request.field_intents.find(target);
                       it != out_request.field_intents.end() && it->second.source == expected_src) {
                it->second.source_file = sfile;
            }
        }
    };
    apply_source_files(layers.config_dir.source_files, ValueSource::ConfigDir);
    apply_source_files(layers.files.source_files, ValueSource::ConfigFile);

    // 2. Overlay CLI options BEFORE processing environment variables so higher-precedence CLI
    //    overrides cleanly skip conflicting env aliases (e.g. HIP vs CUDA pinned-sync).
    const auto cli_doc = runtime_opts_to_doc(layers.cli, {}, "<cli>");
    if (const auto pt = cli_doc.tables.find("plan"); pt != cli_doc.tables.end()) {
        std::optional<EntryMode> cli_em;
        std::optional<std::string> cli_ep;
        if (const auto it = pt->second.find("entry_mode"); it != pt->second.end()) {
            const std::string & em = std::get<std::string>(it->second.value);
            if (em == "manual") {
                cli_em = EntryMode::Manual;
            } else if (em == "auto") {
                cli_em = EntryMode::Auto;
            } else {
                push_err(out_diags, "<cli>", 0u, 0u, "invalid_value_type",
                         "invalid entry_mode '" + em + "' (expected \"auto\" or \"manual\")");
                return false;
            }
        }
        if (const auto it = pt->second.find("entry_pass"); it != pt->second.end()) {
            const std::string & ep = std::get<std::string>(it->second.value);
            if (!is_registered_entry_pass(ep)) {
                push_err(out_diags, "<cli>", 0u, 0u, "unknown_entry_pass",
                         "unrecognized entry_pass '" + ep +
                         "' (built-in entry passes: \"entry.auto\", \"entry.manual\")");
                return false;
            }
            cli_ep = ep;
        }
        if (cli_em.has_value() && cli_ep.has_value()) {
            EntryPassDescriptor ep_desc{};
            const bool has_desc = find_entry_pass_descriptor(*cli_ep, ep_desc);
            const bool pass_is_manual = has_desc ? ep_desc.is_strict_manual : (*cli_ep == "entry.manual");
            const bool mode_is_manual = (*cli_em == EntryMode::Manual);
            if ((!has_desc || ep_desc.is_builtin) && pass_is_manual != mode_is_manual) {
                push_err(out_diags, "<cli>", 0u, 0u, "conflicting_entry_mode_and_pass",
                         "CLI entry_mode='" + std::string(entry_mode_name(*cli_em)) +
                         "' conflicts with entry_pass='" + *cli_ep + "'");
                return false;
            }
        }
        if (cli_em.has_value()) {
            out_request.entry_mode = *cli_em;
            out_request.entry_mode_explicit = true;
            out_request.entry_mode_source = ValueSource::Cli;
            out_request.entry_mode_source_file = "<cli>";
            out_request.entry_pass = (out_request.entry_mode == EntryMode::Manual) ? "entry.manual" : "entry.auto";
        }
        if (cli_ep.has_value()) {
            EntryPassDescriptor ep_desc{};
            const bool has_desc = find_entry_pass_descriptor(*cli_ep, ep_desc);
            out_request.entry_pass = *cli_ep;
            out_request.entry_pass_explicit = true;
            out_request.entry_pass_source = ValueSource::Cli;
            out_request.entry_pass_source_file = "<cli>";
            out_request.entry_mode = (has_desc ? ep_desc.is_strict_manual : (out_request.entry_pass == "entry.manual"))
                ? EntryMode::Manual : EntryMode::Auto;
            out_request.entry_mode_source = ValueSource::Cli;
            out_request.entry_mode_source_file = "<cli>";
        }
        if (const auto it = pt->second.find("auto_opt"); it != pt->second.end()) {
            out_request.auto_opt_explicit = (std::get<std::string>(it->second.value) == "on");
            out_request.auto_opt_source = ValueSource::Cli;
            out_request.auto_opt_source_file = "<cli>";
        }
        if (const auto it = pt->second.find("passes"); it != pt->second.end()) {
            const auto & list = std::get<std::vector<std::string>>(it->second.value);
            if (!list.empty()) {
                const bool cli_manual =
                    (cli_em.has_value() && *cli_em == EntryMode::Manual) ||
                    (cli_ep.has_value() && *cli_ep == "entry.manual");
                if (cli_manual &&
                    (list[0] == "auto" || list[0] == "balanced" || list[0] == "throughput")) {
                    push_err(out_diags, "<cli>", 0u, 0u, "manual_mode_forbids_auto_base",
                             "CLI manual entry mode conflicts with automatic/soft base '" + list[0] + "'");
                    return false;
                }
                if (!out_request.meta_preset_base.empty() && out_request.meta_preset_base != list[0]) {
                    out_request.base_reset_by = "<cli>";
                }
                out_request.meta_preset_base = list[0];
                out_request.meta_preset_source = ValueSource::Cli;
                out_request.meta_preset_source_file = "<cli>";
            }
        }
    }
    {
        std::vector<std::string> cli_tables;
        for (const auto & tkv : cli_doc.tables) {
            if (tkv.first != "plan" && tkv.first != "match") {
                cli_tables.push_back(tkv.first);
            }
        }
        std::sort(cli_tables.begin(), cli_tables.end());
        for (const auto & tname : cli_tables) {
            const auto & tbl = cli_doc.tables.at(tname);
            std::vector<std::string> cli_keys;
            for (const auto & kv : tbl) cli_keys.push_back(kv.first);
            std::sort(cli_keys.begin(), cli_keys.end());
            for (const auto & k : cli_keys) {
                const auto & entry = tbl.at(k);
                const std::string qk = tname + "." + k;
                FieldProvenance prov{};
                prov.qualified_key = qk;
                prov.intent_state = is_auto_intent_value(entry.value)
                    ? ValueIntentState::ExplicitAuto
                    : ValueIntentState::ExplicitValue;
                prov.source = ValueSource::Cli;
                prov.source_file = "<cli>";
                prov.resolved_literal = format_toml_value_literal(entry.value);
                prov.reason = "cli";
                out_request.field_intents[qk] = std::move(prov);
                if (qk == "pass.guard.device_placement.tensor_split" &&
                    std::holds_alternative<std::vector<double>>(entry.value)) {
                    out_request.explicit_tensor_split = std::get<std::vector<double>>(entry.value);
                }
            }
        }
    }

    // 3. Process environment variables using the unified env-merge helper.
    if (!merge_env_layer(env_vars, out_request, out_diags)) {
        return false;
    }

    if (out_request.entry_mode == EntryMode::Manual) {
        if (out_request.meta_preset_base == "auto" ||
            out_request.meta_preset_base == "balanced" ||
            out_request.meta_preset_base == "throughput") {
            if (static_cast<int>(out_request.meta_preset_source) < static_cast<int>(out_request.entry_mode_source) ||
                out_request.meta_preset_source == ValueSource::Env) {
                out_request.meta_preset_base = "none";
                out_request.meta_preset_source = out_request.entry_mode_source;
                out_request.meta_preset_source_file = out_request.entry_mode_source_file;
                out_request.manual_suppressed_lower_soft_defaults = true;
            } else {
                push_err(out_diags,
                         out_request.meta_preset_source_file.empty() ? "<config>" : out_request.meta_preset_source_file,
                         0u, 0u, "manual_mode_forbids_auto_base",
                         "automatic/soft preset base '" + out_request.meta_preset_base +
                         "' conflicts with active entry_mode=\"manual\"");
                return false;
            }
        }
        if (!out_request.auto_opt_explicit.has_value() ||
            (*out_request.auto_opt_explicit &&
             (out_request.auto_opt_source == ValueSource::Env ||
              static_cast<int>(out_request.auto_opt_source) < static_cast<int>(out_request.entry_mode_source)))) {
            out_request.auto_opt_explicit = false;
            out_request.manual_suppressed_lower_soft_defaults = true;
        }
        for (auto it = out_request.field_intents.begin(); it != out_request.field_intents.end(); ) {
            const auto & fp = it->second;
            const bool is_strictly_lower =
                (fp.source == ValueSource::Env) ||
                (fp.source == ValueSource::MetaPresetLayer) ||
                (static_cast<int>(fp.source) < static_cast<int>(out_request.entry_mode_source));
            if (fp.intent_state == ValueIntentState::ExplicitAuto && is_strictly_lower) {
                it = out_request.field_intents.erase(it);
                out_request.manual_suppressed_lower_soft_defaults = true;
            } else {
                ++it;
            }
        }
    }
    if (out_request.entry_pass_explicit && !is_builtin_entry_pass(out_request.entry_pass)) {
        out_request.plan_base_intent = PlanBaseIntent::CustomEntryPass;
    } else if (out_request.entry_mode == EntryMode::Manual) {
        out_request.plan_base_intent = PlanBaseIntent::ManualEntry;
    } else if (out_request.meta_preset_base == "exact" ||
               out_request.meta_preset_base == "balanced" ||
               out_request.meta_preset_base == "throughput") {
        out_request.plan_base_intent = PlanBaseIntent::ExplicitMetaPreset;
    } else if (out_request.meta_preset_base == "none") {
        out_request.plan_base_intent = PlanBaseIntent::LegacyNone;
    } else if (out_request.meta_preset_base == "auto") {
        out_request.plan_base_intent = PlanBaseIntent::ExplicitAuto;
    } else {
        out_request.plan_base_intent = PlanBaseIntent::NoBaseDefault;
    }

    // Attach profile_matches from legacy layers preserving each file's assertions independently.
    for (const auto & pm : layers.profile_matches) {
        MatchFileSpec spec{};
        spec.source_file = pm.source_file.empty() ? "<legacy-profile>" : pm.source_file;
        if (pm.arch.has_value()) {
            out_request.match_predicates["arch"] = *pm.arch;
            spec.predicates["arch"] = *pm.arch;
        }
        if (pm.backend.has_value()) {
            const std::string bv(backend_preference_name(*pm.backend));
            out_request.match_predicates["backend"] = bv;
            spec.predicates["backend"] = bv;
        }
        if (pm.topology.has_value()) {
            const std::string tv(device_topology_name(*pm.topology));
            out_request.match_predicates["topology"] = tv;
            spec.predicates["topology"] = tv;
        }
        if (pm.os.has_value()) {
            out_request.match_predicates["os"] = *pm.os;
            spec.predicates["os"] = *pm.os;
        }
        if (pm.layers.has_value()) {
            const auto lv = static_cast<std::int64_t>(*pm.layers);
            out_request.match_predicates["layers"] = lv;
            spec.predicates["layers"] = lv;
        }
        if (pm.experts.has_value()) {
            const auto ev = static_cast<std::int64_t>(*pm.experts);
            out_request.match_predicates["experts"] = ev;
            spec.predicates["experts"] = ev;
        }
        if (pm.top_k.has_value()) {
            const auto kv = static_cast<std::int64_t>(*pm.top_k);
            out_request.match_predicates["topk"] = kv;
            spec.predicates["topk"] = kv;
        }
        if (pm.env_class.has_value()) {
            const std::string envv(env_class_name(*pm.env_class));
            out_request.match_predicates["env"] = envv;
            spec.predicates["env"] = envv;
            out_request.post_budget_env_assertions.emplace_back(spec.source_file, envv);
        }
        if (!spec.predicates.empty()) {
            out_request.explicit_match_specs.push_back(std::move(spec));
        }
    }
    return !has_error_diag(out_diags);
}

bool export_editable_recipe_toml(const RequestedConfig & request,
                                 std::string & out_toml,
                                 std::vector<ParseDiagnostic> & out_diags) {
    out_toml.clear();
    auto is_recipe_source = [](ValueSource src) noexcept -> bool {
        return src == ValueSource::Cli ||
               src == ValueSource::ConfigFile ||
               src == ValueSource::ConfigDir;
    };

    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << "schema_version = 1\n";

    // 1. [match] (if present from config files)
    if (!request.match_predicates.empty()) {
        std::vector<std::string> mkeys;
        for (const auto & kv : request.match_predicates) mkeys.push_back(kv.first);
        std::sort(mkeys.begin(), mkeys.end());
        oss << "\n[match]\n";
        for (const auto & k : mkeys) {
            const auto & val = request.match_predicates.at(k);
            if (std::holds_alternative<std::string>(val)) {
                oss << k << " = " << toml_escape_basic_string(std::get<std::string>(val)) << "\n";
            } else if (std::holds_alternative<std::int64_t>(val)) {
                oss << k << " = " << std::get<std::int64_t>(val) << "\n";
            }
        }
    }

    // 2. [plan] (explicit CLI / config-file intents only; never env or default; preserves explicit false!)
    std::vector<std::string> pass_directives;
    if (!request.meta_preset_base.empty() && is_recipe_source(request.meta_preset_source)) {
        pass_directives.push_back(request.meta_preset_base);
    }
    std::vector<PassId> sorted_en = request.explicit_enable_passes;
    std::sort(sorted_en.begin(), sorted_en.end(), [](PassId a, PassId b) {
        return static_cast<std::uint8_t>(a) < static_cast<std::uint8_t>(b);
    });
    for (PassId pid : sorted_en) {
        const auto pit = request.pass_directive_provenance.find(pid);
        if (pit != request.pass_directive_provenance.end() && !is_recipe_source(pit->second.source)) {
            continue;
        }
        pass_directives.push_back(std::string("+") + pass_id_name(pid));
    }
    std::vector<PassId> sorted_dis = request.explicit_disable_passes;
    std::sort(sorted_dis.begin(), sorted_dis.end(), [](PassId a, PassId b) {
        return static_cast<std::uint8_t>(a) < static_cast<std::uint8_t>(b);
    });
    for (PassId pid : sorted_dis) {
        const auto pit = request.pass_directive_provenance.find(pid);
        if (pit != request.pass_directive_provenance.end() && !is_recipe_source(pit->second.source)) {
            continue;
        }
        pass_directives.push_back(std::string("-") + pass_id_name(pid));
    }

    const bool emit_entry_mode = request.entry_mode_explicit && is_recipe_source(request.entry_mode_source);
    const bool emit_entry_pass = request.entry_pass_explicit && is_recipe_source(request.entry_pass_source);
    const bool emit_auto_opt = request.auto_opt_explicit.has_value() && is_recipe_source(request.auto_opt_source);
    const bool emit_strict_tuning =
        (request.strict_tuning_explicit && is_recipe_source(request.strict_tuning_source)) ||
        (!request.strict_tuning_explicit && request.strict_tuning);
    const bool emit_strict_exact =
        (request.strict_exact_explicit && is_recipe_source(request.strict_exact_source)) ||
        (!request.strict_exact_explicit && request.strict_exact);
    const bool emit_hot_switch_api =
        (request.hot_switch_api_explicit && is_recipe_source(request.hot_switch_api_source)) ||
        (!request.hot_switch_api_explicit && request.hot_switch_api);
    const bool has_plan_fields =
        !pass_directives.empty() || emit_entry_mode || emit_entry_pass || emit_auto_opt ||
        emit_strict_tuning || emit_strict_exact || emit_hot_switch_api;
    if (has_plan_fields) {
        oss << "\n[plan]\n";
        if (emit_entry_mode) {
            oss << "entry_mode = " << toml_escape_basic_string(entry_mode_name(request.entry_mode)) << "\n";
        }
        if (emit_entry_pass) {
            oss << "entry_pass = " << toml_escape_basic_string(request.entry_pass) << "\n";
        }
        if (!pass_directives.empty()) {
            oss << "passes = [";
            for (std::size_t i = 0u; i < pass_directives.size(); ++i) {
                if (i > 0u) oss << ", ";
                oss << toml_escape_basic_string(pass_directives[i]);
            }
            oss << "]\n";
        }
        if (emit_auto_opt) {
            oss << "auto_opt = " << (*request.auto_opt_explicit ? "\"on\"" : "\"off\"") << "\n";
        }
        if (emit_strict_tuning) {
            oss << "strict_tuning = " << (request.strict_tuning ? "true" : "false") << "\n";
        }
        if (emit_strict_exact) {
            oss << "strict_exact = " << (request.strict_exact ? "true" : "false") << "\n";
        }
        if (emit_hot_switch_api) {
            oss << "hot_switch_api = " << (request.hot_switch_api ? "true" : "false") << "\n";
        }
    }

    // 3. Group CLI / ConfigFile / ConfigDir field intents by table, pruning cross-layer shadowed child fields
    //    so flattening into a single-layer recipe never resurrects suppressed lower-layer fields.
    auto find_recipe_intent = [&](const std::string & qk) -> const FieldProvenance * {
        const auto it = request.field_intents.find(qk);
        if (it == request.field_intents.end() || !is_recipe_source(it->second.source) ||
            it->second.intent_state == ValueIntentState::Unset) {
            return nullptr;
        }
        return &it->second;
    };

    std::set<std::string> shadowed_for_export;
    // Shadow 1: strictly higher direct_io=off or io_engine=pread suppresses lower io_uring_direct_slots.
    if (const auto * sl = find_recipe_intent("pass.io.storage_engine.io_uring_direct_slots")) {
        const auto * dio = find_recipe_intent("pass.io.storage_engine.direct_io");
        const auto * eng = find_recipe_intent("pass.io.storage_engine.io_engine");
        const bool dio_shadow = dio && dio->resolved_literal == "off" &&
                                static_cast<int>(dio->source) > static_cast<int>(sl->source);
        const bool eng_shadow = eng && eng->resolved_literal == "pread" &&
                                static_cast<int>(eng->source) > static_cast<int>(sl->source);
        if (dio_shadow || eng_shadow) {
            shadowed_for_export.insert("pass.io.storage_engine.io_uring_direct_slots");
        }
    }
    // Shadow 2: strictly higher non-auto kv_offload_mode suppresses lower kv.streaming_qsa.*,
    // and non-tiered modes (tier_a/off/b1_hybrid) also suppress lower kv.warm_cache.* and kv.tiered_m3.*.
    if (const auto * km = find_recipe_intent("pass.cap.joint_solver.kv_offload_mode");
        km && km->resolved_literal != "auto") {
        const bool blocks_tiered_kv =
            (km->resolved_literal == "tier_a" || km->resolved_literal == "off" || km->resolved_literal == "b1_hybrid");
        constexpr std::string_view kQsaPrefix = "pass.kv.streaming_qsa.";
        constexpr std::string_view kWarmPrefix = "pass.kv.warm_cache.";
        constexpr std::string_view kTieredPrefix = "pass.kv.tiered_m3.";
        for (const auto & kv : request.field_intents) {
            if (!is_recipe_source(kv.second.source) ||
                static_cast<int>(km->source) <= static_cast<int>(kv.second.source)) {
                continue;
            }
            const bool is_qsa = kv.first.size() > kQsaPrefix.size() &&
                kv.first.compare(0u, kQsaPrefix.size(), kQsaPrefix) == 0;
            const bool is_warm = blocks_tiered_kv && kv.first.size() > kWarmPrefix.size() &&
                kv.first.compare(0u, kWarmPrefix.size(), kWarmPrefix) == 0;
            const bool is_tiered = blocks_tiered_kv && kv.first.size() > kTieredPrefix.size() &&
                kv.first.compare(0u, kTieredPrefix.size(), kTieredPrefix) == 0;
            if (is_qsa || is_warm || is_tiered) {
                shadowed_for_export.insert(kv.first);
            }
        }
    }
    // Shadow 3: strictly higher async_pipeline.overlap=off suppresses lower async_pipeline.h2d.
    if (const auto * ov = find_recipe_intent("pass.moe.async_pipeline.overlap");
        ov && ov->resolved_literal == "off") {
        if (const auto * h2d = find_recipe_intent("pass.moe.async_pipeline.h2d");
            h2d && static_cast<int>(ov->source) > static_cast<int>(h2d->source)) {
            shadowed_for_export.insert("pass.moe.async_pipeline.h2d");
        }
    }
    // Shadow 4: strictly higher -kv.tiered_m3 suppresses lower kv.warm_cache.*.
    if (const auto tit = request.pass_directive_provenance.find(PassId::KvTieredM3);
        tit != request.pass_directive_provenance.end() && !tit->second.is_enable &&
        is_recipe_source(tit->second.source)) {
        constexpr std::string_view kWarmPrefix = "pass.kv.warm_cache.";
        for (const auto & kv : request.field_intents) {
            if (is_recipe_source(kv.second.source) &&
                static_cast<int>(tit->second.source) > static_cast<int>(kv.second.source) &&
                kv.first.size() > kWarmPrefix.size() &&
                kv.first.compare(0u, kWarmPrefix.size(), kWarmPrefix) == 0) {
                shadowed_for_export.insert(kv.first);
            }
        }
    }

    // Unified export sanitizer shared across global [pass.guard.desktop_vram], per-device
    // [pass.guard.desktop_vram.device."<id>"], and [[rule]] [rule.set.guard.desktop_vram]:
    // NEVER export allow_headless_override=true or allow_uma_relax=true, and ALWAYS clamp max_pct > 98.0!
    auto sanitize_desktop_vram_export_kv = [&](const std::string & scope_label,
                                               const std::string & key,
                                               std::string & lit_inout) -> bool {
        if ((key == "allow_headless_override" || key == "allow_uma_relax") && lit_inout == "true") {
            push_warn(out_diags, "<export-recipe.toml>", 0u, 0u, "recipe_export_omitted_policy_grant",
                      "omitted " + scope_label + "." + key +
                      "=true from exported recipe (trusted system policy is required)");
            return false;
        }
        if (key == "max_pct") {
            double pct = 0.0;
            if (parse_f64_classic(lit_inout, pct) && pct > kHardPoolPctCeiling) {
                const std::string prev = lit_inout;
                lit_inout = format_double_clean(kHardPoolPctCeiling);
                push_warn(out_diags, "<export-recipe.toml>", 0u, 0u, "recipe_export_max_pct_clamped",
                          "clamped exported " + scope_label + ".max_pct from " + prev +
                          " to " + lit_inout + " (H_raw ceiling)");
            }
        }
        return true;
    };

    // NEVER export ValueSource::Env, Default, AutoOptLayer, or MetaPresetLayer.
    std::map<std::string, std::map<std::string, FieldProvenance>> grouped;
    for (const auto & kv : request.field_intents) {
        const auto & prov = kv.second;
        if (!is_recipe_source(prov.source)) {
            continue;
        }
        if (prov.intent_state == ValueIntentState::Unset) {
            continue;
        }
        if (shadowed_for_export.count(prov.qualified_key) > 0u) {
            continue;
        }
        std::string tname;
        std::string key;
        split_qualified_key(prov.qualified_key, tname, key);
        if (tname.empty() || key.empty()) {
            continue;
        }
        const PassParamSchema * schema = find_section_param_schema(tname, key);
        if (!schema || schema->internal_only || schema->deprecated_warn_ignore) {
            continue;
        }
        if (tname == "pass.guard.desktop_vram") {
            FieldProvenance adjusted = prov;
            if (!sanitize_desktop_vram_export_kv("desktop_vram", key, adjusted.resolved_literal)) {
                continue;
            }
            if (key == "guard" && adjusted.resolved_literal == "off" &&
                request.desktop_guard_off_via_legacy_entrypoint) {
                push_warn(out_diags, "<export-recipe.toml>", 0u, 0u, "recipe_export_legacy_guard_tightened",
                          "exported legacy desktop_vram.guard=\"off\" without policy grant; "
                          "re-importing this strict TOML recipe requires trusted allow_headless_override=true on active devices");
            }
            grouped[tname][key] = std::move(adjusted);
            continue;
        }
        grouped[tname][key] = prov;
    }

    // Include per-device [pass.guard.desktop_vram.device."<id>"] tables from recipe sources
    // with the exact same anti-laundering, max_pct clamping, and higher-layer global hard-lock shadowing.
    bool global_guard_hard_locked_on = false;
    std::uint64_t global_guard_lock_seq = 0u;
    const auto * gg = find_recipe_intent("pass.guard.desktop_vram.guard");
    const bool gg_explicit_on =
        (gg && gg->intent_state == ValueIntentState::ExplicitValue && gg->resolved_literal == "on");
    const bool gg_explicit_non_on =
        (gg && gg->intent_state != ValueIntentState::Unset && gg->resolved_literal != "on");
    bool plus_guard_recipe_enable = false;
    if (!gg_explicit_non_on &&
        std::find(request.explicit_enable_passes.begin(),
                  request.explicit_enable_passes.end(),
                  PassId::GuardDesktopVram) != request.explicit_enable_passes.end()) {
        const auto pit = request.pass_directive_provenance.find(PassId::GuardDesktopVram);
        if (pit == request.pass_directive_provenance.end() ||
            (pit->second.is_enable && is_recipe_source(pit->second.source))) {
            plus_guard_recipe_enable = true;
        }
    }
    if (gg_explicit_on || plus_guard_recipe_enable) {
        global_guard_hard_locked_on = true;
        if (const auto sit = request.desktop_vram_global_seqs.find("guard");
            sit != request.desktop_vram_global_seqs.end()) {
            global_guard_lock_seq = sit->second;
        }
    }
    bool global_headroom_tier_hard_locked_high = false;
    std::uint64_t global_headroom_tier_lock_seq = 0u;
    if (const auto * ght = find_recipe_intent("pass.guard.desktop_vram.headroom_tier");
        ght && ght->intent_state == ValueIntentState::ExplicitValue && ght->resolved_literal == "high") {
        global_headroom_tier_hard_locked_high = true;
        if (const auto sit = request.desktop_vram_global_seqs.find("headroom_tier");
            sit != request.desktop_vram_global_seqs.end()) {
            global_headroom_tier_lock_seq = sit->second;
        }
    }
    for (const auto & dkv : request.desktop_vram_device_intents) {
        const std::string tname = "pass.guard.desktop_vram.device.\"" + dkv.first + "\"";
        const auto dseq_it = request.desktop_vram_device_seqs.find(dkv.first);
        for (const auto & kv : dkv.second) {
            const auto & key = kv.first;
            const auto & prov = kv.second;
            if (!is_recipe_source(prov.source) || prov.intent_state == ValueIntentState::Unset) {
                continue;
            }
            const PassParamSchema * schema = find_section_param_schema(tname, key);
            if (!schema || schema->internal_only || schema->deprecated_warn_ignore) {
                continue;
            }
            FieldProvenance adjusted = prov;
            if (!sanitize_desktop_vram_export_kv("device." + dkv.first, key, adjusted.resolved_literal)) {
                continue;
            }
            // Shadow lower-layer per-device guard != "on" when a higher-layer global guard="on" hard lock won,
            // so flattening into a single-layer recipe never resurrects an overridden lower-layer guard="off".
            if (key == "guard" && global_guard_hard_locked_on && adjusted.resolved_literal != "on") {
                std::uint64_t dev_g_seq = 0u;
                if (dseq_it != request.desktop_vram_device_seqs.end()) {
                    if (const auto kit = dseq_it->second.find("guard"); kit != dseq_it->second.end()) {
                        dev_g_seq = kit->second;
                    }
                }
                if (global_guard_lock_seq > dev_g_seq) {
                    continue;
                }
            }
            if (key == "headroom_tier" && global_headroom_tier_hard_locked_high &&
                adjusted.resolved_literal != "high") {
                std::uint64_t dev_ht_seq = 0u;
                if (dseq_it != request.desktop_vram_device_seqs.end()) {
                    if (const auto kit = dseq_it->second.find("headroom_tier"); kit != dseq_it->second.end()) {
                        dev_ht_seq = kit->second;
                    }
                }
                if (global_headroom_tier_lock_seq > dev_ht_seq) {
                    continue;
                }
            }
            grouped[tname][key] = std::move(adjusted);
        }
    }

    // Preserve explicit upstream device-placement overrides (ngl, tensor_split, flash_attn) in exported recipes,
    // strictly inspecting real provenance so Env/RuleLoad values are NEVER materialized into recipes,
    // and formatting typed float arrays via format_double_clean() for strict TOML round-trip parity.
    if (!request.explicit_tensor_split.empty()) {
        const auto fi_it = request.field_intents.find("pass.guard.device_placement.tensor_split");
        const bool provenance_allows_export =
            (fi_it == request.field_intents.end()) || is_recipe_source(fi_it->second.source);
        if (provenance_allows_export) {
            auto & dp = grouped["pass.guard.device_placement"];
            const auto existing = dp.find("tensor_split");
            std::string lit;
            for (std::size_t i = 0u; i < request.explicit_tensor_split.size(); ++i) {
                if (i > 0u) lit += ", ";
                lit += format_double_clean(request.explicit_tensor_split[i]);
            }
            if (existing == dp.end()) {
                FieldProvenance fp{};
                fp.qualified_key = "pass.guard.device_placement.tensor_split";
                fp.intent_state = ValueIntentState::ExplicitValue;
                fp.source = (fi_it != request.field_intents.end()) ? fi_it->second.source : ValueSource::Cli;
                fp.resolved_literal = std::move(lit);
                dp["tensor_split"] = std::move(fp);
            } else {
                existing->second.resolved_literal = std::move(lit);
            }
        }
    }
    if (request.explicit_ngl.has_value()) {
        const auto fi_it = request.field_intents.find("pass.guard.device_placement.ngl");
        const bool provenance_allows_export =
            (fi_it == request.field_intents.end()) || is_recipe_source(fi_it->second.source);
        if (provenance_allows_export) {
            auto & dp = grouped["pass.guard.device_placement"];
            const auto existing = dp.find("ngl");
            const std::string lit = std::to_string(*request.explicit_ngl);
            if (existing == dp.end() ||
                (existing->second.source != ValueSource::Cli && existing->second.resolved_literal != lit)) {
                FieldProvenance fp{};
                fp.qualified_key = "pass.guard.device_placement.ngl";
                fp.intent_state = ValueIntentState::ExplicitValue;
                fp.source = (fi_it != request.field_intents.end()) ? fi_it->second.source : ValueSource::Cli;
                fp.resolved_literal = lit;
                dp["ngl"] = std::move(fp);
            }
        }
    }
    if (request.explicit_flash_attn.has_value()) {
        const auto fi_it = request.field_intents.find("pass.guard.device_placement.flash_attn");
        const bool provenance_allows_export =
            (fi_it == request.field_intents.end()) || is_recipe_source(fi_it->second.source);
        if (provenance_allows_export) {
            auto & dp = grouped["pass.guard.device_placement"];
            const auto existing = dp.find("flash_attn");
            if (existing == dp.end() ||
                (existing->second.source != ValueSource::Cli &&
                 existing->second.resolved_literal != *request.explicit_flash_attn)) {
                FieldProvenance fp{};
                fp.qualified_key = "pass.guard.device_placement.flash_attn";
                fp.intent_state = (*request.explicit_flash_attn == "auto")
                    ? ValueIntentState::ExplicitAuto
                    : ValueIntentState::ExplicitValue;
                fp.source = (fi_it != request.field_intents.end()) ? fi_it->second.source : ValueSource::Cli;
                fp.resolved_literal = *request.explicit_flash_attn;
                dp["flash_attn"] = std::move(fp);
            }
        }
    }

    auto emit_param_kv = [&](const std::string & tname, const std::string & key, const std::string & lit) {
        const PassParamSchema * schema = find_section_param_schema(tname, key);
        if (!schema) {
            return;
        }
        oss << key << " = ";
        switch (schema->type) {
            case ParamType::Bool:
                oss << (lit == "true" ? "true" : "false") << "\n";
                break;
            case ParamType::Int64:
                oss << lit << "\n";
                break;
            case ParamType::ByteSize: {
                std::uint64_t b = 0ULL;
                std::string err;
                if (parse_byte_size_strict(lit, b, err)) {
                    oss << b << "\n";
                } else {
                    oss << lit << "\n";
                }
                break;
            }
            case ParamType::Float64: {
                double dv = 0.0;
                if (!parse_f64_classic(lit, dv)) {
                    dv = 0.0;
                }
                oss << format_double_clean(dv) << "\n";
                break;
            }
            case ParamType::TriMode:
                oss << toml_escape_basic_string(lit) << "\n";
                break;
            case ParamType::PathOrTriMode:
                if (lit == "auto" || lit == "auto_pack" || lit == "on" || lit == "off") {
                    oss << toml_escape_basic_string(lit) << "\n";
                } else {
                    oss << toml_format_path_string(lit) << "\n";
                }
                break;
            case ParamType::String:
                if (schema->is_path_string && !lit.empty()) {
                    oss << toml_format_path_string(lit) << "\n";
                } else {
                    oss << toml_escape_basic_string(lit) << "\n";
                }
                break;
            case ParamType::AutoOrInt:
                if (lit == "auto" || lit == "off") {
                    oss << toml_escape_basic_string(lit) << "\n";
                } else {
                    oss << lit << "\n";
                }
                break;
            case ParamType::IntList:
                if (lit == "auto") {
                    oss << "\"auto\"\n";
                } else {
                    oss << "[" << lit << "]\n";
                }
                break;
            case ParamType::FloatList: {
                std::string_view sv = lit;
                if (sv.size() >= 2u && sv.front() == '[' && sv.back() == ']') {
                    sv.remove_prefix(1u);
                    sv.remove_suffix(1u);
                }
                oss << "[";
                if (!sv.empty()) {
                    std::size_t p = 0u;
                    bool first_item = true;
                    while (p <= sv.size()) {
                        const std::size_t c = sv.find(',', p);
                        const std::string_view item = trim_hws(
                            (c == std::string_view::npos) ? sv.substr(p) : sv.substr(p, c - p));
                        if (!item.empty()) {
                            if (!first_item) oss << ", ";
                            first_item = false;
                            double dv = 0.0;
                            if (parse_f64_classic(item, dv)) {
                                oss << format_double_clean(dv);
                            } else {
                                oss << item;
                            }
                        }
                        if (c == std::string_view::npos) break;
                        p = c + 1u;
                    }
                }
                oss << "]\n";
                break;
            }
            case ParamType::StringList: {
                std::string_view sv = lit;
                if (sv.size() >= 2u && sv.front() == '[' && sv.back() == ']') {
                    sv.remove_prefix(1u);
                    sv.remove_suffix(1u);
                }
                oss << "[";
                if (!sv.empty()) {
                    std::size_t p = 0u;
                    bool first_item = true;
                    while (p <= sv.size()) {
                        const std::size_t c = sv.find(',', p);
                        const std::string_view item = (c == std::string_view::npos)
                            ? sv.substr(p)
                            : sv.substr(p, c - p);
                        if (!first_item) oss << ", ";
                        first_item = false;
                        oss << toml_escape_basic_string(trim_hws(item));
                        if (c == std::string_view::npos) break;
                        p = c + 1u;
                    }
                }
                oss << "]\n";
                break;
            }
        }
    };

    auto emit_table = [&](const std::string & tname, const std::map<std::string, FieldProvenance> & kvs) {
        oss << "\n[" << tname << "]\n";
        for (const auto & kv : kvs) {
            emit_param_kv(tname, kv.first, kv.second.resolved_literal);
        }
    };

    // Emit [pass.*] tables first in sorted order, then [obs.telemetry], then [[rule]] blocks.
    for (const auto & grp : grouped) {
        if (grp.first != "obs.telemetry") {
            emit_table(grp.first, grp.second);
        }
    }
    if (const auto obs_it = grouped.find("obs.telemetry"); obs_it != grouped.end()) {
        emit_table(obs_it->first, obs_it->second);
    }

    for (const auto & rule : request.rules) {
        std::map<std::string, std::map<std::string, std::string>> rule_sets;
        for (const auto & sp : rule.set_params) {
            std::string lit = sp.canonical_literal;
            if (sp.pass_id == PassId::GuardDesktopVram || sp.pass_name == "guard.desktop_vram") {
                if (!sanitize_desktop_vram_export_kv("rule." + rule.name + ".guard.desktop_vram", sp.key, lit)) {
                    continue;
                }
            }
            rule_sets[sp.pass_name][sp.key] = std::move(lit);
        }
        if (rule.enable_passes.empty() && rule.disable_passes.empty() && rule_sets.empty()) {
            push_warn(out_diags, "<export-recipe.toml>", 0u, 0u, "recipe_export_omitted_empty_rule",
                      "omitted rule '" + rule.name + "' from exported recipe because no exportable actions remained after policy sanitization");
            continue;
        }
        oss << "\n[[rule]]\n";
        oss << "name = " << toml_escape_basic_string(rule.name) << "\n";
        oss << "stage = " << toml_escape_basic_string(rule_stage_name(rule.stage)) << "\n";
        oss << "when = " << toml_escape_basic_string(rule.when_expr) << "\n";
        if (rule.cooldown_steps > 0) {
            oss << "cooldown_steps = " << rule.cooldown_steps << "\n";
        }
        if (rule.hold_ms > 0) {
            oss << "hold_ms = " << rule.hold_ms << "\n";
        }
        if (!rule.enable_passes.empty()) {
            oss << "enable = [";
            for (std::size_t i = 0u; i < rule.enable_passes.size(); ++i) {
                if (i > 0u) oss << ", ";
                oss << toml_escape_basic_string(pass_id_name(rule.enable_passes[i]));
            }
            oss << "]\n";
        }
        if (!rule.disable_passes.empty()) {
            oss << "disable = [";
            for (std::size_t i = 0u; i < rule.disable_passes.size(); ++i) {
                if (i > 0u) oss << ", ";
                oss << toml_escape_basic_string(pass_id_name(rule.disable_passes[i]));
            }
            oss << "]\n";
        }
        for (const auto & skv : rule_sets) {
            oss << "\n[rule.set." << skv.first << "]\n";
            const std::string pass_tbl = "pass." + skv.first;
            for (const auto & pkv : skv.second) {
                emit_param_kv(pass_tbl, pkv.first, pkv.second);
            }
        }
    }

    const std::string rendered = oss.str();
    if (rendered.size() > kMaxConfigFileBytes) {
        push_err(out_diags, "<export-recipe.toml>", 0u, 0u, "config_limit_exceeded",
                 "exported recipe size (" + std::to_string(rendered.size()) +
                 " bytes) exceeds maximum limit of " + std::to_string(kMaxConfigFileBytes) + " bytes");
        return false;
    }
    out_toml = rendered;
    return true;
}

std::string export_plan_audit_json(const RequestedConfig & request,
                                   const ExecutionFacts & facts,
                                   const CandidatePlan * candidate,
                                   const ExecutionPlan * published,
                                   bool dry_run) {
    std::ostringstream os;
    os.imbue(std::locale::classic());
    const bool is_pending = dry_run || (published == nullptr);
    const std::vector<AllocViewTag> & pool_views =
        (!is_pending && published != nullptr &&
         (published->has_actual_usage_report || !published->actual_alloc_views.empty()))
            ? published->actual_alloc_views
            : facts.alloc_views;
    const auto pool_summary = account_alloc_views_by_pool(pool_views);

    os << "{"
       << "\"schema_version\":1"
       << ",\"solver_version\":\"0.7.1\""
       << ",\"entrypoint\":" << json_escape(entrypoint_kind_name(facts.workload.entrypoint))
       << ",\"dry_run\":" << (dry_run ? "true" : "false")
       << ",\"verification_state\":"
       << json_escape(is_pending ? "pending_post_load_verification" : "verified_post_load");

    // Compile-time ExtCaps and binary build identity (public-sync-safe naming)
    const auto & ec = facts.topology.ext_caps;
    const BinaryBuildIdentity bid = (!is_pending && published != nullptr && !published->build_identity.ext_profile.empty())
        ? published->build_identity
        : sample_binary_build_identity();
    os << ",\"build_identity\":{"
       << "\"engine_commit\":" << json_escape(bid.engine_commit)
       << ",\"engine_tree\":" << json_escape(bid.engine_tree)
       << ",\"adapter_patch_sha256\":" << json_escape(bid.adapter_patch_sha256)
       << ",\"build_target\":" << json_escape(bid.build_target)
       << ",\"ext_request\":" << json_escape(bid.ext_request)
       << ",\"ext_default_table_version\":" << json_escape(bid.ext_default_table_version)
       << ",\"ext_profile\":" << json_escape(bid.ext_profile)
       << "}";
    os << ",\"ext_caps\":{"
       << "\"any_enabled\":" << (ec.any_enabled() ? "true" : "false")
       << ",\"common_sched\":" << (ec.common_sched ? "true" : "false")
       << ",\"hip_async_h2d\":" << (ec.hip_async_h2d ? "true" : "false")
       << ",\"cuda_async_h2d\":" << (ec.cuda_async_h2d ? "true" : "false")
       << ",\"vulkan_async_h2d\":" << (ec.vulkan_async_h2d ? "true" : "false")
       << ",\"vulkan_adreno_q4k\":" << (ec.vulkan_adreno_q4k ? "true" : "false")
       << ",\"vulkan_fused_ops\":" << (ec.vulkan_fused_ops ? "true" : "false")
       << ",\"vulkan_kv_quant_warm\":" << (ec.vulkan_kv_quant_warm ? "true" : "false")
       << ",\"vulkan_mmid_small_batch\":" << (ec.vulkan_mmid_small_batch ? "true" : "false")
       << ",\"hip_kv_quant_warm\":" << (ec.hip_kv_quant_warm ? "true" : "false")
       << ",\"cuda_kv_quant_warm\":" << (ec.cuda_kv_quant_warm ? "true" : "false")
       << ",\"hip_fattn_kv_rows\":" << (ec.hip_fattn_kv_rows ? "true" : "false")
       << ",\"hip_fattn_bias_scan_mask\":" << (ec.hip_fattn_bias_scan_mask ? "true" : "false")
       << ",\"hip_rdna3_mmvq\":" << (ec.hip_rdna3_mmvq ? "true" : "false")
       << ",\"metal_top_k_rows\":" << (ec.metal_top_k_rows ? "true" : "false")
       << ",\"abi_versions\":{"
       << "\"common_sched\":" << static_cast<unsigned>(ec.common_sched_abi)
       << ",\"hip_async_h2d\":" << static_cast<unsigned>(ec.hip_async_h2d_abi)
       << ",\"cuda_async_h2d\":" << static_cast<unsigned>(ec.cuda_async_h2d_abi)
       << ",\"vulkan_async_h2d\":" << static_cast<unsigned>(ec.vulkan_async_h2d_abi)
       << ",\"vulkan_adreno_q4k\":" << static_cast<unsigned>(ec.vulkan_adreno_q4k_abi)
       << ",\"vulkan_fused_ops\":" << static_cast<unsigned>(ec.vulkan_fused_ops_abi)
       << ",\"vulkan_kv_quant_warm\":" << static_cast<unsigned>(ec.vulkan_kv_quant_warm_abi)
       << ",\"vulkan_mmid_small_batch\":" << static_cast<unsigned>(ec.vulkan_mmid_small_batch_abi)
       << ",\"hip_kv_quant_warm\":" << static_cast<unsigned>(ec.hip_kv_quant_warm_abi)
       << ",\"cuda_kv_quant_warm\":" << static_cast<unsigned>(ec.cuda_kv_quant_warm_abi)
       << ",\"hip_fattn_kv_rows\":" << static_cast<unsigned>(ec.hip_fattn_kv_rows_abi)
       << ",\"hip_fattn_bias_scan_mask\":" << static_cast<unsigned>(ec.hip_fattn_bias_scan_mask_abi)
       << ",\"hip_rdna3_mmvq\":" << static_cast<unsigned>(ec.hip_rdna3_mmvq_abi)
       << ",\"metal_top_k_rows\":" << static_cast<unsigned>(ec.metal_top_k_rows_abi)
       << "}"
       << ",\"abi_min_required\":{"
       << "\"common_sched\":1"
       << ",\"hip_async_h2d\":2"
       << ",\"hip_async_h2d_event_timing\":3"
       << ",\"cuda_async_h2d\":2"
       << ",\"cuda_async_h2d_event_timing\":3"
       << ",\"vulkan_async_h2d\":2"
       << ",\"vulkan_adreno_q4k\":2"
       << ",\"vulkan_fused_ops\":2"
       << ",\"vulkan_kv_quant_warm\":1"
       << ",\"vulkan_mmid_small_batch\":2"
       << ",\"hip_kv_quant_warm\":2"
       << ",\"cuda_kv_quant_warm\":2"
       << ",\"hip_fattn_kv_rows\":1"
       << ",\"hip_fattn_bias_scan_mask\":1"
       << ",\"hip_rdna3_mmvq\":2"
       << ",\"metal_top_k_rows\":1"
       << "}"
       << "}";

    // Topology & devices
    os << ",\"topology\":{"
       << "\"physical_topology\":" << json_escape(physical_topology_name(facts.topology.physical_topology))
       << ",\"backend\":" << json_escape(backend_kind_name(facts.topology.backend))
       << ",\"is_multi_gpu\":" << (facts.topology.is_multi_gpu ? "true" : "false")
       << ",\"ppr_experts_enabled\":" << (facts.topology.ppr_experts_enabled ? "true" : "false")
       << ",\"host_mem_pool_id\":" << facts.topology.host_mem_pool_id
       << ",\"devices\":[";
    std::vector<DeviceFacts> sorted_devs = facts.topology.devices;
    std::sort(sorted_devs.begin(), sorted_devs.end(), [](const DeviceFacts & a, const DeviceFacts & b) {
        return a.device_idx < b.device_idx;
    });
    for (std::size_t i = 0u; i < sorted_devs.size(); ++i) {
        if (i > 0u) os << ",";
        const auto & d = sorted_devs[i];
        os << "{\"device_idx\":" << d.device_idx
           << ",\"stable_device_id\":" << json_escape(d.stable_device_id)
           << ",\"mem_pool_id\":" << d.mem_pool_id
           << ",\"vram_total_bytes\":" << d.vram_total_bytes
           << ",\"vram_free_bytes\":" << d.vram_free_bytes
           << ",\"device_vram_cap_bytes\":" << d.device_vram_cap_bytes
           << ",\"os_api_avail_cap_bytes\":"
           << (d.os_api_avail_cap_bytes.has_value() ? std::to_string(*d.os_api_avail_cap_bytes) : std::string("null"))
           << ",\"is_unified_memory\":" << (d.is_unified_memory ? "true" : "false")
           << ",\"is_display_active_or_unknown\":" << (d.is_display_active_or_unknown ? "true" : "false")
           << ",\"display_state\":" << json_escape(display_probe_state_name(effective_device_display_state(d)))
           << ",\"has_display_output_evidence\":" << (d.has_display_output_evidence ? "true" : "false")
           << ",\"has_render_activity_evidence\":" << (d.has_render_activity_evidence ? "true" : "false")
           << ",\"probe_timestamp_ns\":" << d.probe_timestamp_ns
           << ",\"probe_reason\":" << json_escape(d.probe_reason)
           << ",\"is_adreno\":" << (d.is_adreno ? "true" : "false")
           << ",\"is_apple_silicon\":" << (d.is_apple_silicon ? "true" : "false")
           << ",\"is_android_mobile\":" << (d.is_android_mobile ? "true" : "false")
           << ",\"has_metal_direct_shared\":" << (d.has_metal_direct_shared ? "true" : "false");
        if (!is_pending) {
            os << ",\"sample_epoch\":" << d.sample_epoch;
        }
        os << "}";
    }
    os << "]}";

    // Host environment & cgroup v2 memory accounting
    os << ",\"host_env\":{"
       << "\"host_ram_total_bytes\":" << facts.host.host_ram_total_bytes
       << ",\"host_ram_avail_bytes\":" << facts.host.host_ram_avail_bytes
       << ",\"cgroup_v2_limit_active\":" << (facts.host.cgroup_v2_limit_active ? "true" : "false")
       << ",\"cgroup_v2_mem_current_bytes\":" << facts.host.cgroup_v2_mem_current_bytes
       << ",\"cgroup_v2_avail_bytes\":" << facts.host.cgroup_v2_avail_bytes
       << ",\"desktop_reserve_active\":" << (facts.host.desktop_reserve_active ? "true" : "false")
       << "}";

    // Model identity & weight accounting (traceable in both dry-run and verified post-load)
    os << ",\"model\":{"
       << "\"path\":" << json_escape(facts.model_path)
       << ",\"arch\":" << json_escape(facts.gguf_arch_tag)
       << ",\"is_moe\":" << (facts.model.is_moe ? "true" : "false")
       << ",\"attn_topology\":" << json_escape(attn_topology_name(facts.model.attn_topology))
       << ",\"n_layer_logical\":" << facts.model.n_layer_logical
       << ",\"n_layer_physical\":" << facts.model.n_layer_physical
       << ",\"n_physical_moe_layers\":" << facts.model.n_physical_moe_layers
       << ",\"nextn_weight_bytes\":" << facts.model.nextn_weight_bytes
       << ",\"estimated_draft_kv_bytes\":" << facts.model.estimated_draft_kv_bytes
       << ",\"recurrent_rollback_caps\":{"
       << "\"has_recurrent_layers\":" << (facts.model.recurrent_rollback_caps.has_recurrent_layers ? "true" : "false")
       << ",\"supports_snapshot_rollback\":" << (facts.model.recurrent_rollback_caps.supports_snapshot_rollback ? "true" : "false")
       << ",\"supports_replay_rollback\":" << (facts.model.recurrent_rollback_caps.supports_replay_rollback ? "true" : "false")
       << ",\"supports_full_checkpoint\":" << (facts.model.recurrent_rollback_caps.supports_full_checkpoint ? "true" : "false")
       << ",\"max_reject_depth\":" << facts.model.recurrent_rollback_caps.max_reject_depth
       << ",\"supports_cross_ubatch_rollback\":" << (facts.model.recurrent_rollback_caps.supports_cross_ubatch_rollback ? "true" : "false")
       << ",\"neighbor_slot_isolated\":" << (facts.model.recurrent_rollback_caps.neighbor_slot_isolated ? "true" : "false")
       << "}"
       << ",\"n_layer_kv_full\":" << facts.model.n_layer_kv_full
       << ",\"n_layer_kv_swa\":" << facts.model.n_layer_kv_swa
       << ",\"n_layer_recurrent\":" << facts.model.n_layer_recurrent
       << ",\"n_layer_trunk\":" << facts.model.n_layer_trunk
       << ",\"n_layer_trunk_full_attn\":" << facts.model.n_layer_trunk_full_attn
       << ",\"n_layer_trunk_qsa\":" << facts.model.n_layer_trunk_qsa
       << ",\"n_layer_trunk_swa\":" << facts.model.n_layer_trunk_swa
       << ",\"n_layer_trunk_recurrent\":" << facts.model.n_layer_trunk_recurrent
       << ",\"n_layer_nextn_draft\":" << facts.model.n_layer_nextn_draft
       << ",\"n_ple_layers\":" << facts.model.n_ple_layers
       << ",\"ple_ngram_size\":" << facts.model.ple_ngram_size
       << ",\"n_hyper_connections\":" << facts.model.n_hyper_connections
       << ",\"swa_window\":" << facts.model.swa_window
       << ",\"qsa_compress_ratio\":" << facts.model.qsa_compress_ratio
       << ",\"has_native_sparse_qsa\":" << (facts.model.has_native_sparse_qsa ? "true" : "false")
       << ",\"has_valid_qsa_indexer\":" << (facts.model.has_valid_qsa_indexer ? "true" : "false")
       << ",\"has_kv_rows_native\":" << (facts.model.has_kv_rows_native ? "true" : "false")
       << ",\"indexer_head_count\":" << facts.model.indexer_head_count
       << ",\"indexer_head_dim\":" << facts.model.indexer_head_dim
       << ",\"indexer_top_k\":" << facts.model.indexer_top_k
       << ",\"indexer_kpool_row\":" << facts.model.indexer_kpool_row
       << ",\"has_engram_or_ngram_table\":" << (facts.model.has_engram_or_ngram_table ? "true" : "false")
       << ",\"has_k_only_kv_layout\":" << (facts.model.has_k_only_kv_layout ? "true" : "false")
       << ",\"has_corrupt_kv_shape\":" << (facts.model.has_corrupt_kv_shape ? "true" : "false")
       << ",\"kv_full_layers_certainty\":" << json_escape(count_certainty_name(facts.model.kv_full_layers_certainty))
       << ",\"swa_layers_certainty\":" << json_escape(count_certainty_name(facts.model.swa_layers_certainty))
       << ",\"recurrent_layers_certainty\":" << json_escape(count_certainty_name(facts.model.recurrent_layers_certainty))
       << ",\"ple_static_table_bytes\":" << facts.model.ple_static_table_bytes
       << ",\"estimated_recurrent_state_bytes\":" << facts.model.estimated_recurrent_state_bytes
       << ",\"estimated_swa_kv_bytes\":" << facts.model.estimated_swa_kv_bytes
       << ",\"estimated_ple_history_bytes\":" << facts.model.estimated_ple_history_bytes
       << ",\"estimated_replay_scratch_bytes\":" << facts.model.estimated_replay_scratch_bytes
       << ",\"estimated_indexer_kv_bytes\":" << facts.model.estimated_indexer_kv_bytes
       << ",\"estimated_draft_indexer_kv_bytes\":" << facts.model.estimated_draft_indexer_kv_bytes
       << ",\"layer_resources_count\":" << facts.model.layer_resources.size()
       << ",\"layer_resources\":[";
    for (std::size_t i = 0u; i < facts.model.layer_resources.size(); ++i) {
        if (i > 0u) os << ",";
        const auto & lr = facts.model.layer_resources[i];
        os << "{\"logical_slot_idx\":" << lr.logical_slot_idx
           << ",\"physical_block_idx\":" << lr.physical_block_idx
           << ",\"kv_source_layer\":" << lr.kv_source_layer
           << ",\"role\":" << json_escape(layer_role_name(lr.role))
           << ",\"is_nextn_draft\":" << (lr.role == LayerRole::NextNDraft ? "true" : "false")
           << ",\"head_count_kv\":" << lr.head_count_kv
           << ",\"key_dim\":" << lr.key_dim
           << ",\"val_dim\":" << lr.val_dim
           << ",\"has_indexer_cache\":" << (lr.has_indexer_cache ? "true" : "false")
           << ",\"indexer_row_elems\":" << lr.indexer_row_elems
           << "}";
    }
    os << "]"
       << ",\"n_expert\":" << facts.model.n_expert
       << ",\"n_expert_used\":" << facts.model.n_expert_used
       << ",\"total_expert_bytes\":" << facts.model.total_expert_bytes
       << ",\"total_non_expert_bytes\":" << facts.model.total_non_expert_bytes
       << ",\"total_weight_bytes\":" << (facts.model.total_expert_bytes + facts.model.total_non_expert_bytes)
       << ",\"estimated_kv_bytes\":" << facts.estimated_kv_bytes
       << ",\"compute_workspace_bytes\":" << facts.compute_workspace_bytes
       << "}";

    // Physical pool accounting
    os << ",\"pool_accounting\":{"
       << "\"total_unique_physical_bytes\":" << pool_summary.total_unique_physical_bytes
       << ",\"total_gross_view_bytes\":" << pool_summary.total_gross_view_bytes
       << ",\"per_pool\":[";
    for (std::size_t i = 0u; i < pool_summary.per_pool.size(); ++i) {
        if (i > 0u) os << ",";
        const auto & p = pool_summary.per_pool[i];
        os << "{\"mem_pool_id\":" << p.mem_pool_id
           << ",\"unique_physical_bytes\":" << p.unique_physical_bytes
           << ",\"gross_view_bytes\":" << p.gross_view_bytes
           << ",\"shared_view_count\":" << p.shared_view_count
           << ",\"model_root_physical_bytes\":" << p.model_root_physical_bytes
           << ",\"context_root_physical_bytes\":" << p.context_root_physical_bytes
           << ",\"unspecified_root_physical_bytes\":" << p.unspecified_root_physical_bytes << "}";
    }
    os << "],\"views\":[";
    std::vector<AllocViewTag> sorted_views = pool_views;
    std::sort(sorted_views.begin(), sorted_views.end(), [](const AllocViewTag & a, const AllocViewTag & b) {
        if (a.mem_pool_id != b.mem_pool_id) return a.mem_pool_id < b.mem_pool_id;
        if (a.alloc_id != b.alloc_id) return a.alloc_id < b.alloc_id;
        if (a.view_offset_bytes != b.view_offset_bytes) return a.view_offset_bytes < b.view_offset_bytes;
        if (a.view_size_bytes != b.view_size_bytes) return a.view_size_bytes < b.view_size_bytes;
        return a.owner_subquota < b.owner_subquota;
    });
    for (std::size_t i = 0u; i < sorted_views.size(); ++i) {
        if (i > 0u) os << ",";
        const auto & v = sorted_views[i];
        os << "{\"alloc_id\":" << v.alloc_id
           << ",\"mem_pool_id\":" << v.mem_pool_id
           << ",\"offset_bytes\":" << v.view_offset_bytes
           << ",\"size_bytes\":" << v.view_size_bytes
           << ",\"alloc_real_size_bytes\":" << v.alloc_real_size_bytes
           << ",\"reflected_in_baseline\":" << (v.reflected_in_baseline ? "true" : "false")
           << ",\"owner_subquota\":" << json_escape(v.owner_subquota)
           << ",\"resource_role\":" << json_escape(alloc_resource_role_name(v.resource_role))
           << ",\"resource_kind\":" << json_escape(alloc_resource_kind_name(v.resource_kind))
           << ",\"root_scope\":" << json_escape(alloc_root_scope_name(v.root_scope))
           << ",\"accounting_kind\":" << json_escape(alloc_accounting_kind_name(v.accounting_kind))
           << ",\"root_generation\":" << v.root_generation
           << ",\"root_owner_id\":" << v.root_owner_id
           << ",\"owner_device_idx\":" << v.owner_device_idx
           << ",\"owner_stable_device_id\":" << json_escape(v.owner_stable_device_id) << "}";
    }
    os << "]}";

    // Plan summary
    const PolicyEnvClass env_cls = published
        ? published->derived_env_class
        : (candidate ? candidate->derived_env_class : PolicyEnvClass::CpuFallback);
    const std::uint32_t paged = published
        ? published->paged_layers
        : (candidate ? candidate->paged_layers : 0u);
    auto derive_precision_tier = [&]() noexcept -> PrecisionTier {
        if (published) return published->precision_tier;
        if (candidate) return candidate->precision_tier;
        if (request.meta_preset_base == "exact" || request.strict_exact) return PrecisionTier::Exact;
        if (request.meta_preset_base == "throughput") return PrecisionTier::Throughput;
        return PrecisionTier::Balanced;
    };
    const PrecisionTier ptier = derive_precision_tier();
    static const std::vector<PerDevicePlanSlice> kEmptySlices;
    static const std::vector<std::uint8_t> kEmptyLayerTiers;
    static const std::vector<KvB3ColdDtype> kEmptyLayerColdDtypes;
    static const std::vector<PassAuditRecord> kEmptyAudits;
    static const std::vector<FieldProvenance> kEmptyProvs;
    static const std::vector<std::string> kEmptyRetries;

    const auto & slices = published
        ? published->per_device_slices
        : (candidate ? candidate->per_device_slices : kEmptySlices);
    const auto & layer_tiers = published
        ? published->per_layer_kv_tier
        : (candidate ? candidate->per_layer_kv_tier : kEmptyLayerTiers);
    const auto & layer_cold_dtypes = published
        ? published->per_layer_cold_dtype
        : (candidate ? candidate->per_layer_cold_dtype : kEmptyLayerColdDtypes);
    const auto & audits = published
        ? published->pass_audit
        : (candidate ? candidate->pass_audit : kEmptyAudits);
    const auto & provs = published
        ? published->field_provenance
        : (candidate ? candidate->field_provenance : kEmptyProvs);
    const auto & retries = published ? published->retry_history : kEmptyRetries;
    const auto & chain_ids = published
        ? published->spec_fallback_chain_ids
        : (candidate ? candidate->spec_fallback_chain_ids : kEmptyRetries);

    os << ",\"derived_env_class\":" << json_escape(policy_env_class_name(env_cls))
       << ",\"precision_tier\":" << json_escape(precision_tier_name(ptier))
       << ",\"entry_mode\":" << json_escape(entry_mode_name(request.entry_mode))
       << ",\"plan_base_intent\":" << json_escape(plan_base_intent_name(request.plan_base_intent))
       << ",\"strict_exact\":" << (request.strict_exact ? "true" : "false")
       << ",\"hot_switch_api\":" << (request.hot_switch_api ? "true" : "false")
       << ",\"paged_layers\":" << paged;
    if (published || candidate) {
        const std::string & spec_kind = published ? published->chosen_spec_kind : candidate->chosen_spec_kind;
        const DraftSourceKind draft_src = published ? published->chosen_draft_source : candidate->chosen_draft_source;
        const std::string & draft_path = published ? published->chosen_draft_model_path : candidate->chosen_draft_model_path;
        const bool yield_ok = published ? published->spec_yield_allowed : candidate->spec_yield_allowed;
        const bool joint_invoked = published ? published->joint_solver_invoked : candidate->joint_solver_invoked;
        const std::uint64_t ws_upper =
            published ? published->graph_workspace_upper_bytes : candidate->graph_workspace_upper_bytes;
        const std::uint64_t host_res =
            published ? published->host_budget_reserved_bytes : candidate->host_budget_reserved_bytes;
        const std::uint64_t kv_cold_pool =
            published ? published->kv_cold_pool_bytes : candidate->kv_cold_pool_bytes;
        const std::uint64_t exp_hs_budget =
            published ? published->expert_hs_budget_bytes : candidate->expert_hs_budget_bytes;
        const std::uint32_t warm_pg =
            published ? published->warm_pages : candidate->warm_pages;
        const bool warm_l1 =
            published ? published->warm_lag1 : candidate->warm_lag1;
        const KvB3WarmDtype warm_dt =
            published ? published->warm_dtype : candidate->warm_dtype;
        const bool elastic_ok =
            published ? published->elastic_kv_eligible : candidate->elastic_kv_eligible;
        const std::uint32_t eff_ub =
            published ? published->effective_max_ubatch : candidate->effective_max_ubatch;
        const std::uint32_t att_id =
            published ? published->published_attempt_id : candidate->attempt_id;
        const std::string & cand_id =
            published ? published->published_candidate_id : candidate->candidate_id;
        const std::string & exec_dedup_key =
            published ? published->execution_dedup_key : candidate->execution_dedup_key;
        const std::int32_t draft_dev_idx =
            published ? published->chosen_draft_device_idx : candidate->chosen_draft_device_idx;
        const std::string & draft_id_key =
            published ? published->chosen_draft_identity_key : candidate->chosen_draft_identity_key;
        const std::string & kv_path =
            published ? published->planned_kv_path : candidate->planned_kv_path;
        auto draft_src_name = [](DraftSourceKind k) noexcept -> const char * {
            switch (k) {
                case DraftSourceKind::None:                   return "none";
                case DraftSourceKind::ExplicitExternalPath:   return "explicit_external_path";
                case DraftSourceKind::BuiltinMtp:             return "builtin_mtp";
                case DraftSourceKind::AutoDiscoveredExternal: return "auto_discovered_external";
                case DraftSourceKind::ZeroCostNgram:          return "zero_cost_ngram";
            }
            return "unknown";
        };
        os << ",\"attempt_id\":" << att_id
           << ",\"candidate_id\":" << json_escape(cand_id)
           << ",\"execution_dedup_key\":" << json_escape(exec_dedup_key)
           << ",\"planned_kv_path\":" << json_escape(kv_path)
           << ",\"joint_solver_invoked\":" << (joint_invoked ? "true" : "false")
           << ",\"chosen_spec_kind\":" << json_escape(spec_kind)
           << ",\"chosen_draft_source\":" << json_escape(draft_src_name(draft_src))
           << ",\"chosen_draft_model_path\":" << json_escape(draft_path)
           << ",\"chosen_draft_device_idx\":" << draft_dev_idx
           << ",\"chosen_draft_identity_key\":" << json_escape(draft_id_key)
           << ",\"spec_yield_allowed\":" << (yield_ok ? "true" : "false")
           << ",\"graph_workspace_upper_bytes\":" << ws_upper
           << ",\"host_budget_reserved_bytes\":" << host_res
           << ",\"kv_cold_pool_bytes\":" << kv_cold_pool
           << ",\"expert_hs_budget_bytes\":" << exp_hs_budget
           << ",\"warm_pages\":" << warm_pg
           << ",\"warm_lag1\":" << (warm_l1 ? "true" : "false")
           << ",\"warm_dtype\":" << json_escape(kv_b3_warm_dtype_name(warm_dt))
           << ",\"elastic_kv_eligible\":" << (elastic_ok ? "true" : "false")
           << ",\"effective_max_ubatch\":" << eff_ub;
        {
            const std::string & sel_origin = published ? published->selection_origin : candidate->selection_origin;
            const std::string & ep_id = published ? published->entry_pass_id : candidate->entry_pass_id;
            const auto & lscope = published ? published->locked_scope : candidate->locked_scope;
            const bool fb_occ = published ? published->fallback_occurred : candidate->fallback_occurred;
            const auto & ch_items = published ? published->changed_items : candidate->changed_items;
            const std::string & sel_reason = published ? published->selection_reason : candidate->selection_reason;
            const std::string & spec_strat = published ? published->planned_spec_strategy : candidate->planned_spec_strategy;
            const std::string & paging_m = published ? published->planned_paging_mode : candidate->planned_paging_mode;
            const std::string & cold_m = published ? published->planned_cold_cpu_mode : candidate->planned_cold_cpu_mode;
            const std::string & ah2d_m = published ? published->planned_async_h2d_mode : candidate->planned_async_h2d_mode;
            const std::string & db_m = published ? published->planned_async_dual_branch_mode : candidate->planned_async_dual_branch_mode;
            const std::string & hs_bkt = published ? published->planned_hs_quota_bucket : candidate->planned_hs_quota_bucket;
            const std::string & hs_w = published ? published->planned_hs_warmer_mode : candidate->planned_hs_warmer_mode;
            const std::string & dev_hash = published ? published->planned_device_placement_hash : candidate->planned_device_placement_hash;
            const std::string & kv_prec = published ? published->planned_kv_weight_precision : candidate->planned_kv_weight_precision;
            const std::uint64_t mtp_vram = published ? published->estimated_builtin_mtp_vram_bytes : candidate->estimated_builtin_mtp_vram_bytes;
            const std::uint64_t ple_host = published ? published->ple_host_reserved_bytes : candidate->ple_host_reserved_bytes;
            const bool ple_preempt = published ? published->ple_preempted_hs : candidate->ple_preempted_hs;
            const std::uint32_t rec_max_d = published ? published->planned_recurrent_max_draft : candidate->planned_recurrent_max_draft;
            const bool rec_replay = published ? published->planned_recurrent_requires_replay : candidate->planned_recurrent_requires_replay;

            os << ",\"selection_origin\":" << json_escape(sel_origin)
               << ",\"entry_pass_id\":" << json_escape(ep_id.empty() ? (request.entry_pass.empty() ? "entry.auto" : request.entry_pass) : ep_id)
               << ",\"locked_scope\":[";
            for (std::size_t li = 0u; li < lscope.size(); ++li) {
                if (li > 0u) os << ",";
                os << json_escape(lscope[li]);
            }
            os << "]"
               << ",\"fallback_occurred\":" << (fb_occ ? "true" : "false")
               << ",\"changed_items\":[";
            for (std::size_t ci = 0u; ci < ch_items.size(); ++ci) {
                if (ci > 0u) os << ",";
                os << json_escape(ch_items[ci]);
            }
            os << "]"
               << ",\"selection_reason\":" << json_escape(sel_reason)
               << ",\"planned_spec_strategy\":" << json_escape(spec_strat)
               << ",\"planned_paging_mode\":" << json_escape(paging_m)
               << ",\"planned_cold_cpu_mode\":" << json_escape(cold_m)
               << ",\"planned_async_h2d_mode\":" << json_escape(ah2d_m)
               << ",\"planned_async_dual_branch_mode\":" << json_escape(db_m)
               << ",\"planned_hs_quota_bucket\":" << json_escape(hs_bkt)
               << ",\"planned_hs_warmer_mode\":" << json_escape(hs_w)
               << ",\"planned_device_placement_hash\":" << json_escape(dev_hash)
               << ",\"planned_kv_weight_precision\":" << json_escape(kv_prec)
               << ",\"estimated_builtin_mtp_vram_bytes\":" << mtp_vram
               << ",\"ple_host_reserved_bytes\":" << ple_host
               << ",\"ple_preempted_hs\":" << (ple_preempt ? "true" : "false")
               << ",\"planned_recurrent_max_draft\":" << rec_max_d
               << ",\"planned_recurrent_requires_replay\":" << (rec_replay ? "true" : "false");
        }
        if (candidate != nullptr) {
            os << ",\"planned_streaming_cs_tokens\":" << candidate->planned_streaming_cs_tokens
               << ",\"planned_streaming_granularity\":" << json_escape(candidate->planned_streaming_granularity)
               << ",\"planned_streaming_fits_in_cs_bypass\":" << (candidate->planned_streaming_fits_in_cs_bypass ? "true" : "false")
               << ",\"planned_n_seq_eff\":" << candidate->planned_n_seq_eff
               << ",\"planned_flash_attn_active\":" << (candidate->planned_flash_attn_active ? "true" : "false");
        }
        if (!is_pending && published != nullptr) {
            os << ",\"session_id\":" << published->session_id
               << ",\"model_load_epoch\":" << published->model_load_epoch
               << ",\"policy_version\":" << published->policy_version
               << ",\"actual_graph_workspace_bytes\":" << published->actual_graph_workspace_bytes
               << ",\"actual_host_quota_bytes\":" << published->actual_host_quota_bytes
               << ",\"reservation_ids\":[";
            for (std::size_t ri = 0u; ri < published->reservation_ids.size(); ++ri) {
                if (ri > 0u) os << ",";
                os << published->reservation_ids[ri];
            }
            os << "]"
               << ",\"actual_binding\":{"
               << "\"has_actual_binding_evidence\":" << (published->has_actual_binding_evidence ? "true" : "false")
               << ",\"actual_kv_path\":" << json_escape(published->actual_kv_path)
               << ",\"actual_streaming_cs_tokens\":" << published->actual_streaming_cs_tokens
               << ",\"actual_streaming_granularity\":" << json_escape(published->actual_streaming_granularity)
               << ",\"actual_n_seq_eff\":" << published->actual_n_seq_eff
               << ",\"actual_flash_attn_active\":" << (published->actual_flash_attn_active ? "true" : "false")
               << ",\"actual_trunk_model_verified\":" << (published->actual_trunk_model_verified ? "true" : "false")
               << ",\"actual_trunk_model_identity\":" << json_escape(published->actual_trunk_model_identity)
               << ",\"actual_draft_bound\":" << (published->actual_draft_bound ? "true" : "false")
               << ",\"runtime_draft_paused_by_gate\":" << (published->runtime_draft_paused_by_gate ? "true" : "false")
               << ",\"draft_views_append_attempted\":" << (published->draft_views_append_attempted ? "true" : "false")
               << ",\"draft_views_appended_ok\":" << (published->draft_views_appended_ok ? "true" : "false")
               << ",\"alloc_roots_complete\":" << (published->alloc_roots_complete ? "true" : "false")
               << ",\"context_reused\":" << (published->context_reused ? "true" : "false")
               << ",\"reused_from_attempt_id\":" << published->reused_from_attempt_id
               << ",\"reuse_kind\":" << json_escape(receipt_reuse_kind_name(published->reuse_kind))
               << ",\"model_reuse_compat_verified\":" << (published->model_reuse_compat_verified ? "true" : "false")
               << ",\"actual_n_ctx_total\":" << published->actual_n_ctx_total
               << ",\"actual_n_ctx_seq\":" << published->actual_n_ctx_seq
               << ",\"actual_n_stream\":" << published->actual_n_stream
               << ",\"actual_fits_in_cs\":" << (published->actual_fits_in_cs ? "true" : "false")
               << ",\"actual_aligned_cs_tokens\":" << published->actual_aligned_cs_tokens
               << ",\"model_receipt\":{"
               << "\"model_identity\":" << json_escape(published->model_receipt.model_identity)
               << ",\"model_handle_id\":" << published->model_receipt.model_handle_id
               << ",\"model_generation\":" << published->model_receipt.model_generation
               << ",\"weight_source\":" << json_escape(published->model_receipt.weight_source)
               << ",\"sidecar_source\":" << json_escape(published->model_receipt.sidecar_source)
               << ",\"mapping_mode\":" << json_escape(published->model_receipt.mapping_mode)
               << "}"
               << ",\"device_moe_receipts\":[";
            for (std::size_t di = 0u; di < published->device_moe_receipts.size(); ++di) {
                if (di > 0u) os << ",";
                const auto & dm = published->device_moe_receipts[di];
                os << "{\"device_idx\":" << dm.device_idx
                   << ",\"stable_device_id\":" << json_escape(dm.stable_device_id)
                   << ",\"mem_pool_id\":" << dm.mem_pool_id
                   << ",\"resident_layer_ids\":[";
                for (std::size_t li = 0u; li < dm.resident_layer_ids.size(); ++li) {
                    if (li > 0u) os << ",";
                    os << dm.resident_layer_ids[li];
                }
                os << "],\"paged_layer_ids\":[";
                for (std::size_t li = 0u; li < dm.paged_layer_ids.size(); ++li) {
                    if (li > 0u) os << ",";
                    os << dm.paged_layer_ids[li];
                }
                os << "],\"total_slots\":" << dm.total_slots
                   << ",\"resident_slots\":" << dm.resident_slots
                   << ",\"paged_slots\":" << dm.paged_slots
                   << ",\"owned_experts\":" << dm.owned_experts
                   << ",\"requested_vram_policy\":" << json_escape(dm.requested_vram_policy)
                   << ",\"effective_vram_policy\":" << json_escape(dm.effective_vram_policy)
                   << ",\"vram_residency_numerator\":" << dm.vram_residency_numerator
                   << ",\"vram_residency_denominator\":" << dm.vram_residency_denominator
                   << ",\"vram_allocated_bytes\":" << dm.vram_allocated_bytes
                   << ",\"resident_vram_bytes\":" << dm.resident_vram_bytes
                   << ",\"paged_vram_bytes\":" << dm.paged_vram_bytes << "}";
            }
            os << "],\"capability_receipts\":[";
            for (std::size_t ci = 0u; ci < published->capability_receipts.size(); ++ci) {
                if (ci > 0u) os << ",";
                const auto & cr = published->capability_receipts[ci];
                os << "{\"cap_name\":" << json_escape(cr.cap_name)
                   << ",\"state\":" << json_escape(receipt_verify_state_name(cr.state))
                   << ",\"actual_provider\":" << json_escape(cr.actual_provider)
                   << ",\"actual_abi_version\":" << static_cast<unsigned>(cr.actual_abi_version)
                   << ",\"required_min_abi_version\":" << static_cast<unsigned>(cr.required_min_abi_version)
                   << ",\"critical\":" << (cr.critical ? "true" : "false")
                   << ",\"device_stable_id\":" << json_escape(cr.device_stable_id)
                   << ",\"detail\":" << json_escape(cr.detail) << "}";
            }
            os << "],\"ledger_audit\":" << serialize_shadow_ledger_audit_json(published->ledger_audit)
               << "}";
        }
    }

    // Export normalized entry metadata, single versioned preset table tag, expert cache policy
    // resolution, decoupled async transfer capability split, and per-demand capability resolutions.
    {
        const std::string & ep_id = published
            ? published->entry_pass_id
            : (candidate ? candidate->entry_pass_id : request.entry_pass);
        const std::string & ep_orig = published
            ? published->entry_selection_origin
            : (candidate ? candidate->entry_selection_origin : std::string("default_auto"));
        const bool ep_custom = published
            ? published->entry_is_custom
            : (candidate ? candidate->entry_is_custom : false);
        const std::string & vp_pol = published
            ? published->planned_vram_policy
            : (candidate ? candidate->planned_vram_policy : std::string("lru"));
        const std::string & vp_orig = published
            ? published->planned_vram_policy_origin
            : (candidate ? candidate->planned_vram_policy_origin : std::string("inactive_no_paged_pool"));
        const bool vp_locked = published
            ? published->planned_vram_policy_locked
            : (candidate ? candidate->planned_vram_policy_locked : false);
        const bool vp_pfprot = published
            ? published->planned_prefill_protect_decode_hot
            : (candidate ? candidate->planned_prefill_protect_decode_hot : false);
        const std::string & vp_pfprot_orig = published
            ? published->planned_prefill_protect_origin
            : (candidate ? candidate->planned_prefill_protect_origin : std::string("default_off"));
        const auto & asplit = published
            ? published->async_capability_split
            : (candidate ? candidate->async_capability_split : AsyncTransferCapabilitySplit{});
        static const std::vector<CapabilityResolutionRecord> kEmptyCapRes;
        const auto & cres = published
            ? published->capability_resolutions
            : (candidate ? candidate->capability_resolutions : kEmptyCapRes);

        const std::string & m_regime = published
            ? published->planned_memory_regime
            : (candidate ? candidate->planned_memory_regime : std::string{});
        const std::uint32_t m_floor_pct = published
            ? published->planned_paged_floor_pct
            : (candidate ? candidate->planned_paged_floor_pct : 0u);
        const std::uint32_t m_res_layers = published
            ? published->planned_resident_layers
            : (candidate ? candidate->planned_resident_layers : 0u);
        const double m_paged_ratio = published
            ? published->planned_paged_residency_ratio
            : (candidate ? candidate->planned_paged_residency_ratio : 1.0);
        const std::string & kv_yield_r = published
            ? published->planned_kv_yield_reason
            : (candidate ? candidate->planned_kv_yield_reason : std::string{});
        const std::string & spec_cliff_r = published
            ? published->planned_spec_cliff_reason
            : (candidate ? candidate->planned_spec_cliff_reason : std::string{});
        os << ",\"preset_table_version\":" << json_escape(preset_preference_table_version())
           << ",\"planned_memory_regime\":" << json_escape(m_regime)
           << ",\"planned_paged_floor_pct\":" << m_floor_pct
           << ",\"planned_resident_layers\":" << m_res_layers
           << ",\"planned_paged_residency_ratio\":" << m_paged_ratio
           << ",\"planned_kv_yield_reason\":" << json_escape(kv_yield_r)
           << ",\"planned_spec_cliff_reason\":" << json_escape(spec_cliff_r)
           << ",\"normalized_entry\":{"
           << "\"entry_pass_id\":" << json_escape(ep_id.empty() ? "entry.auto" : ep_id)
           << ",\"entry_mode\":" << json_escape(entry_mode_name(request.entry_mode))
           << ",\"origin\":" << json_escape(ep_orig)
           << ",\"is_custom_entry\":" << (ep_custom ? "true" : "false")
           << "}"
           << ",\"expert_cache_policy\":{"
           << "\"planned_policy\":" << json_escape(vp_pol.empty() ? "lru" : vp_pol)
           << ",\"origin\":" << json_escape(vp_orig)
           << ",\"locked\":" << (vp_locked ? "true" : "false")
           << ",\"planned_prefill_protect_decode_hot\":" << (vp_pfprot ? "true" : "false")
           << ",\"prefill_protect_origin\":" << json_escape(vp_pfprot_orig.empty() ? "default_off" : vp_pfprot_orig)
           << "}"
           << ",\"async_capability_split\":{"
           << "\"has_backend_async_h2d\":" << (asplit.has_backend_async_h2d ? "true" : "false")
           << ",\"backend_async_h2d_abi\":" << static_cast<unsigned>(asplit.backend_async_h2d_abi)
           << ",\"has_common_sched\":" << (asplit.has_common_sched ? "true" : "false")
           << ",\"common_sched_abi\":" << static_cast<unsigned>(asplit.common_sched_abi)
           << ",\"async_h2d_eligible\":" << (asplit.async_h2d_eligible ? "true" : "false")
           << ",\"dual_branch_eligible\":" << (asplit.dual_branch_eligible ? "true" : "false")
           << ",\"dynamic_empty_branch_skip_eligible\":" << (asplit.dynamic_empty_branch_skip_eligible ? "true" : "false")
           << ",\"pinned_sync_eligible\":" << (asplit.pinned_sync_eligible ? "true" : "false")
           << ",\"merge_path\":" << json_escape(asplit.merge_path)
           << ",\"reason\":" << json_escape(asplit.reason)
           << "}"
           << ",\"capability_resolutions\":[";
        for (std::size_t ri = 0u; ri < cres.size(); ++ri) {
            if (ri > 0u) os << ",";
            const auto & r = cres[ri];
            os << "{\"consumer\":" << json_escape(r.consumer)
               << ",\"capability_id\":" << json_escape(r.capability_id)
               << ",\"strength\":" << json_escape(capability_demand_strength_name(r.strength))
               << ",\"outcome\":" << json_escape(capability_resolution_outcome_name(r.outcome))
               << ",\"selected_provider\":" << json_escape(r.selected_provider)
               << ",\"actual_abi_version\":" << static_cast<unsigned>(r.actual_abi_version)
               << ",\"required_min_abi_version\":" << static_cast<unsigned>(r.required_min_abi_version)
               << ",\"device_stable_id\":" << json_escape(r.device_stable_id)
               << ",\"op_scope\":" << json_escape(r.op_scope)
               << ",\"g6_rebuild_required\":" << (r.g6_rebuild_required ? "true" : "false")
               << ",\"required_ext_id\":" << json_escape(r.required_ext_id)
               << ",\"direct_patch_in_binary\":" << (r.direct_patch_in_binary ? "true" : "false")
               << ",\"reason\":" << json_escape(r.reason) << "}";
        }
        os << "]";
        {
            const DeclaredInstanceDispatch decl_disp = published
                ? published->declared_instance_dispatch
                : (candidate ? candidate->declared_instance_dispatch : DeclaredInstanceDispatch{});
            const BoundInstanceDispatchReceipt bound_disp =
                (!is_pending && published != nullptr)
                    ? published->bound_instance_dispatch
                    : BoundInstanceDispatchReceipt{};
            os << ",\"instance_ops_bindings\":{"
               << "\"declared\":{"
               << "\"moe_evict_policy\":" << json_escape(decl_disp.moe_evict_policy)
               << ",\"moe_transfer_mode\":" << json_escape(decl_disp.moe_transfer_mode)
               << ",\"kv_stream_move_mode\":" << json_escape(decl_disp.kv_stream_move_mode)
               << ",\"kv_warm_gather_mode\":" << json_escape(decl_disp.kv_warm_gather_mode)
               << ",\"kernel_tuning_flags\":" << decl_disp.kernel_tuning_flags
               << ",\"kernel_tuning_flags_enforced\":" << (decl_disp.kernel_tuning_flags_enforced ? "true" : "false")
               << "}"
               << ",\"bound\":{"
               << "\"populated\":" << (bound_disp.populated ? "true" : "false")
               << ",\"frozen\":" << (bound_disp.frozen ? "true" : "false")
               << ",\"context_instance_id\":" << bound_disp.context_instance_id
               << ",\"moe_evict\":" << json_escape(bound_disp.moe_evict_bound)
               << ",\"per_device_evict\":[";
            for (std::size_t di = 0u; di < bound_disp.per_device_evict_bound.size(); ++di) {
                if (di > 0u) os << ",";
                os << "{\"device_idx\":" << bound_disp.per_device_evict_bound[di].first
                   << ",\"strategy\":" << json_escape(bound_disp.per_device_evict_bound[di].second)
                   << "}";
            }
            os << "]"
               << ",\"moe_transfer\":" << json_escape(bound_disp.moe_transfer_bound)
               << ",\"kv_stream_move\":" << json_escape(bound_disp.kv_stream_move_bound)
               << ",\"kv_warm_gather\":" << json_escape(bound_disp.kv_warm_gather_bound)
               << ",\"kernel_tuning_flags\":" << bound_disp.kernel_tuning_bound_flags
               << "}}";
            const std::string & kt_hip = published
                ? published->planned_hip_rdna3_mmvq_mode
                : (candidate ? candidate->planned_hip_rdna3_mmvq_mode : std::string("not_applicable"));
            const std::string & kt_vink = published
                ? published->planned_vk_inkling2_fusion
                : (candidate ? candidate->planned_vk_inkling2_fusion : std::string("not_applicable"));
            const std::string & kt_vmmid = published
                ? published->planned_vk_mmid_small_batch
                : (candidate ? candidate->planned_vk_mmid_small_batch : std::string("not_applicable"));
            const bool kt_matched = !decl_disp.kernel_tuning_flags_enforced ||
                (bound_disp.populated && bound_disp.kernel_tuning_bound_flags == decl_disp.kernel_tuning_flags);
            os << ",\"kernel_tuning_bindings\":{"
               << "\"declared_flags\":" << decl_disp.kernel_tuning_flags
               << ",\"bound_flags\":" << bound_disp.kernel_tuning_bound_flags
               << ",\"enforced\":" << (decl_disp.kernel_tuning_flags_enforced ? "true" : "false")
               << ",\"matched\":" << (kt_matched ? "true" : "false")
               << ",\"hip_rdna3_mmvq_mode\":" << json_escape(kt_hip)
               << ",\"vk_inkling2_fusion\":" << json_escape(kt_vink)
               << ",\"vk_mmid_small_batch\":" << json_escape(kt_vmmid)
               << ",\"compiled_abi\":{"
               << "\"hip_rdna3_mmvq\":" << static_cast<unsigned>(ec.hip_rdna3_mmvq_abi)
               << ",\"vulkan_inkling2_fusion\":" << static_cast<unsigned>(ec.vulkan_fused_ops_abi)
               << ",\"vulkan_mmid_small_batch\":" << static_cast<unsigned>(ec.vulkan_mmid_small_batch_abi)
               << "}}";
            const CandidatePlan::AosAutoPackPlan aos_plan = published
                ? published->aos_autopack_plan
                : (candidate ? candidate->aos_autopack_plan : CandidatePlan::AosAutoPackPlan{});
            os << ",\"aos_autopack_plan\":{"
               << "\"mode\":" << json_escape(aos_plan.mode)
               << ",\"scope\":" << json_escape(aos_plan.scope)
               << ",\"eligible\":" << (aos_plan.eligible ? "true" : "false")
               << ",\"action\":" << json_escape(aos_plan.action)
               << ",\"target_path\":" << json_escape(aos_plan.target_path)
               << ",\"estimated_bytes\":" << aos_plan.estimated_bytes
               << ",\"available_bytes\":" << aos_plan.available_bytes
               << ",\"space_checked\":" << (aos_plan.space_checked ? "true" : "false")
               << ",\"min_free_bytes\":" << aos_plan.min_free_bytes
               << ",\"reason\":" << json_escape(aos_plan.reason)
               << "}"
               << ",\"aos_sidecar_receipt\":{"
               << "\"populated\":" << (bound_disp.aos_receipt.populated ? "true" : "false")
               << ",\"status\":" << json_escape(bound_disp.aos_receipt.status)
               << ",\"path\":" << json_escape(bound_disp.aos_receipt.path)
               << ",\"pack_elapsed_ms\":" << bound_disp.aos_receipt.pack_elapsed_ms
               << ",\"packed_experts\":" << bound_disp.aos_receipt.packed_experts
               << ",\"direct_io_active\":" << (bound_disp.aos_receipt.direct_io_active ? "true" : "false")
               << ",\"detail\":" << json_escape(bound_disp.aos_receipt.detail)
               << "}";
        }
        const std::string pass_fp = published
            ? (published->active_pass_set_fingerprint.empty()
                   ? compute_active_pass_set_fingerprint(published->pass_audit)
                   : published->active_pass_set_fingerprint)
            : (candidate ? compute_active_pass_set_fingerprint(candidate->pass_audit) : std::string{});
        const std::string rule_fp = published
            ? (published->rule_set_fingerprint.empty()
                   ? compute_rule_set_fingerprint(published->runtime_rules)
                   : published->rule_set_fingerprint)
            : compute_rule_set_fingerprint(request.rules);
        os << ",\"active_pass_set_fingerprint\":" << json_escape(pass_fp)
           << ",\"rule_set_fingerprint\":" << json_escape(rule_fp);
    }

    os << ",\"spec_fallback_chain_ids\":[";
    for (std::size_t i = 0u; i < chain_ids.size(); ++i) {
        if (i > 0u) os << ",";
        os << json_escape(chain_ids[i]);
    }
    os << "]";

    os << ",\"per_device_slices\":[";
    for (std::size_t i = 0u; i < slices.size(); ++i) {
        if (i > 0u) os << ",";
        const auto & s = slices[i];
        os << "{\"device_idx\":" << s.device_idx
           << ",\"mem_pool_id\":" << s.mem_pool_id
           << ",\"stable_device_id\":" << json_escape(s.stable_device_id)
           << ",\"weight_cs_bytes\":" << s.weight_cs_bytes
           << ",\"kv_gpu_bytes\":" << s.kv_gpu_bytes
           << ",\"fixed_non_full_state_bytes\":" << s.fixed_non_full_state_bytes
           << ",\"draft_vram_bytes\":" << s.draft_vram_bytes
           << ",\"kv_tier_code\":" << static_cast<unsigned>(s.kv_tier_code)
           << ",\"kv_cold_dtype\":" << json_escape(s.kv_cold_dtype)
           << ",\"kv_sparse_enabled\":" << (s.kv_sparse_enabled ? "true" : "false")
           << ",\"kv_unified\":" << (s.kv_unified ? "true" : "false")
           << ",\"flash_attn_active\":" << (s.flash_attn_active ? "true" : "false")
           << ",\"planned_memory_regime\":" << json_escape(s.planned_memory_regime)
           << ",\"planned_paged_floor_pct\":" << s.planned_paged_floor_pct
           << ",\"planned_resident_layers\":" << s.planned_resident_layers
           << ",\"planned_paged_layers\":" << s.planned_paged_layers
           << ",\"planned_paged_residency_ratio\":" << s.planned_paged_residency_ratio << "}";
    }
    os << "]";

    static const std::vector<PoolBudgetResult> kEmptyPoolBudgets;
    const auto & pbudgets = published
        ? published->pool_budgets
        : (candidate ? candidate->pool_budgets : kEmptyPoolBudgets);
    os << ",\"pool_budgets\":[";
    for (std::size_t i = 0u; i < pbudgets.size(); ++i) {
        if (i > 0u) os << ",";
        const auto & pb = pbudgets[i];
        const bool is_uma_pool = (pb.platform != UmaBudgetPlatform::DiscreteGpu);
        os << "{\"mem_pool_id\":" << pb.mem_pool_id
           << ",\"is_unified_memory\":" << (is_uma_pool ? "true" : "false")
           << ",\"platform\":" << json_escape(uma_budget_platform_name(pb.platform))
           << ",\"headroom_tier_requested\":" << json_escape(uma_headroom_tier_name(pb.headroom_tier_requested))
           << ",\"headroom_tier_effective\":" << json_escape(uma_headroom_tier_name(pb.headroom_tier_effective))
           << ",\"platform_offset_floor_bytes\":" << pb.platform_offset_floor_bytes
           << ",\"platform_offset_gui_bytes\":" << pb.platform_offset_gui_bytes
           << ",\"platform_offset_uma_bytes\":" << pb.platform_offset_uma_bytes
           << ",\"tier_formula_version\":" << json_escape(pb.tier_formula_version)
           << ",\"capacity_known\":" << (pb.capacity_known ? "true" : "false")
           << ",\"sample_epoch\":" << pb.sample_epoch
           << ",\"hard_floor_bytes\":" << pb.hard_floor_bytes
           << ",\"merged_gui_delta_bytes\":" << pb.merged_gui_delta_bytes
           << ",\"uma_reserve_default_bytes\":" << pb.uma_reserve_default_bytes
           << ",\"h_raw_bytes\":" << pb.h_raw_bytes
           << ",\"h_eff_bytes\":" << pb.h_eff_bytes
           << ",\"recommended_r_bytes\":" << pb.recommended_r_bytes
           << ",\"requested_c_bytes\":" << pb.requested_c_bytes
           << ",\"pre_policy_q_bytes\":" << pb.pre_policy_q_bytes
           << ",\"pool_cap_d_bytes\":" << pb.pool_cap_d_bytes
           << ",\"committed_bytes\":" << pb.committed_bytes
           << ",\"remaining_bytes\":" << pb.remaining_bytes
           << ",\"any_gui_delta_active\":" << (pb.any_gui_delta_active ? "true" : "false")
           << ",\"has_epoch_skew\":" << (pb.has_epoch_skew ? "true" : "false")
           << ",\"uma_relax_applied\":" << (pb.uma_relax_applied ? "true" : "false")
           << ",\"uma_relax_blocked_by_policy\":" << (pb.uma_relax_blocked_by_policy ? "true" : "false")
           << ",\"per_device\":[";
        for (std::size_t di = 0u; di < pb.per_device.size(); ++di) {
            if (di > 0u) os << ",";
            const auto & dr = pb.per_device[di];
            os << "{\"device_idx\":" << dr.device_idx
               << ",\"stable_device_id\":" << json_escape(dr.stable_device_id)
               << ",\"platform\":" << json_escape(uma_budget_platform_name(dr.platform))
               << ",\"display_state\":" << json_escape(display_probe_state_name(dr.display_state))
               << ",\"tier_name\":" << json_escape(dr.tier_name)
               << ",\"tier_formula_version\":" << json_escape(dr.tier_formula_version)
               << ",\"headroom_tier_requested\":" << json_escape(uma_headroom_tier_name(dr.headroom_tier_requested))
               << ",\"headroom_tier_effective\":" << json_escape(uma_headroom_tier_name(dr.headroom_tier_effective))
               << ",\"platform_offset_floor_bytes\":" << dr.platform_offset_floor_bytes
               << ",\"platform_offset_gui_bytes\":" << dr.platform_offset_gui_bytes
               << ",\"platform_offset_uma_bytes\":" << dr.platform_offset_uma_bytes
               << ",\"sample_epoch\":" << dr.sample_epoch
               << ",\"capacity_known\":" << (dr.capacity_known ? "true" : "false")
               << ",\"gui_delta_active\":" << (dr.gui_delta_active ? "true" : "false")
               << ",\"guard_forced_on\":" << (dr.guard_forced_on ? "true" : "false")
               << ",\"headless_override_applied\":" << (dr.headless_override_applied ? "true" : "false")
               << ",\"legacy_compat_exemption_used\":" << (dr.legacy_compat_exemption_used ? "true" : "false")
               << ",\"allow_headless_override\":" << json_escape(policy_permission_state_name(dr.allow_headless_override))
               << ",\"allow_uma_relax\":" << json_escape(policy_permission_state_name(dr.allow_uma_relax))
               << ",\"uma_relax_applied\":" << (dr.uma_relax_applied ? "true" : "false")
               << ",\"uma_relax_blocked_by_policy\":" << (dr.uma_relax_blocked_by_policy ? "true" : "false")
               << ",\"max_pct_clamped_to_hard_cap\":" << (dr.max_pct_clamped_to_hard_cap ? "true" : "false")
               << ",\"hard_floor_bytes\":" << dr.hard_floor_bytes
               << ",\"gui_delta_bytes\":" << dr.gui_delta_bytes
               << ",\"uma_reserve_default_bytes\":" << dr.uma_reserve_default_bytes
               << ",\"h_raw_bytes\":" << dr.h_raw_bytes
               << ",\"h_eff_bytes\":" << dr.h_eff_bytes
               << ",\"recommended_r_bytes\":" << dr.recommended_r_bytes
               << ",\"requested_c_bytes\":" << dr.requested_c_bytes
               << ",\"pre_policy_q_bytes\":" << dr.pre_policy_q_bytes
               << ",\"authorized_d_bytes\":" << dr.authorized_d_bytes
               << ",\"guard_decision_reason\":" << json_escape(dr.guard_decision_reason)
               << ",\"warnings\":[";
            for (std::size_t dwi = 0u; dwi < dr.warning_codes.size(); ++dwi) {
                if (dwi > 0u) os << ",";
                os << json_escape(dr.warning_codes[dwi]);
            }
            os << "]}";
        }
        os << "],\"warnings\":[";
        for (std::size_t wi = 0u; wi < pb.warning_codes.size(); ++wi) {
            if (wi > 0u) os << ",";
            os << json_escape(pb.warning_codes[wi]);
        }
        os << "]}";
    }
    os << "]";

    os << ",\"policy_diagnostics\":[";
    for (std::size_t i = 0u; i < request.policy_diagnostics.size(); ++i) {
        if (i > 0u) os << ",";
        os << json_escape(request.policy_diagnostics[i]);
    }
    os << "]";

    os << ",\"per_layer_kv_tier\":[";
    for (std::size_t i = 0u; i < layer_tiers.size(); ++i) {
        if (i > 0u) os << ",";
        os << static_cast<unsigned>(layer_tiers[i]);
    }
    os << "]";

    os << ",\"per_layer_cold_dtype\":[";
    for (std::size_t i = 0u; i < layer_cold_dtypes.size(); ++i) {
        if (i > 0u) os << ",";
        os << json_escape(kv_b3_cold_dtype_name(layer_cold_dtypes[i]));
    }
    os << "]";

    os << ",\"pass_audit\":[";
    for (std::size_t i = 0u; i < audits.size(); ++i) {
        if (i > 0u) os << ",";
        os << "{\"pass\":" << json_escape(pass_id_name(audits[i].pass))
           << ",\"active\":" << (audits[i].active ? "true" : "false")
           << ",\"reason\":" << json_escape(audits[i].reason) << "}";
    }
    os << "]";

    os << ",\"field_provenance\":[";
    for (std::size_t i = 0u; i < provs.size(); ++i) {
        if (i > 0u) os << ",";
        const auto & p = provs[i];
        os << "{\"qualified_key\":" << json_escape(p.qualified_key)
           << ",\"intent_state\":" << json_escape(value_intent_state_name(p.intent_state))
           << ",\"source\":" << json_escape(value_source_name(p.source))
           << ",\"source_file\":" << json_escape(p.source_file)
           << ",\"line\":" << p.line
           << ",\"resolved_literal\":" << json_escape(p.resolved_literal)
           << ",\"reason\":" << json_escape(p.reason) << "}";
    }
    os << "]";

    // Audit environment inputs explicitly (including plan.passes / plan.auto_opt) without materializing in recipes.
    std::map<std::string, std::string> env_audit;
    if (request.auto_opt_explicit.has_value() && request.auto_opt_source == ValueSource::Env) {
        env_audit["plan.auto_opt"] = *request.auto_opt_explicit ? "on" : "off";
    }
    if (!request.meta_preset_base.empty() && request.meta_preset_source == ValueSource::Env) {
        env_audit["plan.passes"] = request.meta_preset_base;
    }
    for (const auto & kv : request.field_intents) {
        if (kv.second.source == ValueSource::Env) {
            env_audit[kv.first] = kv.second.resolved_literal;
        }
    }
    os << ",\"env_inputs_audited\":{";
    bool first_env = true;
    for (const auto & ekv : env_audit) {
        if (!first_env) os << ",";
        first_env = false;
        os << json_escape(ekv.first) << ":" << json_escape(ekv.second);
    }
    os << "}";

    os << ",\"retry_history\":[";
    for (std::size_t i = 0u; i < retries.size(); ++i) {
        if (i > 0u) os << ",";
        os << json_escape(retries[i]);
    }
    os << "]";

    os << ",\"config_dir_skipped_files\":[";
    for (std::size_t i = 0u; i < request.config_dir_skipped_files.size(); ++i) {
        if (i > 0u) os << ",";
        os << json_escape(request.config_dir_skipped_files[i]);
    }
    os << "]";

    static const std::vector<LoadRuleAuditRecord> kEmptyRuleAudits;
    const auto & load_rule_audits = published
        ? published->load_rule_audit
        : (candidate ? candidate->load_rule_audit : kEmptyRuleAudits);
    std::size_t rt_rule_cnt = 0u;
    for (const auto & r : request.rules) {
        if (r.stage == RuleStage::Runtime) {
            ++rt_rule_cnt;
        }
    }
    const std::size_t loaded_rule_cnt = (published && published->rules_loaded_count > request.rules.size())
        ? published->rules_loaded_count
        : request.rules.size();
    const std::size_t eff_rt_rule_cnt = (published && published->runtime_rules.size() > rt_rule_cnt)
        ? published->runtime_rules.size()
        : rt_rule_cnt;

    os << ",\"rules_loaded_count\":" << loaded_rule_cnt
       << ",\"runtime_rules_count\":" << eff_rt_rule_cnt
       << ",\"load_rule_audit\":[";
    for (std::size_t i = 0u; i < load_rule_audits.size(); ++i) {
        if (i > 0u) os << ",";
        const auto & ra = load_rule_audits[i];
        os << "{\"rule_name\":" << json_escape(ra.rule_name)
           << ",\"source_file\":" << json_escape(ra.source_file)
           << ",\"line\":" << ra.line
           << ",\"matched\":" << (ra.matched ? "true" : "false")
           << ",\"reason\":" << json_escape(ra.reason)
           << ",\"applied_actions\":[";
        for (std::size_t j = 0u; j < ra.applied_actions.size(); ++j) {
            if (j > 0u) os << ",";
            os << "{\"action\":" << json_escape(ra.applied_actions[j].action)
               << ",\"reason\":" << json_escape(ra.applied_actions[j].reason) << "}";
        }
        os << "],\"skipped_actions\":[";
        for (std::size_t j = 0u; j < ra.skipped_actions.size(); ++j) {
            if (j > 0u) os << ",";
            os << "{\"action\":" << json_escape(ra.skipped_actions[j].action)
               << ",\"reason\":" << json_escape(ra.skipped_actions[j].reason) << "}";
        }
        os << "]}";
    }
    os << "]}";
    return os.str();
}

} // namespace ppr
