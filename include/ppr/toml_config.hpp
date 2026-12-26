#pragma once

#include "ppr/desktop_budget.hpp"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

// Protect enumerators named None if a translation unit previously included X11/X.h (#define None 0L).
#ifdef None
#pragma push_macro("None")
#undef None
#define PPR_TOML_CONFIG_RESTORE_NONE_MACRO 1
#endif

namespace ppr {

struct ExecutionFacts;
struct RequestedConfig;
struct CandidatePlan;
struct ExecutionPlan;
struct RuntimeConfigLayers;
enum class PassId : std::uint8_t;
enum class BackendKind : std::uint8_t;
enum class PhysicalTopology : std::uint8_t;
enum class PolicyEnvClass : std::uint8_t;

enum class ConfigFormat : std::uint8_t {
    StrictToml,
    LegacyFlatCfg,
};

enum class StringQuoteKind : std::uint8_t {
    None,
    BasicDouble,
    LiteralSingle,
    UnquotedLegacy,
};

enum class ControlFieldIntent : std::uint8_t {
    None    = 0,
    Enable  = 1,
    Auto    = 2,
    Disable = 3,
};

struct ParseDiagnostic {
    std::string file;
    std::uint32_t line = 0;
    std::uint32_t col = 0;
    std::string code; // Stable error/warning code
    std::string message;
    bool is_warning = false;
};

using TomlValue = std::variant<std::string,
                               std::int64_t,
                               double,
                               bool,
                               std::vector<std::string>,
                               std::vector<std::int64_t>,
                               std::vector<double>>;

struct TomlEntry {
    TomlValue value;
    StringQuoteKind quote_kind = StringQuoteKind::None; // Preserved from lexer for enum validation
    std::uint32_t line = 0;
    std::uint32_t col = 0;
    bool is_empty_array = false;
    std::vector<StringQuoteKind> element_quote_kinds;
};

struct TomlRuleBlock {
    std::uint32_t line = 0;
    std::uint32_t col  = 0;
    std::unordered_map<std::string, TomlEntry> entries;
    // Standard TOML 1.0 sub-tables [rule.set.<pass_id>] keyed by canonical pass name.
    std::map<std::string, std::map<std::string, TomlEntry>> set_tables;
    std::map<std::string, std::pair<std::uint32_t, std::uint32_t>> set_table_locs;
};

struct TomlDocument {
    std::string source_path;
    ConfigFormat detected_format = ConfigFormat::StrictToml;
    std::int64_t schema_version = 1;
    std::unordered_map<std::string, std::unordered_map<std::string, TomlEntry>> tables;
    std::vector<TomlRuleBlock> rules;
};

// Frozen pre-load match snapshot evaluated once across all --config-dir files.
struct MatchSnapshot {
    std::optional<std::string> arch;
    std::optional<BackendKind> backend;
    std::optional<PhysicalTopology> topology;
    std::optional<std::string> os;
    std::optional<std::uint32_t> layers;
    std::optional<std::uint32_t> experts;
    std::optional<std::uint32_t> topk;
};

struct MatchEvalResult {
    bool matched = true;
    std::string reason;
    std::optional<std::string> post_budget_env_assertion;
};

struct ConfigDirFileAudit {
    std::string path;
    ConfigFormat detected_format = ConfigFormat::StrictToml;
    bool matched = false;
    std::string skip_reason;
};

struct ConfigDirLoadResult {
    std::vector<TomlDocument> matched_docs;
    std::vector<ConfigDirFileAudit> audit;
};

struct CliPassTuning {
    std::string key;
    TomlValue value;
    std::string raw_literal;
};

struct CliPassDirective {
    PassId pass_id;
    bool is_enable = true; // true for +pass / bare pass(k=v), false for -pass
    std::vector<CliPassTuning> tunings;
};

struct CliPassesParseResult {
    std::string meta_preset_base; // "" | "none" | "auto" | "exact" | "balanced" | "throughput"
    std::vector<CliPassDirective> directives;
};

struct PolicyFileInput {
    TomlDocument doc;
    PolicySourceTrust trust = PolicySourceTrust::UntrustedUser;
    std::string source_path;
};

// Input bundle for multi-layer configuration merge:
//   CLI > --config > --config-dir > env > meta_pass > auto_opt > default
struct ConfigMergeInput {
    std::vector<PolicyFileInput> policy_docs;
    std::vector<TomlDocument> config_dir_docs;
    std::vector<TomlDocument> explicit_config_docs;
    std::optional<MatchSnapshot> explicit_match_snapshot;
    std::map<std::string, std::string> env_vars;
    std::optional<std::string> cli_passes_expr;
    std::optional<std::string> cli_entry_mode;
    std::optional<std::string> cli_entry_pass;
    std::vector<std::pair<std::string, std::string>> cli_legacy_options; // e.g. {"--hetero-cold-cpu", "on"}
    std::vector<std::string> config_dir_skipped_files;
    bool legacy_entrypoint_compat = false;
    bool defer_pinned_sync_env_conflict = false;
};

// Format a diagnostic in standard "[ppr-cfg] ERROR/WARN <file>:<line>:<col>: <code>: <message>" form.
std::string format_parse_diagnostic(const ParseDiagnostic & diag);

// Formats a TomlValue into a canonical scalar/list string representation for provenance & audits.
std::string format_toml_value_literal(const TomlValue & value);

// Canonical control-field classification shared by config merge and declarative load rules.
std::optional<PassId> classify_pass_control_field(std::string_view table_name,
                                                  std::string_view key,
                                                  const TomlValue & value,
                                                  ControlFieldIntent & out_intent) noexcept;

// Schema validation and normalization for a single typed TomlValue against PassParamSchema.
bool validate_toml_param_value(std::string_view table_name,
                               std::string_view key,
                               TomlValue & value,
                               const std::string & source_file,
                               std::uint32_t line,
                               std::uint32_t col,
                               std::vector<ParseDiagnostic> & out_diags);

// File & text parsing entrypoints (strict TOML 1.0 subset + lossless flat .cfg auto-detection).
bool parse_config_file(const std::string & path,
                       TomlDocument & out_doc,
                       std::vector<ParseDiagnostic> & out_diags);

bool parse_config_text(const std::string & text,
                       const std::string & source_path,
                       std::optional<ConfigFormat> forced_format,
                       TomlDocument & out_doc,
                       std::vector<ParseDiagnostic> & out_diags);

bool parse_hot_switch_toml(const std::string & toml_text,
                           TomlDocument & out_patch,
                           std::vector<ParseDiagnostic> & out_diags);

// Frozen [match] evaluation helpers.
MatchSnapshot freeze_match_snapshot(const ExecutionFacts & facts);
MatchEvalResult evaluate_document_match(const TomlDocument & doc,
                                        const MatchSnapshot & snapshot);

// Directory loader scanning *.toml and *.cfg in strict ASCII lex order with frozen [match] filtering.
bool load_config_dir(const std::string & dir_path,
                     const MatchSnapshot & snapshot,
                     ConfigDirLoadResult & out_result,
                     std::vector<ParseDiagnostic> & out_diags);

// Parses CLI --ppr-passes shortcut syntax (e.g. "auto,-moe.cold_cpu,+sched.slot_batching(mixed_prefill_cap=256)").
bool parse_cli_passes_shortcut(std::string_view expr,
                               CliPassesParseResult & out_result,
                               std::vector<ParseDiagnostic> & out_diags);

// Full multi-layer precedence merge into RequestedConfig.
bool merge_config_layers(const ConfigMergeInput & input,
                         RequestedConfig & out_request,
                         std::vector<ParseDiagnostic> & out_diags);

// Offline legacy-bridge helper converting RuntimeConfigLayers (+ explicit env map) to RequestedConfig.
bool build_requested_config_from_legacy_layers(const RuntimeConfigLayers & layers,
                                               const std::map<std::string, std::string> & env_vars,
                                               RequestedConfig & out_request,
                                               std::vector<ParseDiagnostic> & out_diags,
                                               bool legacy_entrypoint_compat = true);

// Export APIs:
// 1. Editable TOML 1.0 recipe (CLI + config files only; never exports defaults or env vars; <= 16 KiB).
bool export_editable_recipe_toml(const RequestedConfig & request,
                                 std::string & out_toml,
                                 std::vector<ParseDiagnostic> & out_diags);

// 2. Full audit JSON (unbounded size; marks verification_state="pending_post_load_verification" on dry-run).
std::string export_plan_audit_json(const RequestedConfig & request,
                                   const ExecutionFacts & facts,
                                   const CandidatePlan * candidate,
                                   const ExecutionPlan * published,
                                   bool dry_run = false);

} // namespace ppr

#ifdef PPR_TOML_CONFIG_RESTORE_NONE_MACRO
#undef PPR_TOML_CONFIG_RESTORE_NONE_MACRO
#pragma pop_macro("None")
#endif
