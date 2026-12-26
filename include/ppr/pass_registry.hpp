#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ppr {

enum class PassId : std::uint8_t {
    // Phase 0 Meta-Passes (Class 1 Foundation)
    MetaAuto,
    MetaExact,
    MetaBalanced,
    MetaThroughput,
    // Phase 1 Safety & Hardware Guards (Class 1 Foundation + Class 3 Specialized)
    GuardDesktopVram,
    GuardHwCompat,
    GuardDevicePlacement,
    // Phase 2 Joint Capacity Solver (Class 1 Foundation)
    CapJointSolver,
    // Phase 3 Memory / IO / KV Sub-Strategies (Class 2 AbstractDimensional + Class 3 Specialized)
    MoePagedPool,
    MoeVramPolicy,
    MoeColdCpu,
    MoeAsyncPipeline,
    IoStorageEngine,
    KvTieredM3,
    KvWarmCache,
    KvDiskSpill,
    KvStreamingQsa,
    KvElasticTail,
    // Phase 4 Speculative & Serving Scheduling (Class 2 AbstractDimensional)
    SpecAutoSelect,
    SpecRuntimeControl,
    SchedSlotBatching,
    // Phase 3 Specialized Backend Kernel Tuning (Class 3 Specialized, manual-only, G4)
    BackendKernelTuning,
    Count
};

enum class PassClass : std::uint8_t {
    Foundation          = 1, // Class 1: Meta-Pass + non-bypassable foundation core
    AbstractDimensional = 2, // Class 2: Orthogonal dimensional optimization passes
    Specialized         = 3, // Class 3: Isolated model-family & hardware-quirk passes
};

enum class PassPhase : std::uint8_t {
    Phase0_Meta        = 0,
    Phase1_Guard       = 1,
    Phase2_Capacity    = 2,
    Phase3_SubStrategy = 3,
    Phase4_Scheduling  = 4,
    Phase5_Verify      = 5,
};

enum class MutabilityGranularity : std::uint8_t {
    G0_TokenStep      = 0,
    G1_StepDualGraph  = 1,
    G2_TurnBoundary   = 2,
    G3_SlotIdle       = 3,
    G4_ContextReload  = 4,
    G5_ModelReload    = 5,
    G6_BuildImmutable = 6,
};

enum class ParamVisibility : std::uint8_t {
    Standard,
    Advanced,
    Diagnostic,
};

enum class ParamType : std::uint8_t {
    String,
    Int64,
    Float64,
    Bool,
    ByteSize,       // Non-negative integer bytes or binary (KiB/MiB/GiB/TiB) / decimal (KB/MB/GB/TB)
    TriMode,        // "auto" | "on" | "off"
    PathOrTriMode,  // "auto" | "on" | "off" or filesystem path
    AutoOrInt,      // "auto" | "off" (key-dependent) or non-negative integer
    StringList,
    IntList,
    FloatList,
};

struct PassParamSchema {
    std::string_view              canonical_key;
    ParamType                     type;
    MutabilityGranularity         max_mutability;
    ParamVisibility               visibility;
    std::string_view              default_literal;
    bool                          deprecated_warn_ignore = false;

    // Optional validation metadata (defaults preserve concise aggregate initialization).
    bool                          has_int_bounds = false;
    std::int64_t                  int_min = 0;
    std::int64_t                  int_max = 0;
    bool                          has_float_bounds = false;
    double                        float_min = 0.0;
    double                        float_max = 0.0;
    bool                          float_min_exclusive = false;
    bool                          float_allow_zero = false;
    bool                          has_byte_bounds = false;
    std::uint64_t                 byte_min = 0;
    std::uint64_t                 byte_max = 0;
    bool                          allow_empty_string = false;
    bool                          allow_empty_list = true;
    bool                          allow_auto_keyword = false;
    bool                          allow_off_keyword = false;
    bool                          unset_vs_explicit_zero_distinct = false;
    bool                          is_path_string = false;
    bool                          internal_only = false;
    bool                          auto_enumerable = false; // Eligible for automatic candidate fallback enumeration vs manual-only
    std::vector<std::string_view> allowed_enum_values;
};

struct ExecutionFacts;

struct PassDescriptor {
    PassId                       id;
    std::string_view             canonical_name;
    PassClass                    pass_class;
    PassPhase                    phase;
    MutabilityGranularity        max_mutability;
    bool                         is_meta_pass;
    bool                         is_non_bypassable_core; // guard.* and cap.joint_solver are true
    // Class 3 hardware/model-family specialized subrule predicate;
    // universal safety checks in guard.hw_compat always execute unconditionally.
    bool (*activation_predicate)(const ExecutionFacts &) = nullptr;
    std::vector<PassParamSchema> params;
    bool                         participates_in_auto = false;
    std::uint32_t                preferred_rank = 1000u; // Deterministic rank independent of registry order
};

enum LegacyEntrypointMask : std::uint32_t {
    kEntrypointNone        = 0u,
    kEntrypointCli         = 1u << 0u,
    kEntrypointLegacyCfg   = 1u << 1u,
    kEntrypointToml        = 1u << 2u,
    kEntrypointEnv         = 1u << 3u,
    kEntrypointEnginePatch = 1u << 4u,
    kEntrypointInternal    = 1u << 5u,
};

enum class LegacyCompatHandling : std::uint8_t {
    LosslessCanonical = 0,
    AliasGroupFailClosedConflict = 1,
    DeprecatedWarnIgnore = 2,
    InternalBridgeOnly = 3,
    LegacyTokenSubset = 4,
    RetiredFailClosed = 5,
};

enum class LegacyReadTiming : std::uint8_t {
    BuildTime = 0,
    CliPreprocess = 1,
    ModelLoad = 2,
    ContextInit = 3,
    RuntimeStep = 4,
};

struct LegacyAliasEntry {
    std::string_view      legacy_key;               // Without leading "--" (except short alias "-fa"); empty if env-only
    std::string_view      legacy_env;               // Environment variable name; empty if key-only
    std::uint32_t         available_entrypoints;    // Bitmask of LegacyEntrypointMask
    std::string_view      synonym_group;            // Empty if singleton; shared group ID for alias pairs
    std::string_view      legacy_domain_and_units;  // Exact legacy accepted syntax/range/units
    std::string_view      canonical_target;         // e.g. "pass.io.storage_engine.direct_io", "plan.auto_opt", "match.arch"
    ParamType             canonical_type;
    bool                  unset_vs_explicit_zero_distinct;
    LegacyCompatHandling  compat_handling;
    LegacyReadTiming      read_timing;
    MutabilityGranularity max_mutability;
    ParamVisibility       visibility;
};

struct ParamValidationResult {
    bool        ok = true;
    bool        is_warning = false;
    std::string code;
    std::string message;
    std::string normalized_literal;
};

// Enum stringification & lookup helpers.
const char * pass_id_name(PassId id) noexcept;
std::optional<PassId> parse_pass_id(std::string_view canonical_name) noexcept;
std::optional<PassId> parse_meta_pass_alias(std::string_view token) noexcept;

const char * pass_class_name(PassClass cls) noexcept;
const char * pass_phase_name(PassPhase phase) noexcept;
const char * mutability_granularity_name(MutabilityGranularity g) noexcept;
const char * param_visibility_name(ParamVisibility v) noexcept;
const char * param_type_name(ParamType t) noexcept;
const char * legacy_compat_handling_name(LegacyCompatHandling h) noexcept;
const char * legacy_read_timing_name(LegacyReadTiming t) noexcept;

// Pass & section schema registry accessors.
const std::vector<PassDescriptor> & pass_registry();
const PassDescriptor * find_pass_descriptor(PassId id) noexcept;
const PassDescriptor * find_pass_descriptor(std::string_view canonical_name) noexcept;
const PassParamSchema * find_pass_param_schema(PassId id, std::string_view param_key) noexcept;
bool is_builtin_entry_pass(std::string_view entry_pass_name) noexcept;

const std::vector<PassParamSchema> & match_section_schema();
const std::vector<PassParamSchema> & plan_section_schema();
const std::vector<PassParamSchema> & telemetry_section_schema();
const PassParamSchema * find_section_param_schema(std::string_view table_name,
                                                  std::string_view key) noexcept;
bool is_desktop_vram_device_table_name(std::string_view table_name,
                                       std::string * out_canonical_device_id = nullptr);
bool is_registered_table_name(std::string_view table_name) noexcept;

// Class 3 specialized activation predicates.
bool guard_hw_compat_adreno_active(const ExecutionFacts & facts) noexcept;
bool guard_hw_compat_metal_active(const ExecutionFacts & facts) noexcept;
bool guard_hw_compat_activation_predicate(const ExecutionFacts & facts) noexcept;
bool kv_streaming_qsa_activation_predicate(const ExecutionFacts & facts) noexcept;

// Complete legacy key & environment variable alias registry.
const std::vector<LegacyAliasEntry> & legacy_alias_table();
const LegacyAliasEntry * find_legacy_alias_by_key(std::string_view key) noexcept;
const LegacyAliasEntry * find_legacy_alias_by_env(std::string_view env_name) noexcept;
std::vector<const LegacyAliasEntry *> find_legacy_aliases_by_target(std::string_view canonical_target);
std::vector<const LegacyAliasEntry *> find_legacy_aliases_by_synonym_group(std::string_view group);

// Retired legacy option & environment guards (fail-closed).
bool is_retired_legacy_key(std::string_view key) noexcept;
bool is_retired_legacy_env(std::string_view env_name) noexcept;

// Strict TOML byte-size parser (exact binary KiB/MiB/GiB/TiB vs decimal KB/MB/GB/TB, overflow-checked).
bool parse_byte_size_strict(std::string_view text,
                            std::uint64_t & out_bytes,
                            std::string & out_error);

// Schema-driven value validation helper.
ParamValidationResult validate_param_value(const PassParamSchema & schema,
                                           std::string_view value_literal,
                                           bool is_strict_toml = true,
                                           bool is_basic_double_quote = true);

} // namespace ppr
