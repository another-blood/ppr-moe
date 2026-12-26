#include "ppr/pass_registry.hpp"
#include "ppr/device_backend.hpp"
#include "ppr/execution_facts.hpp"
#include "ppr/pass_composition.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <locale>
#include <sstream>
#include <utility>

namespace ppr {
namespace {

constexpr std::uint64_t kMiB = 1ULL << 20u;
constexpr std::uint64_t kTiB = 1ULL << 40u;

constexpr std::uint32_t kAllPublicEntrypoints =
    kEntrypointCli | kEntrypointLegacyCfg | kEntrypointToml | kEntrypointEnv;
constexpr std::uint32_t kCfgCliTomlEntrypoints =
    kEntrypointCli | kEntrypointLegacyCfg | kEntrypointToml;
constexpr std::uint32_t kEnvTomlEntrypoints =
    kEntrypointEnv | kEntrypointToml;
constexpr std::uint32_t kEnginePatchEnvEntrypoints =
    kEntrypointEnv | kEntrypointEnginePatch | kEntrypointInternal;

// Retired legacy option names and prefixes (without leading "--").
constexpr std::string_view kRetiredExactKeys[] = {
    "dump-router-signals",
    "linear-predictor",
    "ss-capture",
    "ss-prefetch",
};

constexpr std::string_view kRetiredPrefixKeys[] = {
    "linear-predictor-",
    "ss-capture-",
    "ss-prefetch-",
};

// Retired environment variable names and prefixes.
constexpr std::string_view kRetiredExactEnvs[] = {
    "PPR_DUMP_ROUTER_SIGNALS",
    "PPR_HETERO_DUMP_ROUTER_SIGNALS",
    "PPR_LINEAR_PREDICTOR",
    "PPR_SS_CAPTURE",
};

constexpr std::string_view kRetiredPrefixEnvs[] = {
    "PPR_LINEAR_PREDICTOR_",
    "PPR_SS_",
    "PPR_SS_CAPTURE_",
};

std::string_view strip_leading_dashes(std::string_view key) noexcept {
    if (key.size() >= 2u && key[0] == '-' && key[1] == '-') {
        return key.substr(2u);
    }
    return key;
}

bool starts_with_sv(std::string_view text, std::string_view prefix) noexcept {
    return text.size() >= prefix.size() && text.substr(0u, prefix.size()) == prefix;
}

PassParamSchema make_str_param(std::string_view key,
                               MutabilityGranularity mut,
                               ParamVisibility vis,
                               std::string_view def,
                               std::vector<std::string_view> enums = {},
                               bool is_path = false,
                               bool allow_empty = false,
                               bool internal_only = false) {
    PassParamSchema s{};
    s.canonical_key = key;
    s.type = ParamType::String;
    s.max_mutability = mut;
    s.visibility = vis;
    s.default_literal = def;
    s.is_path_string = is_path;
    s.allow_empty_string = allow_empty;
    s.internal_only = internal_only;
    s.allowed_enum_values = std::move(enums);
    return s;
}

PassParamSchema make_bool_param(std::string_view key,
                                MutabilityGranularity mut,
                                ParamVisibility vis,
                                std::string_view def,
                                bool deprecated_warn = false,
                                bool internal_only = false) {
    PassParamSchema s{};
    s.canonical_key = key;
    s.type = ParamType::Bool;
    s.max_mutability = mut;
    s.visibility = vis;
    s.default_literal = def;
    s.deprecated_warn_ignore = deprecated_warn;
    s.internal_only = internal_only;
    return s;
}

PassParamSchema make_tri_param(std::string_view key,
                               MutabilityGranularity mut,
                               ParamVisibility vis,
                               std::string_view def) {
    PassParamSchema s{};
    s.canonical_key = key;
    s.type = ParamType::TriMode;
    s.max_mutability = mut;
    s.visibility = vis;
    s.default_literal = def;
    s.allowed_enum_values = {"auto", "on", "off"};
    return s;
}

PassParamSchema make_path_or_tri_param(std::string_view key,
                                       MutabilityGranularity mut,
                                       ParamVisibility vis,
                                       std::string_view def,
                                       bool allow_empty = false) {
    PassParamSchema s{};
    s.canonical_key = key;
    s.type = ParamType::PathOrTriMode;
    s.max_mutability = mut;
    s.visibility = vis;
    s.default_literal = def;
    s.is_path_string = true;
    s.allow_empty_string = allow_empty;
    s.allowed_enum_values = {"auto", "on", "off"};
    return s;
}

PassParamSchema make_int_param(std::string_view key,
                               MutabilityGranularity mut,
                               ParamVisibility vis,
                               std::string_view def,
                               std::int64_t lo,
                               std::int64_t hi,
                               bool zero_distinct = false) {
    PassParamSchema s{};
    s.canonical_key = key;
    s.type = ParamType::Int64;
    s.max_mutability = mut;
    s.visibility = vis;
    s.default_literal = def;
    s.has_int_bounds = true;
    s.int_min = lo;
    s.int_max = hi;
    s.unset_vs_explicit_zero_distinct = zero_distinct;
    return s;
}

PassParamSchema make_float_param(std::string_view key,
                                 MutabilityGranularity mut,
                                 ParamVisibility vis,
                                 std::string_view def,
                                 double lo,
                                 double hi,
                                 bool min_exclusive,
                                 bool allow_zero,
                                 bool zero_distinct = false) {
    PassParamSchema s{};
    s.canonical_key = key;
    s.type = ParamType::Float64;
    s.max_mutability = mut;
    s.visibility = vis;
    s.default_literal = def;
    s.has_float_bounds = true;
    s.float_min = lo;
    s.float_max = hi;
    s.float_min_exclusive = min_exclusive;
    s.float_allow_zero = allow_zero;
    s.unset_vs_explicit_zero_distinct = zero_distinct;
    return s;
}

PassParamSchema make_byte_param(std::string_view key,
                                MutabilityGranularity mut,
                                ParamVisibility vis,
                                std::string_view def,
                                std::uint64_t lo,
                                std::uint64_t hi,
                                bool zero_distinct = true) {
    PassParamSchema s{};
    s.canonical_key = key;
    s.type = ParamType::ByteSize;
    s.max_mutability = mut;
    s.visibility = vis;
    s.default_literal = def;
    s.has_byte_bounds = true;
    s.byte_min = lo;
    s.byte_max = hi;
    s.unset_vs_explicit_zero_distinct = zero_distinct;
    return s;
}

PassParamSchema make_auto_or_int_param(std::string_view key,
                                       MutabilityGranularity mut,
                                       ParamVisibility vis,
                                       std::string_view def,
                                       std::int64_t lo,
                                       std::int64_t hi,
                                       bool allow_auto,
                                       bool allow_off) {
    PassParamSchema s{};
    s.canonical_key = key;
    s.type = ParamType::AutoOrInt;
    s.max_mutability = mut;
    s.visibility = vis;
    s.default_literal = def;
    s.has_int_bounds = true;
    s.int_min = lo;
    s.int_max = hi;
    s.allow_auto_keyword = allow_auto;
    s.allow_off_keyword = allow_off;
    s.unset_vs_explicit_zero_distinct = true;
    return s;
}

PassParamSchema make_list_param(std::string_view key,
                                ParamType list_type,
                                MutabilityGranularity mut,
                                ParamVisibility vis,
                                std::string_view def,
                                bool allow_empty = false) {
    PassParamSchema s{};
    s.canonical_key = key;
    s.type = list_type;
    s.max_mutability = mut;
    s.visibility = vis;
    s.default_literal = def;
    s.allow_empty_list = allow_empty;
    return s;
}

bool parse_strict_i64(std::string_view text, std::int64_t & out_val) noexcept {
    if (text.empty()) {
        return false;
    }
    std::size_t idx = 0u;
    bool neg = false;
    if (text[0] == '-') {
        neg = true;
        idx = 1u;
    }
    if (idx >= text.size()) {
        return false;
    }
    if (text[idx] == '0' && idx + 1u < text.size()) {
        return false;
    }
    std::uint64_t acc = 0ULL;
    const std::uint64_t limit = neg
        ? (static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) + 1ULL)
        : static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    bool prev_underscore = false;
    for (std::size_t i = idx; i < text.size(); ++i) {
        const char c = text[i];
        if (c == '_') {
            if (i == idx || i + 1u == text.size() || prev_underscore) {
                return false;
            }
            prev_underscore = true;
            continue;
        }
        prev_underscore = false;
        if (c < '0' || c > '9') {
            return false;
        }
        const std::uint64_t d = static_cast<std::uint64_t>(c - '0');
        if (acc > (limit - d) / 10ULL) {
            return false;
        }
        acc = acc * 10ULL + d;
    }
    if (neg) {
        if (acc == static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) + 1ULL) {
            out_val = std::numeric_limits<std::int64_t>::min();
        } else {
            out_val = -static_cast<std::int64_t>(acc);
        }
    } else {
        out_val = static_cast<std::int64_t>(acc);
    }
    return true;
}

bool parse_strict_f64(std::string_view text, double & out_val) {
    if (text.empty()) {
        return false;
    }
    std::string cleaned;
    cleaned.reserve(text.size());
    std::size_t idx = 0u;
    if (text[0] == '-') {
        cleaned.push_back('-');
        idx = 1u;
    }
    if (idx >= text.size()) {
        return false;
    }
    const std::size_t dot = text.find('.', idx);
    const std::string_view int_part = (dot == std::string_view::npos) ? text.substr(idx) : text.substr(idx, dot - idx);
    if (int_part.empty()) {
        return false;
    }
    if (int_part[0] == '0' && int_part.size() > 1u) {
        return false;
    }
    bool prev_u = false;
    for (std::size_t i = 0u; i < int_part.size(); ++i) {
        const char c = int_part[i];
        if (c == '_') {
            if (i == 0u || i + 1u == int_part.size() || prev_u) {
                return false;
            }
            prev_u = true;
            continue;
        }
        prev_u = false;
        if (c < '0' || c > '9') {
            return false;
        }
        cleaned.push_back(c);
    }
    if (dot != std::string_view::npos) {
        const std::string_view frac = text.substr(dot + 1u);
        if (frac.empty()) {
            return false;
        }
        cleaned.push_back('.');
        prev_u = false;
        for (std::size_t i = 0u; i < frac.size(); ++i) {
            const char c = frac[i];
            if (c == '_') {
                if (i == 0u || i + 1u == frac.size() || prev_u) {
                    return false;
                }
                prev_u = true;
                continue;
            }
            prev_u = false;
            if (c < '0' || c > '9') {
                return false;
            }
            cleaned.push_back(c);
        }
    }
    std::istringstream iss(cleaned);
    iss.imbue(std::locale::classic());
    double v = 0.0;
    char extra = '\0';
    if (!(iss >> v) || (iss >> extra) || !std::isfinite(v)) {
        return false;
    }
    out_val = v;
    return true;
}

} // namespace

const char * pass_id_name(PassId id) noexcept {
    switch (id) {
        case PassId::MetaAuto:             return "meta.auto";
        case PassId::MetaExact:            return "meta.exact";
        case PassId::MetaBalanced:         return "meta.balanced";
        case PassId::MetaThroughput:       return "meta.throughput";
        case PassId::GuardDesktopVram:     return "guard.desktop_vram";
        case PassId::GuardHwCompat:        return "guard.hw_compat";
        case PassId::GuardDevicePlacement: return "guard.device_placement";
        case PassId::CapJointSolver:       return "cap.joint_solver";
        case PassId::MoePagedPool:         return "moe.paged_pool";
        case PassId::MoeVramPolicy:        return "moe.vram_policy";
        case PassId::MoeColdCpu:           return "moe.cold_cpu";
        case PassId::MoeAsyncPipeline:     return "moe.async_pipeline";
        case PassId::IoStorageEngine:      return "io.storage_engine";
        case PassId::KvTieredM3:           return "kv.tiered_m3";
        case PassId::KvWarmCache:          return "kv.warm_cache";
        case PassId::KvDiskSpill:          return "kv.disk_spill";
        case PassId::KvStreamingQsa:       return "kv.streaming_qsa";
        case PassId::KvElasticTail:        return "kv.elastic_tail";
        case PassId::SpecAutoSelect:       return "spec.auto_select";
        case PassId::SpecRuntimeControl:   return "spec.runtime_control";
        case PassId::SchedSlotBatching:    return "sched.slot_batching";
        case PassId::BackendKernelTuning:  return "backend.kernel_tuning";
        case PassId::Count:                break;
    }
    return "unknown";
}

std::optional<PassId> parse_pass_id(std::string_view canonical_name) noexcept {
    for (std::uint8_t i = 0u; i < static_cast<std::uint8_t>(PassId::Count); ++i) {
        const auto id = static_cast<PassId>(i);
        if (canonical_name == pass_id_name(id)) {
            return id;
        }
    }
    return std::nullopt;
}

std::optional<PassId> parse_meta_pass_alias(std::string_view token) noexcept {
    if (token == "auto" || token == "meta.auto") {
        return PassId::MetaAuto;
    }
    if (token == "exact" || token == "meta.exact") {
        return PassId::MetaExact;
    }
    if (token == "balanced" || token == "meta.balanced") {
        return PassId::MetaBalanced;
    }
    if (token == "throughput" || token == "meta.throughput") {
        return PassId::MetaThroughput;
    }
    return std::nullopt;
}

const char * pass_class_name(PassClass cls) noexcept {
    switch (cls) {
        case PassClass::Foundation:          return "foundation";
        case PassClass::AbstractDimensional: return "abstract_dimensional";
        case PassClass::Specialized:         return "specialized";
    }
    return "unknown";
}

const char * pass_phase_name(PassPhase phase) noexcept {
    switch (phase) {
        case PassPhase::Phase0_Meta:        return "phase0_meta";
        case PassPhase::Phase1_Guard:       return "phase1_guard";
        case PassPhase::Phase2_Capacity:    return "phase2_capacity";
        case PassPhase::Phase3_SubStrategy: return "phase3_sub_strategy";
        case PassPhase::Phase4_Scheduling:  return "phase4_scheduling";
        case PassPhase::Phase5_Verify:      return "phase5_verify";
    }
    return "unknown";
}

const char * mutability_granularity_name(MutabilityGranularity g) noexcept {
    switch (g) {
        case MutabilityGranularity::G0_TokenStep:      return "G0_token_step";
        case MutabilityGranularity::G1_StepDualGraph:  return "G1_step_dual_graph";
        case MutabilityGranularity::G2_TurnBoundary:   return "G2_turn_boundary";
        case MutabilityGranularity::G3_SlotIdle:       return "G3_slot_idle";
        case MutabilityGranularity::G4_ContextReload:  return "G4_context_reload";
        case MutabilityGranularity::G5_ModelReload:    return "G5_model_reload";
        case MutabilityGranularity::G6_BuildImmutable: return "G6_build_immutable";
    }
    return "unknown";
}

const char * param_visibility_name(ParamVisibility v) noexcept {
    switch (v) {
        case ParamVisibility::Standard:   return "standard";
        case ParamVisibility::Advanced:   return "advanced";
        case ParamVisibility::Diagnostic: return "diagnostic";
    }
    return "unknown";
}

const char * param_type_name(ParamType t) noexcept {
    switch (t) {
        case ParamType::String:        return "String";
        case ParamType::Int64:         return "Int64";
        case ParamType::Float64:       return "Float64";
        case ParamType::Bool:          return "Bool";
        case ParamType::ByteSize:      return "ByteSize";
        case ParamType::TriMode:       return "TriMode";
        case ParamType::PathOrTriMode: return "PathOrTriMode";
        case ParamType::AutoOrInt:     return "AutoOrInt";
        case ParamType::StringList:    return "StringList";
        case ParamType::IntList:       return "IntList";
        case ParamType::FloatList:     return "FloatList";
    }
    return "unknown";
}

const char * legacy_compat_handling_name(LegacyCompatHandling h) noexcept {
    switch (h) {
        case LegacyCompatHandling::LosslessCanonical:            return "lossless_canonical";
        case LegacyCompatHandling::AliasGroupFailClosedConflict: return "alias_group_fail_closed_conflict";
        case LegacyCompatHandling::DeprecatedWarnIgnore:         return "deprecated_warn_ignore";
        case LegacyCompatHandling::InternalBridgeOnly:           return "internal_bridge_only";
        case LegacyCompatHandling::LegacyTokenSubset:            return "legacy_token_subset";
        case LegacyCompatHandling::RetiredFailClosed:            return "retired_fail_closed";
    }
    return "unknown";
}

const char * legacy_read_timing_name(LegacyReadTiming t) noexcept {
    switch (t) {
        case LegacyReadTiming::BuildTime:     return "build_time";
        case LegacyReadTiming::CliPreprocess: return "cli_preprocess";
        case LegacyReadTiming::ModelLoad:     return "model_load";
        case LegacyReadTiming::ContextInit:   return "context_init";
        case LegacyReadTiming::RuntimeStep:   return "runtime_step";
    }
    return "unknown";
}

bool guard_hw_compat_adreno_active(const ExecutionFacts & facts) noexcept {
    if (facts.topology.backend != BackendKind::Vulkan) {
        return false;
    }
    for (const auto & dev : facts.topology.devices) {
        if (dev.is_adreno) {
            return true;
        }
    }
    return false;
}

bool guard_hw_compat_metal_active(const ExecutionFacts & facts) noexcept {
    if (facts.topology.backend != BackendKind::Metal) {
        return false;
    }
    for (const auto & dev : facts.topology.devices) {
        if (dev.is_apple_silicon) {
            return true;
        }
    }
    return false;
}

bool guard_hw_compat_activation_predicate(const ExecutionFacts & facts) noexcept {
    // Hardware-specific specialized subrules only; universal KV alignment and
    // group_identity_check guards always execute unconditionally in Phase 1.
    return guard_hw_compat_adreno_active(facts) || guard_hw_compat_metal_active(facts);
}

bool kv_streaming_qsa_activation_predicate(const ExecutionFacts & facts) noexcept {
    return facts.model.attn_topology == AttnTopology::NativeSparseQsa &&
           facts.model.has_kv_rows_native &&
           (!facts.model.engine_facts_populated || facts.model.has_valid_qsa_indexer);
}

bool is_builtin_entry_pass(std::string_view entry_pass_name) noexcept {
    return entry_pass_name == "entry.auto" || entry_pass_name == "entry.manual";
}

const std::vector<PassDescriptor> & pass_registry() {
    static const std::vector<PassDescriptor> kRegistry = []() {
        std::vector<PassDescriptor> reg;
        reg.reserve(static_cast<std::size_t>(PassId::Count));

        // Phase 0 Meta-Passes (Class 1 Foundation)
        reg.push_back(PassDescriptor{
            PassId::MetaAuto, "meta.auto", PassClass::Foundation, PassPhase::Phase0_Meta,
            MutabilityGranularity::G4_ContextReload, true, false, nullptr, {}
        });
        reg.push_back(PassDescriptor{
            PassId::MetaExact, "meta.exact", PassClass::Foundation, PassPhase::Phase0_Meta,
            MutabilityGranularity::G4_ContextReload, true, false, nullptr, {}
        });
        reg.push_back(PassDescriptor{
            PassId::MetaBalanced, "meta.balanced", PassClass::Foundation, PassPhase::Phase0_Meta,
            MutabilityGranularity::G4_ContextReload, true, false, nullptr, {}
        });
        reg.push_back(PassDescriptor{
            PassId::MetaThroughput, "meta.throughput", PassClass::Foundation, PassPhase::Phase0_Meta,
            MutabilityGranularity::G4_ContextReload, true, false, nullptr, {}
        });

        // Phase 1 Guards (non-bypassable core)
        reg.push_back(PassDescriptor{
            PassId::GuardDesktopVram, "guard.desktop_vram", PassClass::Foundation, PassPhase::Phase1_Guard,
            MutabilityGranularity::G4_ContextReload, false, true, nullptr,
            {
                make_tri_param("guard", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard, "auto"),
                make_str_param("headroom_tier", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard,
                               "auto", {"auto", "low", "medium", "high"}),
                make_float_param("max_pct", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard,
                                 "0", 50.0, 99.5, false, true, true),
                make_byte_param("driver_reserve", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                                "0", 0ULL, static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()), true),
                make_byte_param("uma_reserve", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard,
                                "", 0ULL, static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()), true),
                make_bool_param("allow_headless_override", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                                "false"),
                make_bool_param("allow_uma_relax", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                                "false"),
            }
        });

        reg.push_back(PassDescriptor{
            PassId::GuardHwCompat, "guard.hw_compat", PassClass::Specialized, PassPhase::Phase1_Guard,
            MutabilityGranularity::G4_ContextReload, false, true, &guard_hw_compat_activation_predicate,
            {
                make_tri_param("uma_host_hs", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced, "off"),
                make_bool_param("group_identity_check", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced, "false"),
                make_int_param("adreno_max_ubatch", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                               "8", 0, 512, true),
                make_tri_param("metal_direct_shared", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced, "auto"),
            }
        });

        reg.push_back(PassDescriptor{
            PassId::GuardDevicePlacement, "guard.device_placement", PassClass::Foundation, PassPhase::Phase1_Guard,
            MutabilityGranularity::G5_ModelReload, false, true, nullptr,
            {
                make_str_param("backend", MutabilityGranularity::G6_BuildImmutable, ParamVisibility::Standard,
                               "auto", {"auto", "cpu", "hip", "vulkan", "cuda", "metal"}),
                make_list_param("device", ParamType::IntList, MutabilityGranularity::G5_ModelReload,
                                ParamVisibility::Standard, "auto", false),
                make_int_param("ngl", MutabilityGranularity::G5_ModelReload, ParamVisibility::Standard,
                               "-1", -1, 10000, false),
                make_list_param("tensor_split", ParamType::FloatList, MutabilityGranularity::G5_ModelReload,
                                ParamVisibility::Standard, "", false),
                make_tri_param("flash_attn", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard, "auto"),
                make_bool_param("ppr_experts", MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced,
                                "false", false, true),
            }
        });

        // Phase 2 Joint Capacity Solver (non-bypassable core)
        reg.push_back(PassDescriptor{
            PassId::CapJointSolver, "cap.joint_solver", PassClass::Foundation, PassPhase::Phase2_Capacity,
            MutabilityGranularity::G4_ContextReload, false, true, nullptr,
            {
                make_str_param("capacity_config", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                               "", {}, true, true),
                make_str_param("kv_offload_mode", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard,
                               "tier_a", {"auto", "off", "tier_a", "b1_hybrid", "b2_paged"}),
                make_bool_param("kv_auto_exact", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard, "false"),
                make_byte_param("kv_ram_budget", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard,
                                "", 0ULL, static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()), true),
                make_auto_or_int_param("kv_b1_cpu_layers", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                                       "auto", 0, 4096, true, false),
                make_byte_param("cs_budget", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard,
                                "", 0ULL, static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()), true),
                make_byte_param("hs_budget", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard,
                                "", 0ULL, static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()), true),
            },
            false, 1000u
        });

        // Phase 3 Sub-Strategies
        reg.push_back(PassDescriptor{
            PassId::MoePagedPool, "moe.paged_pool", PassClass::AbstractDimensional, PassPhase::Phase3_SubStrategy,
            MutabilityGranularity::G4_ContextReload, false, false, nullptr,
            {
                make_tri_param("slot_pool", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced, "off"),
                make_list_param("slot_class_weights", ParamType::FloatList, MutabilityGranularity::G4_ContextReload,
                                ParamVisibility::Advanced, "", false),
                make_str_param("resident_mode", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                               "auto", {"auto", "on", "off"}),
                make_int_param("paged_floor_pct", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                               "0", 0, 95, true),
                make_bool_param("resident_routes", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced, "true"),
                make_tri_param("adaptive_ubatch", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced, "on"),
                make_tri_param("hs_tiering", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced, "off"),
                make_bool_param("cs_pretouch", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced, "false"),
                make_bool_param("slot_rebalance", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced, "true"),
                make_str_param("multi_seq_place", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                               "off", {"off", "on", "auto"}),
            },
            true, 30u
        });

        reg.push_back(PassDescriptor{
            PassId::MoeVramPolicy, "moe.vram_policy", PassClass::AbstractDimensional, PassPhase::Phase3_SubStrategy,
            MutabilityGranularity::G0_TokenStep, false, false, nullptr,
            {
                make_str_param("policy", MutabilityGranularity::G0_TokenStep, ParamVisibility::Standard,
                               "lru", {"auto", "freq", "2q", "lru"}),
                make_bool_param("l1l2_antipingpong", MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced, "true"),
                make_int_param("evict_cooldown", MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced,
                               "4", 0, 100000, false),
                make_int_param("max_promo_per_layer", MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced,
                               "1", 0, 64, false),
                make_int_param("promo_grace", MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced,
                               "2", 0, 100000, false),
                make_int_param("promo_hysteresis", MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced,
                               "2", 0, 1024, false),
                make_bool_param("prefetch", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                                "false", true),
                make_str_param("hs_warmer", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                               "auto", {"off", "on", "auto", "sync"}),
                make_str_param("hotspot_profile", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                               "", {}, true, true),
                make_bool_param("hotspot_prefill_vram", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced, "true"),
                make_bool_param("prefill_protect_decode_hot", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced, "false"),
            },
            true, 40u
        });

        reg.push_back(PassDescriptor{
            PassId::MoeColdCpu, "moe.cold_cpu", PassClass::AbstractDimensional, PassPhase::Phase3_SubStrategy,
            MutabilityGranularity::G1_StepDualGraph, false, false, nullptr,
            {
                make_tri_param("mode", MutabilityGranularity::G1_StepDualGraph, ParamVisibility::Standard, "off"),
                make_int_param("threads", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                               "0", 0, 64, true),
                make_tri_param("spec_cold_cpu", MutabilityGranularity::G1_StepDualGraph, ParamVisibility::Advanced, "auto"),
                make_tri_param("hs_cost_route", MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced, "off"),
                make_str_param("nvme_async_path", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                               "auto", {"auto", "on", "off", "workers", "uring_async", "uring_legacy"}),
            },
            true, 50u
        });

        reg.push_back(PassDescriptor{
            PassId::MoeAsyncPipeline, "moe.async_pipeline", PassClass::AbstractDimensional, PassPhase::Phase3_SubStrategy,
            MutabilityGranularity::G1_StepDualGraph, false, false, nullptr,
            {
                make_tri_param("overlap", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard, "auto"),
                make_tri_param("h2d", MutabilityGranularity::G1_StepDualGraph, ParamVisibility::Advanced, "auto"),
                make_tri_param("dual_branch", MutabilityGranularity::G1_StepDualGraph, ParamVisibility::Advanced, "auto"),
                make_bool_param("pinned_sync", MutabilityGranularity::G6_BuildImmutable, ParamVisibility::Advanced, "false"),
                make_auto_or_int_param("pinned_hs_cap_mib", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                                       "auto", 0, static_cast<std::int64_t>(std::numeric_limits<std::uint64_t>::max() >> 20u), true, true),
                make_byte_param("vk_async_h2d_min_bytes", MutabilityGranularity::G2_TurnBoundary, ParamVisibility::Advanced,
                                "0", 0ULL, static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()), true),
                make_str_param("prefill_cs_retain", MutabilityGranularity::G2_TurnBoundary, ParamVisibility::Advanced,
                               "all", {"all", "skip", "last_token"}),
                make_bool_param("prefill_double_buffer", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced, "false"),
                make_bool_param("prefill_coalesce_read", MutabilityGranularity::G2_TurnBoundary, ParamVisibility::Advanced, "false"),
            },
            true, 60u
        });

        reg.push_back(PassDescriptor{
            PassId::IoStorageEngine, "io.storage_engine", PassClass::AbstractDimensional, PassPhase::Phase3_SubStrategy,
            MutabilityGranularity::G5_ModelReload, false, false, nullptr,
            {
                make_str_param("io_engine", MutabilityGranularity::G5_ModelReload, ParamVisibility::Standard,
                               "pread", {"pread", "io_uring", "auto"}),
                make_int_param("io_uring_qd", MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced,
                               "32", 1, 256, false),
                make_str_param("direct_io", MutabilityGranularity::G5_ModelReload, ParamVisibility::Standard,
                               "off", {"off", "on", "prefill", "auto"}),
                make_int_param("io_uring_direct_slots", MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced,
                               "0", 1, 32, true),
                make_tri_param("prefetch_direct", MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced, "off"),
                make_path_or_tri_param("aos_cache", MutabilityGranularity::G5_ModelReload, ParamVisibility::Standard, "auto", false),
                make_str_param("aos_verify", MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced,
                               "auto", {"off", "on", "auto", "full"}),
                make_path_or_tri_param("aos_cache_dir", MutabilityGranularity::G5_ModelReload, ParamVisibility::Standard, "", true),
                make_str_param("aos_pack_scope", MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced,
                               "all_moe", {"all_moe", "paged_only"}),
                make_byte_param("aos_pack_min_free_bytes", MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced,
                                "2GiB", 0ULL, 4ULL << 40, false),
                make_path_or_tri_param("nonexpert_pack", MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced, "", true),
                make_bool_param("nonexpert_pack_madv_seq", MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced, "false"),
                make_bool_param("expert_fadv_dontneed", MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced, "false"),
                make_bool_param("expert_fadv_random", MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced, "false"),
                make_int_param("io_threads", MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced,
                               "0", 0, 16, true),
                make_int_param("p0_io_threads", MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced,
                               "1", 1, 8, false),
                make_int_param("p0_coalesce_min", MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced,
                               "0", 0, 1024, false),
                make_int_param("p0_coalesce_us", MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced,
                               "0", 0, 1000000, false),
                make_int_param("p0_max_rounds", MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced,
                               "1", 1, 16, false),
                make_bool_param("p0_pause_p2", MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced, "false"),
                make_int_param("p0_tail_wait_us", MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced,
                               "0", 0, 1000000, false),
                make_bool_param("p2_cancel_roles", MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced, "false"),
                make_bool_param("p2_role_ready", MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced, "false"),
                make_bool_param("sched_d21", MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced, "false"),
            },
            true, 70u
        });

        reg.push_back(PassDescriptor{
            PassId::KvTieredM3, "kv.tiered_m3", PassClass::AbstractDimensional, PassPhase::Phase3_SubStrategy,
            MutabilityGranularity::G4_ContextReload, false, false, nullptr,
            {
                make_bool_param("sparse", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard, "false"),
                make_str_param("exec", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                               "auto", {"auto", "ext_rows", "scratch_gather"}),
                make_int_param("page_tokens", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                               "64", 16, 256, false),
                make_int_param("sink_pages", MutabilityGranularity::G2_TurnBoundary, ParamVisibility::Advanced,
                               "2", 0, 64, false),
                make_int_param("recent_pages", MutabilityGranularity::G2_TurnBoundary, ParamVisibility::Advanced,
                               "4", 1, 256, false),
                make_int_param("topk_pages", MutabilityGranularity::G1_StepDualGraph, ParamVisibility::Advanced,
                               "32", 1, 4096, false),
                make_int_param("bypass_tokens", MutabilityGranularity::G1_StepDualGraph, ParamVisibility::Advanced,
                               "0", 0, 262144, true),
                make_auto_or_int_param("hot_pages", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                                       "auto", 0, 16384, true, false),
                make_str_param("cold_dtype", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard,
                               "off", {"off", "q4_0", "q3_k", "q3_ppr", "q2_ppr"}),
                make_str_param("summary_dtype", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                               "f16", {"f16", "q8_0"}),
                make_bool_param("pinned_scratch", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced, "true"),
            }
        });

        reg.push_back(PassDescriptor{
            PassId::KvWarmCache, "kv.warm_cache", PassClass::AbstractDimensional, PassPhase::Phase3_SubStrategy,
            MutabilityGranularity::G4_ContextReload, false, false, nullptr,
            {
                make_auto_or_int_param("pages", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                                       "0", 0, 1024, true, true),
                make_bool_param("lag1", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced, "false"),
                make_str_param("dtype", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                               "auto", {"auto", "f16", "q8_0", "quant_ext"}),
            }
        });

        reg.push_back(PassDescriptor{
            PassId::KvDiskSpill, "kv.disk_spill", PassClass::AbstractDimensional, PassPhase::Phase3_SubStrategy,
            MutabilityGranularity::G4_ContextReload, false, false, nullptr,
            {
                make_str_param("dir", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard,
                               "", {}, true, true),
                make_byte_param("budget", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard,
                                "4GiB", 16ULL * kMiB, 4ULL * kTiB, false),
                make_int_param("coalesce_mib", MutabilityGranularity::G2_TurnBoundary, ParamVisibility::Advanced,
                               "64", 1, 4096, false),
                make_int_param("min_tokens", MutabilityGranularity::G2_TurnBoundary, ParamVisibility::Advanced,
                               "256", 1, 1048576, false),
                make_bool_param("flush_on_exit", MutabilityGranularity::G2_TurnBoundary, ParamVisibility::Advanced, "false"),
                make_tri_param("direct_io", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced, "off"),
            }
        });

        reg.push_back(PassDescriptor{
            PassId::KvStreamingQsa, "kv.streaming_qsa", PassClass::Specialized, PassPhase::Phase3_SubStrategy,
            MutabilityGranularity::G4_ContextReload, false, false, &kv_streaming_qsa_activation_predicate,
            {
                make_tri_param("mode", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard, "off"),
                make_float_param("cs_ratio", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                                 "0", 0.0, 1.0, true, false, true),
                make_auto_or_int_param("cs_tokens", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                                       "32768", 0, static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max()),
                                       true, false),
                make_str_param("granularity", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                               "low", {"low", "medium", "high"}),
            },
            true, 10u
        });

        reg.push_back(PassDescriptor{
            PassId::KvElasticTail, "kv.elastic_tail", PassClass::AbstractDimensional, PassPhase::Phase3_SubStrategy,
            MutabilityGranularity::G3_SlotIdle, false, false, nullptr,
            {
                make_tri_param("borrow", MutabilityGranularity::G3_SlotIdle, ParamVisibility::Standard, "off"),
                make_int_param("floor_pct", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                               "20", 5, 95, false),
                make_int_param("step_pct", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                               "5", 1, 50, false),
                make_int_param("headroom_pct", MutabilityGranularity::G2_TurnBoundary, ParamVisibility::Advanced,
                               "5", 0, 50, false),
                make_int_param("reclaim_hyst_pct", MutabilityGranularity::G2_TurnBoundary, ParamVisibility::Advanced,
                               "15", 1, 80, false),
                make_int_param("reclaim_hold_ms", MutabilityGranularity::G2_TurnBoundary, ParamVisibility::Advanced,
                               "30000", 0, 600000, false),
            },
            true, 80u
        });

        // Phase 4 Speculative & Serving Scheduling
        reg.push_back(PassDescriptor{
            PassId::SpecAutoSelect, "spec.auto_select", PassClass::AbstractDimensional, PassPhase::Phase4_Scheduling,
            MutabilityGranularity::G4_ContextReload, false, false, nullptr,
            {
                make_tri_param("mode", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard, "off"),
                make_str_param("strategy", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard,
                               "auto", {"auto", "chained_mtp", "draft-mtp", "ngram-mod", "external"}),
                make_str_param("internal_auto_draft", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                               "", {}, true, true, true),
            },
            true, 20u
        });

        reg.push_back(PassDescriptor{
            PassId::SpecRuntimeControl, "spec.runtime_control", PassClass::AbstractDimensional, PassPhase::Phase4_Scheduling,
            MutabilityGranularity::G0_TokenStep, false, false, nullptr,
            {
                make_tri_param("adaptive_d", MutabilityGranularity::G0_TokenStep, ParamVisibility::Standard, "auto"),
                make_tri_param("concurrency_gate", MutabilityGranularity::G0_TokenStep, ParamVisibility::Standard, "auto"),
                make_str_param("adaptive_policy", MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced,
                               "rel_acc", {"rel_acc", "legacy_bytes", "exposed_ratio"}),
                make_tri_param("sleep_mode", MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced, "auto"),
                make_int_param("adaptive_cap_d", MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced,
                               "0", 0, 15, true),
            },
            true, 90u
        });

        reg.push_back(PassDescriptor{
            PassId::SchedSlotBatching, "sched.slot_batching", PassClass::AbstractDimensional, PassPhase::Phase4_Scheduling,
            MutabilityGranularity::G0_TokenStep, false, false, nullptr,
            {
                make_tri_param("expert_aware", MutabilityGranularity::G0_TokenStep, ParamVisibility::Standard, "off"),
                make_auto_or_int_param("mixed_prefill_cap", MutabilityGranularity::G0_TokenStep, ParamVisibility::Standard,
                                       "auto", 0, 1048576, true, true),
                make_bool_param("mixed_prefill_cap_tighten_only", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard,
                                "false"),
                make_int_param("max_decode_batch", MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced,
                               "16", 1, 16, false),
                make_int_param("cluster_quantum", MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced,
                               "2", 1, 8, false),
                make_int_param("max_wait", MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced,
                               "3", 1, 16, false),
                make_int_param("max_prefill_wait", MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced,
                               "4", 1, 16, false),
            },
            true, 100u
        });

        // Phase 3 Specialized Backend Kernel Tuning (manual-only, G4 context-frozen; never auto-enumerated)
        reg.push_back(PassDescriptor{
            PassId::BackendKernelTuning, "backend.kernel_tuning", PassClass::Specialized, PassPhase::Phase3_SubStrategy,
            MutabilityGranularity::G4_ContextReload, false, false, nullptr,
            {
                make_str_param("hip_rdna3_mmvq_mode", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                               "auto", {"auto", "tuned", "standard"}),
                make_tri_param("vk_inkling2_fusion", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced, "auto"),
                make_tri_param("vk_mmid_small_batch", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced, "auto"),
            },
            false, 1000u
        });

        // Mark auto-enumerable candidate dimensions explicitly (keeping manual-only switches such as
        // moe.vram_policy.hs_warmer at auto_enumerable = false).
        for (auto & desc : reg) {
            for (auto & p : desc.params) {
                if ((desc.id == PassId::KvStreamingQsa &&
                     (p.canonical_key == "mode" || p.canonical_key == "cs_tokens" ||
                      p.canonical_key == "cs_ratio" || p.canonical_key == "granularity")) ||
                    (desc.id == PassId::SpecAutoSelect &&
                     (p.canonical_key == "mode" || p.canonical_key == "strategy")) ||
                    (desc.id == PassId::CapJointSolver &&
                     (p.canonical_key == "kv_offload_mode" || p.canonical_key == "hs_budget")) ||
                    (desc.id == PassId::MoePagedPool &&
                     (p.canonical_key == "slot_pool" || p.canonical_key == "hs_tiering")) ||
                    (desc.id == PassId::MoeColdCpu && p.canonical_key == "mode") ||
                    (desc.id == PassId::MoeAsyncPipeline &&
                     (p.canonical_key == "overlap" || p.canonical_key == "h2d" || p.canonical_key == "dual_branch"))) {
                    p.auto_enumerable = true;
                }
            }
        }

        return reg;
    }();
    return kRegistry;
}

const PassDescriptor * find_pass_descriptor(PassId id) noexcept {
    const auto idx = static_cast<std::size_t>(id);
    const auto & reg = pass_registry();
    if (idx < reg.size() && reg[idx].id == id) {
        return &reg[idx];
    }
    for (const auto & desc : reg) {
        if (desc.id == id) {
            return &desc;
        }
    }
    return nullptr;
}

const PassDescriptor * find_pass_descriptor(std::string_view canonical_name) noexcept {
    const auto id = parse_pass_id(canonical_name);
    if (!id.has_value()) {
        return nullptr;
    }
    return find_pass_descriptor(*id);
}

const PassParamSchema * find_pass_param_schema(PassId id, std::string_view param_key) noexcept {
    const PassDescriptor * desc = find_pass_descriptor(id);
    if (!desc) {
        return nullptr;
    }
    for (const auto & p : desc->params) {
        if (p.canonical_key == param_key) {
            return &p;
        }
    }
    return nullptr;
}

const std::vector<PassParamSchema> & match_section_schema() {
    static const std::vector<PassParamSchema> kSchema = {
        make_str_param("arch", MutabilityGranularity::G5_ModelReload, ParamVisibility::Standard, "", {}, false, false),
        make_str_param("backend", MutabilityGranularity::G6_BuildImmutable, ParamVisibility::Standard,
                       "", {"vulkan", "hip", "cuda", "metal", "cpu"}),
        make_str_param("topology", MutabilityGranularity::G6_BuildImmutable, ParamVisibility::Standard,
                       "", {"discrete_gpu", "strong_uma_gpu", "weak_igpu", "cpu_only"}),
        make_str_param("os", MutabilityGranularity::G6_BuildImmutable, ParamVisibility::Standard,
                       "", {"linux", "macos", "android", "windows", "other"}),
        make_str_param("env", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard,
                       "", {"type_a", "type_b", "type_c", "cpu_fallback", "cpu"}),
        make_int_param("layers", MutabilityGranularity::G5_ModelReload, ParamVisibility::Standard, "0", 1, 100000),
        make_int_param("experts", MutabilityGranularity::G5_ModelReload, ParamVisibility::Standard, "0", 1, 100000),
        make_int_param("topk", MutabilityGranularity::G5_ModelReload, ParamVisibility::Standard, "0", 1, 100000),
    };
    return kSchema;
}

const std::vector<PassParamSchema> & plan_section_schema() {
    static const std::vector<PassParamSchema> kSchema = {
        make_list_param("passes", ParamType::StringList, MutabilityGranularity::G4_ContextReload,
                        ParamVisibility::Standard, "", false),
        make_str_param("auto_opt", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard,
                       "on", {"on", "off"}),
        make_bool_param("strict_tuning", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard, "false"),
        make_bool_param("strict_exact", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard, "false"),
        make_bool_param("hot_switch_api", MutabilityGranularity::G5_ModelReload, ParamVisibility::Standard, "false"),
        make_str_param("entry_mode", MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard,
                       "auto", {"auto", "manual"}),
        make_str_param("entry_pass", MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced,
                       "", {}, false, false),
    };
    return kSchema;
}

const std::vector<PassParamSchema> & telemetry_section_schema() {
    static const std::vector<PassParamSchema> kSchema = {
        make_str_param("slot_pool_stats_out", MutabilityGranularity::G4_ContextReload, ParamVisibility::Diagnostic,
                       "", {}, true, true),
        make_str_param("hetero_trace_out", MutabilityGranularity::G4_ContextReload, ParamVisibility::Diagnostic,
                       "", {}, true, true),
        make_bool_param("hetero_trace_roctx", MutabilityGranularity::G5_ModelReload, ParamVisibility::Diagnostic, "false"),
        make_bool_param("stream_kv_profile", MutabilityGranularity::G0_TokenStep, ParamVisibility::Diagnostic, "false"),
        make_bool_param("hetero_stage_trace", MutabilityGranularity::G0_TokenStep, ParamVisibility::Diagnostic, "false"),
        make_bool_param("route_block_trace", MutabilityGranularity::G0_TokenStep, ParamVisibility::Diagnostic, "false"),
        make_bool_param("l2_device_timing", MutabilityGranularity::G0_TokenStep, ParamVisibility::Diagnostic, "false"),
    };
    return kSchema;
}

const PassParamSchema * find_section_param_schema(std::string_view table_name,
                                                  std::string_view key) noexcept {
    const auto search_vec = [key](const std::vector<PassParamSchema> & vec) -> const PassParamSchema * {
        for (const auto & p : vec) {
            if (p.canonical_key == key) {
                return &p;
            }
        }
        return nullptr;
    };
    if (table_name == "match") {
        return search_vec(match_section_schema());
    }
    if (table_name == "plan") {
        return search_vec(plan_section_schema());
    }
    if (table_name == "obs.telemetry") {
        return search_vec(telemetry_section_schema());
    }
    if (is_desktop_vram_device_table_name(table_name)) {
        const auto desc = find_pass_descriptor(PassId::GuardDesktopVram);
        if (desc) {
            return search_vec(desc->params);
        }
        return nullptr;
    }
    constexpr std::string_view kPassPrefix = "pass.";
    if (starts_with_sv(table_name, kPassPrefix)) {
        const auto desc = find_pass_descriptor(table_name.substr(kPassPrefix.size()));
        if (desc && !desc->is_meta_pass) {
            return search_vec(desc->params);
        }
    }
    return nullptr;
}

bool is_desktop_vram_device_table_name(std::string_view table_name,
                                       std::string * out_canonical_device_id) {
    auto trim_hws = [](std::string_view sv) noexcept -> std::string_view {
        while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) sv.remove_prefix(1u);
        while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t')) sv.remove_suffix(1u);
        return sv;
    };
    std::string_view s = trim_hws(table_name);
    // Match 4 dotted prefix segments: pass . guard . desktop_vram . device . <quoted_stable_id>
    constexpr const char * kSegs[4] = {"pass", "guard", "desktop_vram", "device"};
    for (const char * want : kSegs) {
        s = trim_hws(s);
        const std::size_t dot = s.find('.');
        if (dot == std::string_view::npos) {
            return false;
        }
        const std::string_view seg = trim_hws(s.substr(0u, dot));
        if (seg != want) {
            return false;
        }
        s = trim_hws(s.substr(dot + 1u));
    }
    if (s.size() < 3u) {
        return false;
    }

    std::string decoded_id;
    const char quote = s.front();
    if (quote == '"') {
        if (s.back() != '"') {
            return false;
        }
        const std::string_view body = s.substr(1u, s.size() - 2u);
        decoded_id.reserve(body.size());
        for (std::size_t i = 0u; i < body.size(); ++i) {
            const unsigned char c = static_cast<unsigned char>(body[i]);
            if (c < 0x20u || c == 0x7fu) {
                return false;
            }
            if (c == '\\') {
                if (i + 1u >= body.size()) {
                    return false;
                }
                const char esc = body[++i];
                switch (esc) {
                    case '"':  decoded_id.push_back('"'); break;
                    case '\\': decoded_id.push_back('\\'); break;
                    case 'b':  decoded_id.push_back('\b'); break;
                    case 'f':  decoded_id.push_back('\f'); break;
                    case 'n':  decoded_id.push_back('\n'); break;
                    case 'r':  decoded_id.push_back('\r'); break;
                    case 't':  decoded_id.push_back('\t'); break;
                    default:   return false;
                }
            } else if (c == '"') {
                return false;
            } else {
                decoded_id.push_back(static_cast<char>(c));
            }
        }
    } else if (quote == '\'') {
        if (s.back() != '\'') {
            return false;
        }
        const std::string_view body = s.substr(1u, s.size() - 2u);
        decoded_id.reserve(body.size());
        for (unsigned char c : body) {
            if (c < 0x20u || c == 0x7fu || c == '\'') {
                return false;
            }
            decoded_id.push_back(static_cast<char>(c));
        }
    } else {
        return false;
    }

    if (decoded_id.empty()) {
        return false;
    }
    for (unsigned char c : decoded_id) {
        if (c < 0x20u || c == 0x7fu || c == '"' || c == '\\') {
            return false;
        }
    }
    const std::string cid = canonicalize_stable_device_id(decoded_id);
    if (cid.empty()) {
        return false;
    }
    if (out_canonical_device_id) {
        *out_canonical_device_id = cid;
    }
    return true;
}

bool is_registered_table_name(std::string_view table_name) noexcept {
    if (table_name == "match" || table_name == "plan" || table_name == "obs.telemetry") {
        return true;
    }
    try {
        if (is_desktop_vram_device_table_name(table_name)) {
            return true;
        }
    } catch (...) {
        return false;
    }
    constexpr std::string_view kPassPrefix = "pass.";
    if (starts_with_sv(table_name, kPassPrefix)) {
        const auto desc = find_pass_descriptor(table_name.substr(kPassPrefix.size()));
        return desc != nullptr && !desc->is_meta_pass;
    }
    return false;
}

// Complete static LegacyAliasTable covering all 95 parse_option long keys + "-fa" +
// 7 profile-match-* keys + bridge keys ("ngl", "capacity-config"), all 97 active
// runtime_config.cpp environment variables, all 29 scattered core source environment
// variables, and all 3 engine-adapter environment variables.
const std::vector<LegacyAliasEntry> & legacy_alias_table() {
    static const std::vector<LegacyAliasEntry> kTable = {
        // --- [plan] & [match] ---
        {"auto-opt", "PPR_AUTO_OPT", kAllPublicEntrypoints, "",
         "on|off|1|0", "plan.auto_opt", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::CliPreprocess,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard},
        {"ppr-preset", "PPR_PRESET", kAllPublicEntrypoints, "",
         "exact|balanced|throughput (legacy rejects none; TOML [plan].passes allows none)", "plan.passes", ParamType::StringList, false,
         LegacyCompatHandling::LegacyTokenSubset, LegacyReadTiming::CliPreprocess,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard},

        {"profile-match-arch", "", kCfgCliTomlEntrypoints, "",
         "non-empty GGUF general.architecture string", "match.arch", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Standard},
        {"profile-match-backend", "", kCfgCliTomlEntrypoints, "",
         "cpu|hip|vulkan|cuda|metal|mtl", "match.backend", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G6_BuildImmutable, ParamVisibility::Standard},
        {"profile-match-env", "", kCfgCliTomlEntrypoints, "",
         "type_a|type_b|type_c|cpu_fallback (TOML additionally normalizes cpu -> cpu_fallback)", "match.env", ParamType::String, false,
         LegacyCompatHandling::LegacyTokenSubset, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard},
        {"profile-match-experts", "", kCfgCliTomlEntrypoints, "",
         "uint64 [1..100000]", "match.experts", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Standard},
        {"profile-match-layers", "", kCfgCliTomlEntrypoints, "",
         "uint64 [1..100000]", "match.layers", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Standard},
        {"profile-match-os", "", kCfgCliTomlEntrypoints, "",
         "linux|macos|android|windows|other", "match.os", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G6_BuildImmutable, ParamVisibility::Standard},
        {"profile-match-topk", "", kCfgCliTomlEntrypoints, "",
         "uint64 [1..100000]", "match.topk", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Standard},
        {"profile-match-topology", "", kCfgCliTomlEntrypoints, "",
         "discrete_gpu|strong_uma_gpu|cpu_only (TOML additionally accepts weak_igpu)", "match.topology", ParamType::String, false,
         LegacyCompatHandling::LegacyTokenSubset, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G6_BuildImmutable, ParamVisibility::Standard},

        // --- Phase 1: guard.desktop_vram ---
        {"desktop-vram-guard", "PPR_DESKTOP_VRAM_GUARD", kAllPublicEntrypoints, "",
         "auto|on|off|1|0", "pass.guard.desktop_vram.guard", ParamType::TriMode, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard},
        {"desktop-vram-headroom-tier", "PPR_DESKTOP_VRAM_HEADROOM_TIER", kAllPublicEntrypoints, "",
         "auto|low|medium|high", "pass.guard.desktop_vram.headroom_tier", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard},
        {"desktop-vram-max-pct", "PPR_DESKTOP_VRAM_MAX_PCT", kAllPublicEntrypoints, "",
         "0|off|auto|none or double [50.0..99.5]", "pass.guard.desktop_vram.max_pct", ParamType::Float64, true,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard},
        {"hetero-driver-reserve", "PPR_HETERO_DRIVER_RESERVE", kAllPublicEntrypoints, "",
         "uint64 bytes (0=auto)", "pass.guard.desktop_vram.driver_reserve", ParamType::ByteSize, true,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},

        // --- Phase 1: guard.hw_compat ---
        {"hetero-uma-host-hs", "PPR_HETERO_UMA_HOST_HS", kAllPublicEntrypoints, "",
         "0|1 (bool -> off/on)", "pass.guard.hw_compat.uma_host_hs", ParamType::TriMode, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"group-identity-check", "PPR_GROUP_IDENTITY_CHECK", kAllPublicEntrypoints, "",
         "0|1", "pass.guard.hw_compat.group_identity_check", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"", "PPR_ADRENO_MAX_UBATCH", kEnvTomlEntrypoints, "",
         "uint64 (0=disable clamp, 1..512, default 8)", "pass.guard.hw_compat.adreno_max_ubatch", ParamType::Int64, true,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"", "PPR_METAL_DIRECT_SHARED", kEnvTomlEntrypoints, "",
         "0|off|false disables, else auto/enabled", "pass.guard.hw_compat.metal_direct_shared", ParamType::TriMode, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},

        // --- Phase 1: guard.device_placement ---
        {"backend", "PPR_BACKEND", kAllPublicEntrypoints, "",
         "auto|cpu|hip|vulkan|cuda|metal|mtl", "pass.guard.device_placement.backend", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G6_BuildImmutable, ParamVisibility::Standard},
        {"device", "PPR_DEVICE", kAllPublicEntrypoints, "",
         "auto or comma-separated unique ints 0..63 (max 16)", "pass.guard.device_placement.device", ParamType::IntList, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Standard},
        {"ngl", "", kEntrypointCli | kEntrypointToml, "ngl",
         "int64 [-1..10000] (bridges to --n-gpu-layers)", "pass.guard.device_placement.ngl", ParamType::Int64, true,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Standard},
        {"tensor-split", "PPR_TENSOR_SPLIT", kAllPublicEntrypoints, "",
         "comma-separated positive floats [1e-6..1e6] (max 16)", "pass.guard.device_placement.tensor_split", ParamType::FloatList, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Standard},
        {"flash-attn", "PPR_FLASH_ATTN", kAllPublicEntrypoints, "flash_attn",
         "auto|on|off|1|0", "pass.guard.device_placement.flash_attn", ParamType::TriMode, false,
         LegacyCompatHandling::AliasGroupFailClosedConflict, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard},
        {"-fa", "", kEntrypointCli, "flash_attn",
         "auto|on|off|1|0 (short alias for --flash-attn)", "pass.guard.device_placement.flash_attn", ParamType::TriMode, false,
         LegacyCompatHandling::AliasGroupFailClosedConflict, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard},
        {"", "PPR_EXPERTS", kEnginePatchEnvEntrypoints, "",
         "1|true|on|yes enables on-demand MoE loading", "pass.guard.device_placement.ppr_experts", ParamType::Bool, false,
         LegacyCompatHandling::InternalBridgeOnly, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced},

        // --- Phase 2: cap.joint_solver ---
        {"capacity-config", "", kEntrypointCli | kEntrypointToml, "capacity_config",
         "file path (bridges to --config / startup_capacity)", "pass.cap.joint_solver.capacity_config", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::CliPreprocess,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"kv-offload-mode", "PPR_KV_OFFLOAD_MODE", kAllPublicEntrypoints, "",
         "auto|off|0|tier_a|a|b1_hybrid|b1|b2_paged|b2", "pass.cap.joint_solver.kv_offload_mode", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard},
        {"kv-auto-exact", "PPR_KV_AUTO_EXACT", kAllPublicEntrypoints, "",
         "0|1|on|off|true|false|yes|no", "pass.cap.joint_solver.kv_auto_exact", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard},
        {"kv-ram-budget", "PPR_KV_RAM_BUDGET", kAllPublicEntrypoints, "",
         "bytes or K/M/G/KiB/MiB/GiB/KB/MB/GB (0=explicit zero)", "pass.cap.joint_solver.kv_ram_budget", ParamType::ByteSize, true,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard},
        {"kv-b1-cpu-layers", "PPR_KV_B1_CPU_LAYERS", kAllPublicEntrypoints, "",
         "uint64 [0..4096] (unset=auto, 0=explicit zero)", "pass.cap.joint_solver.kv_b1_cpu_layers", ParamType::AutoOrInt, true,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"", "PPR_CS_BUDGET", kEnvTomlEntrypoints, "cs_budget",
         "uint64 bytes (0=explicit zero; conflicts fail closed with PPR_VRAM_CS_BUDGET)", "pass.cap.joint_solver.cs_budget", ParamType::ByteSize, true,
         LegacyCompatHandling::AliasGroupFailClosedConflict, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard},
        {"", "PPR_VRAM_CS_BUDGET", kEnvTomlEntrypoints, "cs_budget",
         "uint64 bytes (alias of PPR_CS_BUDGET; conflicts fail closed)", "pass.cap.joint_solver.cs_budget", ParamType::ByteSize, true,
         LegacyCompatHandling::AliasGroupFailClosedConflict, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard},
        {"", "PPR_HS_BUDGET", kEnvTomlEntrypoints, "hs_budget",
         "uint64 bytes (0=disable HS; conflicts fail closed with PPR_HOST_HS_BUDGET)", "pass.cap.joint_solver.hs_budget", ParamType::ByteSize, true,
         LegacyCompatHandling::AliasGroupFailClosedConflict, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard},
        {"", "PPR_HOST_HS_BUDGET", kEnvTomlEntrypoints, "hs_budget",
         "uint64 bytes (alias of PPR_HS_BUDGET; conflicts fail closed)", "pass.cap.joint_solver.hs_budget", ParamType::ByteSize, true,
         LegacyCompatHandling::AliasGroupFailClosedConflict, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard},

        // --- Phase 3: moe.paged_pool ---
        {"slot-pool", "PPR_SLOT_POOL", kAllPublicEntrypoints, "",
         "0|1 (legacy bool -> off/on)", "pass.moe.paged_pool.slot_pool", ParamType::TriMode, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"slot-class-weights", "PPR_SLOT_CLASS_WEIGHTS", kAllPublicEntrypoints, "",
         "comma-separated positive floats", "pass.moe.paged_pool.slot_class_weights", ParamType::FloatList, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"hetero-resident-mode", "PPR_HETERO_RESIDENT_MODE", kAllPublicEntrypoints, "",
         "auto|on|1|off|0", "pass.moe.paged_pool.resident_mode", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"hetero-resident-routes", "PPR_HETERO_RESIDENT_ROUTES", kAllPublicEntrypoints, "",
         "on|1|off|0", "pass.moe.paged_pool.resident_routes", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"hetero-adaptive-ubatch", "PPR_HETERO_ADAPTIVE_UBATCH", kAllPublicEntrypoints, "",
         "1|on|0|off", "pass.moe.paged_pool.adaptive_ubatch", ParamType::TriMode, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"hetero-hs-tiering", "PPR_HETERO_HS_TIERING", kAllPublicEntrypoints, "",
         "auto|on|1|true|off|0|false", "pass.moe.paged_pool.hs_tiering", ParamType::TriMode, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"cs-pretouch", "PPR_CS_PRETOUCH", kAllPublicEntrypoints, "",
         "0|1", "pass.moe.paged_pool.cs_pretouch", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"", "PPR_HETERO_SLOT_REBALANCE", kEnvTomlEntrypoints, "",
         "0|off|false disables, default enabled", "pass.moe.paged_pool.slot_rebalance", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"", "PPR_HETERO_MULTI_SEQ_PLACE", kEnvTomlEntrypoints, "",
         "0|1|on|off|true|false", "pass.moe.paged_pool.multi_seq_place", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},

        // --- Phase 3: moe.vram_policy ---
        {"hetero-vram-policy", "PPR_HETERO_VRAM_POLICY", kAllPublicEntrypoints, "",
         "auto|freq|2q|lru", "pass.moe.vram_policy.policy", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Standard},
        {"l1l2-antipingpong", "PPR_L1L2_ANTIPINGPONG", kAllPublicEntrypoints, "",
         "0|1|on|off|true|false|yes|no", "pass.moe.vram_policy.l1l2_antipingpong", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced},
        {"hetero-evict-cooldown", "PPR_HETERO_EVICT_COOLDOWN", kAllPublicEntrypoints, "",
         "uint64 [0..100000]", "pass.moe.vram_policy.evict_cooldown", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced},
        {"hetero-max-promo-per-layer", "PPR_HETERO_MAX_PROMO_PER_LAYER", kAllPublicEntrypoints, "",
         "uint64 [0..64]", "pass.moe.vram_policy.max_promo_per_layer", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced},
        {"hetero-promo-grace", "PPR_HETERO_PROMO_GRACE", kAllPublicEntrypoints, "",
         "uint64 [0..100000]", "pass.moe.vram_policy.promo_grace", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced},
        {"hetero-promo-hysteresis", "PPR_HETERO_PROMO_HYSTERESIS", kAllPublicEntrypoints, "",
         "uint64 [0..1024]", "pass.moe.vram_policy.promo_hysteresis", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced},
        {"hetero-prefill-protect-decode-hot", "PPR_HETERO_PREFILL_PROTECT_DECODE_HOT", kAllPublicEntrypoints, "",
         "0|1|on|off|true|false", "pass.moe.vram_policy.prefill_protect_decode_hot", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"hetero-prefetch", "PPR_HETERO_PREFETCH", kAllPublicEntrypoints, "",
         "0|1|on|off|true|false (deprecated: warns and resolves false)", "pass.moe.vram_policy.prefetch", ParamType::Bool, false,
         LegacyCompatHandling::DeprecatedWarnIgnore, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"", "PPR_HS_WARMER", kEnvTomlEntrypoints, "",
         "off|0|false|auto|on|1|true|sync (4-state)", "pass.moe.vram_policy.hs_warmer", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"", "PPR_HOTSPOT_PROFILE", kEnvTomlEntrypoints, "",
         "filesystem path to hotspot profile binary", "pass.moe.vram_policy.hotspot_profile", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"", "PPR_HOTSPOT_PREFILL_VRAM", kEnvTomlEntrypoints, "",
         "0|off|OFF|false|no disables, default enabled", "pass.moe.vram_policy.hotspot_prefill_vram", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},

        // --- Phase 3: moe.cold_cpu ---
        {"hetero-cold-cpu", "PPR_HETERO_COLD_CPU", kAllPublicEntrypoints, "",
         "auto|on|1|true|off|0|false", "pass.moe.cold_cpu.mode", ParamType::TriMode, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G1_StepDualGraph, ParamVisibility::Standard},
        {"hetero-cold-threads", "PPR_HETERO_COLD_THREADS", kAllPublicEntrypoints, "",
         "uint64 [0..64] (0=auto)", "pass.moe.cold_cpu.threads", ParamType::Int64, true,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"", "PPR_SPEC_COLD_CPU", kEnvTomlEntrypoints, "",
         "0|1|on|off|true|false (default derived from cold_cpu_mode)", "pass.moe.cold_cpu.spec_cold_cpu", ParamType::TriMode, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G1_StepDualGraph, ParamVisibility::Advanced},
        {"", "PPR_COLD_HS_COST_ROUTE", kEnvTomlEntrypoints, "",
         "off|0|false|on|1|true|auto", "pass.moe.cold_cpu.hs_cost_route", ParamType::TriMode, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced},
        {"", "PPR_COLD_NVME_ASYNC_PATH", kEnvTomlEntrypoints, "",
         "auto|workers|uring_async|uring_legacy", "pass.moe.cold_cpu.nvme_async_path", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},

        // --- Phase 3: moe.async_pipeline ---
        {"async-overlap", "PPR_ASYNC_OVERLAP", kAllPublicEntrypoints, "",
         "auto|on|true|1|off|false|0", "pass.moe.async_pipeline.overlap", ParamType::TriMode, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard},
        {"async-h2d", "PPR_ASYNC_H2D", kAllPublicEntrypoints, "",
         "auto|on|true|1|off|false|0", "pass.moe.async_pipeline.h2d", ParamType::TriMode, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G1_StepDualGraph, ParamVisibility::Advanced},
        {"", "PPR_ASYNC_DUAL_BRANCH", kEnvTomlEntrypoints, "",
         "0|off|false|OFF disables, else auto/enabled", "pass.moe.async_pipeline.dual_branch", ParamType::TriMode, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G1_StepDualGraph, ParamVisibility::Advanced},
        {"pinned-sync", "PPR_HIP_PINNED_SYNC", kAllPublicEntrypoints, "pinned_sync",
         "0|1|on|off|true|false|yes|no (conflicts fail closed with PPR_CUDA_PINNED_SYNC)", "pass.moe.async_pipeline.pinned_sync", ParamType::Bool, false,
         LegacyCompatHandling::AliasGroupFailClosedConflict, LegacyReadTiming::CliPreprocess,
         MutabilityGranularity::G6_BuildImmutable, ParamVisibility::Advanced},
        {"", "PPR_CUDA_PINNED_SYNC", kEntrypointEnv, "pinned_sync",
         "0|1|on|off|true|false|yes|no (conflicts fail closed with PPR_HIP_PINNED_SYNC)", "pass.moe.async_pipeline.pinned_sync", ParamType::Bool, false,
         LegacyCompatHandling::AliasGroupFailClosedConflict, LegacyReadTiming::CliPreprocess,
         MutabilityGranularity::G6_BuildImmutable, ParamVisibility::Advanced},
        {"", "PPR_PINNED_HS_CAP_MIB", kEnvTomlEntrypoints, "",
         "auto|off|false|0|<uint64 MiB>", "pass.moe.async_pipeline.pinned_hs_cap_mib", ParamType::AutoOrInt, true,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"", "PPR_VK_ASYNC_H2D_MIN_BYTES", kEnvTomlEntrypoints, "",
         "uint64 bytes with optional k/m/g suffix", "pass.moe.async_pipeline.vk_async_h2d_min_bytes", ParamType::ByteSize, true,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G2_TurnBoundary, ParamVisibility::Advanced},
        {"prefill-cs-retain", "PPR_PREFILL_CS_RETAIN", kAllPublicEntrypoints, "",
         "all|skip|last_token", "pass.moe.async_pipeline.prefill_cs_retain", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G2_TurnBoundary, ParamVisibility::Advanced},
        {"prefill-double-buffer", "PPR_PREFILL_DOUBLE_BUFFER", kAllPublicEntrypoints, "",
         "0|1", "pass.moe.async_pipeline.prefill_double_buffer", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"prefill-coalesce-read", "PPR_PREFILL_COALESCE_READ", kAllPublicEntrypoints, "",
         "0|1", "pass.moe.async_pipeline.prefill_coalesce_read", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G2_TurnBoundary, ParamVisibility::Advanced},

        // --- Phase 3: io.storage_engine ---
        {"io-engine", "PPR_IO_ENGINE", kAllPublicEntrypoints, "",
         "pread|io_uring|auto", "pass.io.storage_engine.io_engine", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Standard},
        {"io-uring-qd", "PPR_IO_URING_QD", kAllPublicEntrypoints, "",
         "uint64 [1..256]", "pass.io.storage_engine.io_uring_qd", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced},
        {"direct-io", "PPR_DIRECT_IO", kAllPublicEntrypoints, "direct_io",
         "0|off|1|on|prefill|auto (conflicts fail closed with io-uring-direct)", "pass.io.storage_engine.direct_io", ParamType::String, false,
         LegacyCompatHandling::AliasGroupFailClosedConflict, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Standard},
        {"io-uring-direct", "PPR_IO_URING_DIRECT", kAllPublicEntrypoints, "direct_io",
         "0|off|1|on|prefill|auto (alias of direct-io; conflicts fail closed)", "pass.io.storage_engine.direct_io", ParamType::String, false,
         LegacyCompatHandling::AliasGroupFailClosedConflict, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Standard},
        {"io-uring-direct-slots", "PPR_IO_URING_DIRECT_SLOTS", kAllPublicEntrypoints, "",
         "uint64 [1..32] (unset=auto min(qd,8))", "pass.io.storage_engine.io_uring_direct_slots", ParamType::Int64, true,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced},
        {"prefetch-direct", "PPR_PREFETCH_DIRECT", kAllPublicEntrypoints, "",
         "0|1 (legacy bool -> off/on)", "pass.io.storage_engine.prefetch_direct", ParamType::TriMode, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced},
        {"aos-cache", "PPR_AOS_CACHE", kAllPublicEntrypoints, "",
         "auto|auto_pack|off|0|none|false|<filepath>", "pass.io.storage_engine.aos_cache", ParamType::PathOrTriMode, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Standard},
        {"aos-verify", "PPR_AOS_VERIFY", kAllPublicEntrypoints, "",
         "auto|0|off|false|full|strict|1|true", "pass.io.storage_engine.aos_verify", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced},
        {"aos-cache-dir", "PPR_AOS_CACHE_DIR", kAllPublicEntrypoints, "",
         "empty (platform default) or writable cache directory path", "pass.io.storage_engine.aos_cache_dir", ParamType::PathOrTriMode, true,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Standard},
        {"aos-pack-scope", "PPR_AOS_PACK_SCOPE", kAllPublicEntrypoints, "",
         "all_moe|paged_only", "pass.io.storage_engine.aos_pack_scope", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced},
        {"aos-pack-min-free-bytes", "PPR_AOS_PACK_MIN_FREE_BYTES", kAllPublicEntrypoints, "",
         "byte size margin (e.g. 2GiB; default 2GiB)", "pass.io.storage_engine.aos_pack_min_free_bytes", ParamType::ByteSize, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced},
        {"nonexpert-pack", "PPR_NONEXPERT_PACK", kAllPublicEntrypoints, "",
         "empty or filepath / tri-mode keyword", "pass.io.storage_engine.nonexpert_pack", ParamType::PathOrTriMode, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced},
        {"nonexpert-pack-madv-seq", "PPR_NONEXPERT_PACK_MADV_SEQ", kAllPublicEntrypoints, "",
         "0|1", "pass.io.storage_engine.nonexpert_pack_madv_seq", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced},
        {"expert-fadv-dontneed", "PPR_EXPERT_FADV_DONTNEED", kAllPublicEntrypoints, "",
         "0|1", "pass.io.storage_engine.expert_fadv_dontneed", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced},
        {"expert-fadv-random", "PPR_EXPERT_FADV_RANDOM", kAllPublicEntrypoints, "",
         "0|1", "pass.io.storage_engine.expert_fadv_random", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced},
        {"hetero-io-threads", "PPR_HETERO_IO_THREADS", kAllPublicEntrypoints, "",
         "uint64 [0..16] (0=auto)", "pass.io.storage_engine.io_threads", ParamType::Int64, true,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced},
        {"p0-io-threads", "PPR_P0_IO_THREADS", kAllPublicEntrypoints, "",
         "uint64 [1..8]", "pass.io.storage_engine.p0_io_threads", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Advanced},
        {"p0-coalesce-min", "PPR_P0_COALESCE_MIN", kAllPublicEntrypoints, "",
         "uint64 [0..1024]", "pass.io.storage_engine.p0_coalesce_min", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced},
        {"p0-coalesce-us", "PPR_P0_COALESCE_US", kAllPublicEntrypoints, "",
         "uint64 [0..1000000] microseconds", "pass.io.storage_engine.p0_coalesce_us", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced},
        {"p0-max-rounds", "PPR_P0_MAX_ROUNDS", kAllPublicEntrypoints, "",
         "uint64 [1..16]", "pass.io.storage_engine.p0_max_rounds", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced},
        {"p0-pause-p2", "PPR_P0_PAUSE_P2", kAllPublicEntrypoints, "",
         "0|1", "pass.io.storage_engine.p0_pause_p2", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced},
        {"p0-tail-wait-us", "PPR_P0_TAIL_WAIT_US", kAllPublicEntrypoints, "",
         "uint64 [0..1000000] microseconds", "pass.io.storage_engine.p0_tail_wait_us", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced},
        {"p2-cancel-roles", "PPR_P2_CANCEL_ROLES", kAllPublicEntrypoints, "",
         "0|1", "pass.io.storage_engine.p2_cancel_roles", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced},
        {"p2-role-ready", "PPR_P2_ROLE_READY", kAllPublicEntrypoints, "",
         "0|1", "pass.io.storage_engine.p2_role_ready", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced},
        {"sched-d21", "PPR_SCHED_D21", kAllPublicEntrypoints, "",
         "0|1", "pass.io.storage_engine.sched_d21", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced},

        // --- Phase 3: kv.tiered_m3 ---
        {"kv-b2-sparse", "PPR_KV_B2_SPARSE", kAllPublicEntrypoints, "",
         "0|1|on|off|true|false|yes|no", "pass.kv.tiered_m3.sparse", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard},
        {"kv-b2-exec", "PPR_KV_B2_EXEC", kAllPublicEntrypoints, "",
         "auto|ext_rows|ext-rows|scratch_gather|scratch-gather|gather", "pass.kv.tiered_m3.exec", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"kv-b2-page-tokens", "PPR_KV_B2_PAGE_TOKENS", kAllPublicEntrypoints, "",
         "16|32|64|128|256", "pass.kv.tiered_m3.page_tokens", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"kv-b2-sink-pages", "PPR_KV_B2_SINK_PAGES", kAllPublicEntrypoints, "",
         "uint32 [0..64]", "pass.kv.tiered_m3.sink_pages", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G2_TurnBoundary, ParamVisibility::Advanced},
        {"kv-b2-recent-pages", "PPR_KV_B2_RECENT_PAGES", kAllPublicEntrypoints, "",
         "uint32 [1..256]", "pass.kv.tiered_m3.recent_pages", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G2_TurnBoundary, ParamVisibility::Advanced},
        {"kv-b2-topk-pages", "PPR_KV_B2_TOPK_PAGES", kAllPublicEntrypoints, "",
         "uint32 [1..4096]", "pass.kv.tiered_m3.topk_pages", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G1_StepDualGraph, ParamVisibility::Advanced},
        {"kv-b2-bypass-tokens", "PPR_KV_B2_BYPASS_TOKENS", kAllPublicEntrypoints, "",
         "0 (auto) or [128..262144]", "pass.kv.tiered_m3.bypass_tokens", ParamType::Int64, true,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G1_StepDualGraph, ParamVisibility::Advanced},
        {"kv-b3-hot-pages", "PPR_KV_B3_HOT_PAGES", kAllPublicEntrypoints, "",
         "uint32 [0..16384] (0=auto)", "pass.kv.tiered_m3.hot_pages", ParamType::AutoOrInt, true,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"kv-b3-cold-dtype", "PPR_KV_B3_COLD_DTYPE", kAllPublicEntrypoints, "",
         "off|none|0|q4_0|q4|q3_k|q3_ppr|q3|q2_ppr|q2", "pass.kv.tiered_m3.cold_dtype", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard},
        {"kv-b3-summary-dtype", "PPR_KV_B3_SUMMARY_DTYPE", kAllPublicEntrypoints, "",
         "f16|fp16|q8_0|q8|int8", "pass.kv.tiered_m3.summary_dtype", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"", "PPR_KV_PINNED_SCRATCH", kEnvTomlEntrypoints | kEntrypointEnginePatch, "",
         "0|off disables, default enabled", "pass.kv.tiered_m3.pinned_scratch", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},

        // --- Phase 3: kv.warm_cache ---
        {"kv-b3-warm-pages", "PPR_KV_B3_WARM_PAGES", kAllPublicEntrypoints, "",
         "uint32 [0..1024] (0=off)", "pass.kv.warm_cache.pages", ParamType::AutoOrInt, true,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"kv-b3-warm-lag1", "PPR_KV_B3_WARM_LAG1", kAllPublicEntrypoints, "",
         "0|1|on|off|true|false|yes|no", "pass.kv.warm_cache.lag1", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"kv-b3-warm-dtype", "PPR_KV_B3_WARM_DTYPE", kAllPublicEntrypoints, "",
         "auto|f16|q8_0|quant_ext", "pass.kv.warm_cache.dtype", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},

        // --- Phase 3: kv.disk_spill ---
        {"kv-disk-dir", "PPR_KV_DISK_DIR", kAllPublicEntrypoints, "",
         "directory path", "pass.kv.disk_spill.dir", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard},
        {"kv-disk-budget", "PPR_KV_DISK_BUDGET", kAllPublicEntrypoints, "",
         "bytes or K/M/G/KiB/MiB/GiB/KB/MB/GB [16MiB..4TiB]", "pass.kv.disk_spill.budget", ParamType::ByteSize, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard},
        {"kv-disk-coalesce-mib", "PPR_KV_DISK_COALESCE_MIB", kAllPublicEntrypoints, "",
         "uint64 [1..4096] MiB", "pass.kv.disk_spill.coalesce_mib", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G2_TurnBoundary, ParamVisibility::Advanced},
        {"kv-disk-min-tokens", "PPR_KV_DISK_MIN_TOKENS", kAllPublicEntrypoints, "",
         "uint64 [1..1048576] tokens", "pass.kv.disk_spill.min_tokens", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G2_TurnBoundary, ParamVisibility::Advanced},
        {"kv-disk-flush-on-exit", "PPR_KV_DISK_FLUSH_ON_EXIT", kAllPublicEntrypoints, "",
         "0|1|on|off|true|false|yes|no", "pass.kv.disk_spill.flush_on_exit", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G2_TurnBoundary, ParamVisibility::Advanced},
        {"kv-spill-direct-io", "PPR_KV_SPILL_DIRECT_IO", kAllPublicEntrypoints, "",
         "0|1|on|off|true|false|yes|no|auto", "pass.kv.disk_spill.direct_io", ParamType::TriMode, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},

        // --- Phase 3: kv.streaming_qsa ---
        {"kv-streaming", "PPR_KV_STREAMING", kAllPublicEntrypoints, "",
         "0|1|on|off|true|false|yes|no|auto", "pass.kv.streaming_qsa.mode", ParamType::TriMode, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard},
        {"kv-streaming-cs-ratio", "PPR_KV_STREAMING_CS_RATIO", kAllPublicEntrypoints, "",
         "double (0.0, 1.0]", "pass.kv.streaming_qsa.cs_ratio", ParamType::Float64, true,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"kv-streaming-cs-tokens", "PPR_KV_STREAMING_CS_TOKENS", kAllPublicEntrypoints, "",
         "uint32 [0..UINT32_MAX] (0=defer to cs_ratio/auto)", "pass.kv.streaming_qsa.cs_tokens", ParamType::AutoOrInt, true,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"kv-streaming-granularity", "PPR_KV_STREAMING_GRANULARITY", kAllPublicEntrypoints, "",
         "low|medium|high|4|16|32", "pass.kv.streaming_qsa.granularity", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},

        // --- Phase 3: kv.elastic_tail ---
        {"kv-elastic-borrow", "PPR_KV_ELASTIC_BORROW", kAllPublicEntrypoints, "",
         "off|0|false|auto|on|1|true", "pass.kv.elastic_tail.borrow", ParamType::TriMode, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G3_SlotIdle, ParamVisibility::Standard},
        {"kv-elastic-floor-pct", "PPR_KV_ELASTIC_FLOOR_PCT", kAllPublicEntrypoints, "",
         "uint32 [5..95] percent", "pass.kv.elastic_tail.floor_pct", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"kv-elastic-step-pct", "PPR_KV_ELASTIC_STEP_PCT", kAllPublicEntrypoints, "",
         "uint32 [1..50] percent", "pass.kv.elastic_tail.step_pct", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},
        {"kv-elastic-headroom-pct", "PPR_KV_ELASTIC_HEADROOM_PCT", kAllPublicEntrypoints, "",
         "uint32 [0..50] percent", "pass.kv.elastic_tail.headroom_pct", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G2_TurnBoundary, ParamVisibility::Advanced},
        {"kv-elastic-reclaim-hyst-pct", "PPR_KV_ELASTIC_RECLAIM_HYST_PCT", kAllPublicEntrypoints, "",
         "uint32 [1..80] percent", "pass.kv.elastic_tail.reclaim_hyst_pct", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G2_TurnBoundary, ParamVisibility::Advanced},
        {"kv-elastic-reclaim-hold-ms", "PPR_KV_ELASTIC_RECLAIM_HOLD_MS", kAllPublicEntrypoints, "",
         "uint32 [0..600000] milliseconds", "pass.kv.elastic_tail.reclaim_hold_ms", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G2_TurnBoundary, ParamVisibility::Advanced},

        // --- Phase 4: spec.auto_select ---
        {"spec-auto", "PPR_SPEC_AUTO", kAllPublicEntrypoints, "",
         "auto|on|1|true|off|0|false", "pass.spec.auto_select.mode", ParamType::TriMode, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Standard},
        {"", "PPR_INTERNAL_AUTO_DRAFT", kEnginePatchEnvEntrypoints, "",
         "internal server->libllama auto draft bridge token", "pass.spec.auto_select.internal_auto_draft", ParamType::String, false,
         LegacyCompatHandling::InternalBridgeOnly, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Advanced},

        // --- Phase 4: spec.runtime_control ---
        {"spec-adaptive-d", "PPR_SPEC_ADAPTIVE_D", kAllPublicEntrypoints, "",
         "auto|on|1|true|off|0|false", "pass.spec.runtime_control.adaptive_d", ParamType::TriMode, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Standard},
        {"spec-concurrency-gate", "PPR_SPEC_CONCURRENCY_GATE", kAllPublicEntrypoints, "",
         "auto|on|1|true|off|0|false", "pass.spec.runtime_control.concurrency_gate", ParamType::TriMode, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::RuntimeStep,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Standard},
        {"", "PPR_SPEC_ADAPTIVE_POLICY", kEnvTomlEntrypoints, "",
         "rel_acc|legacy_bytes|legacy|bytes|exposed_ratio|exposed|ratio", "pass.spec.runtime_control.adaptive_policy", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced},
        {"", "PPR_SPEC_SLEEP_MODE", kEnvTomlEntrypoints, "",
         "auto|on|1|true|off|0|false", "pass.spec.runtime_control.sleep_mode", ParamType::TriMode, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced},
        {"", "PPR_SPEC_ADAPTIVE_CAP_D", kEnvTomlEntrypoints, "",
         "uint32 [0..15] (0=uncapped)", "pass.spec.runtime_control.adaptive_cap_d", ParamType::Int64, true,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::RuntimeStep,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced},

        // --- Phase 4: sched.slot_batching ---
        {"slot-sched-expert-aware", "PPR_SLOT_SCHED_EXPERT_AWARE", kAllPublicEntrypoints, "",
         "auto|on|1|true|off|0|false", "pass.sched.slot_batching.expert_aware", ParamType::TriMode, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::RuntimeStep,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Standard},
        {"mixed-batch-prefill-cap", "PPR_MIXED_PREFILL_CAP", kAllPublicEntrypoints, "mixed_prefill_cap",
         "auto|off|0|false|[1..1048576] (conflicts fail closed with PPR_MIXED_BATCH_PREFILL_CAP)", "pass.sched.slot_batching.mixed_prefill_cap", ParamType::AutoOrInt, true,
         LegacyCompatHandling::AliasGroupFailClosedConflict, LegacyReadTiming::RuntimeStep,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Standard},
        {"", "PPR_MIXED_BATCH_PREFILL_CAP", kEntrypointEnv, "mixed_prefill_cap",
         "auto|off|0|false|[1..1048576] (alias of PPR_MIXED_PREFILL_CAP; conflicts fail closed)", "pass.sched.slot_batching.mixed_prefill_cap", ParamType::AutoOrInt, true,
         LegacyCompatHandling::AliasGroupFailClosedConflict, LegacyReadTiming::RuntimeStep,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Standard},
        {"", "PPR_SLOT_SCHED_MAX_DECODE_BATCH", kEnvTomlEntrypoints, "",
         "uint32 [1..16] (default 16)", "pass.sched.slot_batching.max_decode_batch", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::RuntimeStep,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced},
        {"", "PPR_SLOT_SCHED_CLUSTER_QUANTUM", kEnvTomlEntrypoints, "",
         "uint32 [1..8] (default 2)", "pass.sched.slot_batching.cluster_quantum", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::RuntimeStep,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced},
        {"", "PPR_SLOT_SCHED_MAX_WAIT", kEnvTomlEntrypoints, "",
         "uint32 [1..16] (default 3)", "pass.sched.slot_batching.max_wait", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::RuntimeStep,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced},
        {"", "PPR_SLOT_SCHED_MAX_PREFILL_WAIT", kEnvTomlEntrypoints, "",
         "uint32 [1..16] (default 4)", "pass.sched.slot_batching.max_prefill_wait", ParamType::Int64, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::RuntimeStep,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Advanced},

        // --- [obs.telemetry] ---
        {"slot-pool-stats-out", "PPR_SLOT_POOL_STATS_OUT", kAllPublicEntrypoints, "",
         "output file path (truncates on write)", "obs.telemetry.slot_pool_stats_out", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Diagnostic},
        {"", "PPR_HETERO_TRACE_OUT", kEnvTomlEntrypoints, "",
         "output file path", "obs.telemetry.hetero_trace_out", ParamType::String, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G4_ContextReload, ParamVisibility::Diagnostic},
        {"", "PPR_HETERO_TRACE_ROCTX", kEnvTomlEntrypoints, "",
         "0|1|on|off|true|false (dlopen ROCtx)", "obs.telemetry.hetero_trace_roctx", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ModelLoad,
         MutabilityGranularity::G5_ModelReload, ParamVisibility::Diagnostic},
        {"stream-kv-profile", "PPR_STREAM_KV_PROFILE", kAllPublicEntrypoints, "",
         "0|1|on|off|true|false|yes|no", "obs.telemetry.stream_kv_profile", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Diagnostic},
        {"", "PPR_HETERO_STAGE_TRACE", kEnvTomlEntrypoints, "",
         "0|1|on|off|true|false", "obs.telemetry.hetero_stage_trace", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Diagnostic},
        {"", "PPR_ROUTE_BLOCK_TRACE", kEnvTomlEntrypoints, "",
         "0|1|on|off|true|false", "obs.telemetry.route_block_trace", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Diagnostic},
        {"", "PPR_L2_DEVICE_TIMING", kEnvTomlEntrypoints, "",
         "0|1|on|off|true|false", "obs.telemetry.l2_device_timing", ParamType::Bool, false,
         LegacyCompatHandling::LosslessCanonical, LegacyReadTiming::ContextInit,
         MutabilityGranularity::G0_TokenStep, ParamVisibility::Diagnostic},
    };
    return kTable;
}

const LegacyAliasEntry * find_legacy_alias_by_key(std::string_view key) noexcept {
    if (key.empty()) {
        return nullptr;
    }
    const std::string_view norm = strip_leading_dashes(key);
    for (const auto & e : legacy_alias_table()) {
        if (!e.legacy_key.empty() && e.legacy_key == norm) {
            return &e;
        }
    }
    return nullptr;
}

const LegacyAliasEntry * find_legacy_alias_by_env(std::string_view env_name) noexcept {
    if (env_name.empty()) {
        return nullptr;
    }
    for (const auto & e : legacy_alias_table()) {
        if (!e.legacy_env.empty() && e.legacy_env == env_name) {
            return &e;
        }
    }
    return nullptr;
}

std::vector<const LegacyAliasEntry *> find_legacy_aliases_by_target(std::string_view canonical_target) {
    std::vector<const LegacyAliasEntry *> out;
    for (const auto & e : legacy_alias_table()) {
        if (e.canonical_target == canonical_target) {
            out.push_back(&e);
        }
    }
    return out;
}

std::vector<const LegacyAliasEntry *> find_legacy_aliases_by_synonym_group(std::string_view group) {
    std::vector<const LegacyAliasEntry *> out;
    if (group.empty()) {
        return out;
    }
    for (const auto & e : legacy_alias_table()) {
        if (e.synonym_group == group) {
            out.push_back(&e);
        }
    }
    return out;
}

bool is_retired_legacy_key(std::string_view key) noexcept {
    const std::size_t eq = key.find('=');
    if (eq != std::string_view::npos) {
        key = key.substr(0u, eq);
    }
    std::string_view norm = strip_leading_dashes(key);
    if (norm.empty()) {
        return false;
    }
    auto match_retired = [](std::string_view candidate) noexcept -> bool {
        for (const auto k : kRetiredExactKeys) {
            if (candidate == k) {
                return true;
            }
        }
        for (const auto p : kRetiredPrefixKeys) {
            if (starts_with_sv(candidate, p)) {
                return true;
            }
        }
        return false;
    };
    if (match_retired(norm)) {
        return true;
    }
    if (starts_with_sv(norm, "ppr-")) {
        return match_retired(norm.substr(4u));
    }
    return false;
}

bool is_retired_legacy_env(std::string_view env_name) noexcept {
    if (env_name.empty()) {
        return false;
    }
    for (const auto e : kRetiredExactEnvs) {
        if (env_name == e) {
            return true;
        }
    }
    for (const auto p : kRetiredPrefixEnvs) {
        if (starts_with_sv(env_name, p)) {
            return true;
        }
    }
    return false;
}

bool parse_byte_size_strict(std::string_view text,
                            std::uint64_t & out_bytes,
                            std::string & out_error) {
    out_bytes = 0ULL;
    out_error.clear();
    if (text.empty()) {
        out_error = "empty byte size";
        return false;
    }
    // Reject leading/trailing whitespace or signs.
    if (text.front() == '+' || text.front() == '-' ||
        std::isspace(static_cast<unsigned char>(text.front())) ||
        std::isspace(static_cast<unsigned char>(text.back()))) {
        out_error = "invalid byte size format '" + std::string(text) + "'";
        return false;
    }

    // Split leading digits (with optional TOML underscores) from exact unit suffix.
    std::size_t split = 0u;
    while (split < text.size() &&
           ((text[split] >= '0' && text[split] <= '9') || text[split] == '_')) {
        ++split;
    }
    if (split == 0u) {
        out_error = "missing numeric magnitude in byte size '" + std::string(text) + "'";
        return false;
    }
    const std::string_view num_sv = text.substr(0u, split);
    const std::string_view unit_sv = text.substr(split);

    // Leading zero rule: "0" is valid, "01" / "0_1" is rejected.
    if (num_sv[0] == '0' && num_sv.size() > 1u) {
        out_error = "leading zero not allowed in byte size '" + std::string(text) + "'";
        return false;
    }

    std::uint64_t mag = 0ULL;
    bool prev_underscore = false;
    for (std::size_t i = 0u; i < num_sv.size(); ++i) {
        const char c = num_sv[i];
        if (c == '_') {
            if (i == 0u || i + 1u == num_sv.size() || prev_underscore) {
                out_error = "invalid underscore placement in byte size '" + std::string(text) + "'";
                return false;
            }
            prev_underscore = true;
            continue;
        }
        prev_underscore = false;
        const std::uint64_t d = static_cast<std::uint64_t>(c - '0');
        if (mag > (std::numeric_limits<std::uint64_t>::max() - d) / 10ULL) {
            out_error = "integer overflow in byte size '" + std::string(text) + "'";
            return false;
        }
        mag = mag * 10ULL + d;
    }

    std::uint64_t mult = 1ULL;
    if (unit_sv.empty() || unit_sv == "B") {
        mult = 1ULL;
    } else if (unit_sv == "KiB") {
        mult = 1ULL << 10u;
    } else if (unit_sv == "MiB") {
        mult = 1ULL << 20u;
    } else if (unit_sv == "GiB") {
        mult = 1ULL << 30u;
    } else if (unit_sv == "TiB") {
        mult = 1ULL << 40u;
    } else if (unit_sv == "KB") {
        mult = 1000ULL;
    } else if (unit_sv == "MB") {
        mult = 1000000ULL;
    } else if (unit_sv == "GB") {
        mult = 1000000000ULL;
    } else if (unit_sv == "TB") {
        mult = 1000000000000ULL;
    } else {
        out_error = "invalid byte unit '" + std::string(unit_sv) +
                    "' (expected B, KiB/MiB/GiB/TiB, or KB/MB/GB/TB)";
        return false;
    }

    if (mag > std::numeric_limits<std::uint64_t>::max() / mult) {
        out_error = "byte size overflow in '" + std::string(text) + "'";
        return false;
    }
    out_bytes = mag * mult;
    return true;
}

ParamValidationResult validate_param_value(const PassParamSchema & schema,
                                           std::string_view value_literal,
                                           bool is_strict_toml,
                                           bool is_basic_double_quote) {
    ParamValidationResult res{};
    res.normalized_literal = std::string(value_literal);

    auto fail = [&](std::string code, std::string msg) {
        res.ok = false;
        res.code = std::move(code);
        res.message = std::move(msg);
        return res;
    };

    switch (schema.type) {
        case ParamType::Bool: {
            if (value_literal == "true" || value_literal == "false") {
                if (schema.deprecated_warn_ignore && value_literal == "true") {
                    res.is_warning = true;
                    res.code = "deprecated_option";
                    res.message = "parameter '" + std::string(schema.canonical_key) +
                                  "' is deprecated and ignored";
                    res.normalized_literal = "false";
                }
                return res;
            }
            return fail("invalid_value_type",
                        "expected boolean true/false for '" + std::string(schema.canonical_key) + "'");
        }
        case ParamType::TriMode: {
            if (is_strict_toml && !is_basic_double_quote) {
                return fail("invalid_value_type",
                            "TriMode parameter '" + std::string(schema.canonical_key) +
                            "' must use a double-quoted basic string");
            }
            if (value_literal == "auto" || value_literal == "on" || value_literal == "off") {
                return res;
            }
            return fail("invalid_value_type",
                        "invalid TriMode value '" + std::string(value_literal) +
                        "' for '" + std::string(schema.canonical_key) + "' (expected \"auto\", \"on\", or \"off\")");
        }
        case ParamType::PathOrTriMode: {
            if (value_literal.find('\0') != std::string_view::npos) {
                return fail("invalid_value_type",
                            "path parameter '" + std::string(schema.canonical_key) +
                            "' must not contain embedded NUL characters");
            }
            if (value_literal.empty() && !schema.allow_empty_string) {
                return fail("invalid_value_type",
                            "empty value not allowed for '" + std::string(schema.canonical_key) + "'");
            }
            if (is_strict_toml && !is_basic_double_quote &&
                (value_literal == "auto" || value_literal == "on" || value_literal == "off")) {
                return fail("invalid_value_type",
                            "TriMode keyword '" + std::string(value_literal) +
                            "' for '" + std::string(schema.canonical_key) +
                            "' must use double quotes");
            }
            return res;
        }
        case ParamType::String: {
            if (schema.is_path_string && value_literal.find('\0') != std::string_view::npos) {
                return fail("invalid_value_type",
                            "path parameter '" + std::string(schema.canonical_key) +
                            "' must not contain embedded NUL characters");
            }
            if (value_literal.empty() && !schema.allow_empty_string) {
                return fail("invalid_value_type",
                            "empty string not allowed for '" + std::string(schema.canonical_key) + "'");
            }
            if (schema.canonical_key == "entry_pass") {
                if (is_strict_toml && !is_basic_double_quote) {
                    return fail("invalid_value_type",
                                "entry_pass must use a double-quoted basic string");
                }
                if (!is_registered_entry_pass(value_literal)) {
                    return fail("unknown_entry_pass",
                                "unrecognized entry_pass '" + std::string(value_literal) +
                                "' (built-in entry passes: \"entry.auto\", \"entry.manual\")");
                }
                return res;
            }
            if (!schema.allowed_enum_values.empty()) {
                if (is_strict_toml && !is_basic_double_quote) {
                    return fail("invalid_value_type",
                                "enum parameter '" + std::string(schema.canonical_key) +
                                "' must use a double-quoted basic string");
                }
                bool found = false;
                for (const auto allowed : schema.allowed_enum_values) {
                    if (value_literal == allowed) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    return fail("invalid_value_type",
                                "invalid enum value '" + std::string(value_literal) +
                                "' for '" + std::string(schema.canonical_key) + "'");
                }
            }
            return res;
        }
        case ParamType::Int64: {
            std::int64_t val = 0;
            if (!parse_strict_i64(value_literal, val)) {
                return fail("invalid_value_type",
                            "expected integer for '" + std::string(schema.canonical_key) + "'");
            }
            if (schema.has_int_bounds && (val < schema.int_min || val > schema.int_max)) {
                return fail("invalid_value_type",
                            "integer " + std::to_string(val) + " out of range [" +
                            std::to_string(schema.int_min) + ", " + std::to_string(schema.int_max) +
                            "] for '" + std::string(schema.canonical_key) + "'");
            }
            if (schema.canonical_key == "page_tokens") {
                if (val != 16 && val != 32 && val != 64 && val != 128 && val != 256) {
                    return fail("invalid_value_type",
                                "page_tokens must be one of 16, 32, 64, 128, 256");
                }
            }
            if (schema.canonical_key == "bypass_tokens") {
                if (val != 0 && (val < 128 || val > 262144)) {
                    return fail("invalid_value_type",
                                "bypass_tokens must be 0 or in [128, 262144]");
                }
            }
            if (schema.canonical_key == "paged_floor_pct") {
                if (val != 0 && (val < 20 || val > 95)) {
                    return fail("invalid_value_type",
                                "paged_floor_pct must be 0 or in [20, 95]");
                }
            }
            res.normalized_literal = std::to_string(val);
            return res;
        }
        case ParamType::Float64: {
            double val = 0.0;
            if (!parse_strict_f64(value_literal, val)) {
                return fail("invalid_value_type",
                            "expected finite number for '" + std::string(schema.canonical_key) + "'");
            }
            if (schema.has_float_bounds) {
                const bool ok_zero = schema.float_allow_zero && (val == 0.0);
                const bool ok_lo = schema.float_min_exclusive ? (val > schema.float_min) : (val >= schema.float_min);
                const bool ok_hi = (val <= schema.float_max);
                if (!ok_zero && !(ok_lo && ok_hi)) {
                    return fail("invalid_value_type",
                                "float value out of allowed range for '" +
                                std::string(schema.canonical_key) + "'");
                }
            }
            // Strip numeric underscores so downstream std::stod/formatters never truncate at '_'.
            std::string cleaned;
            cleaned.reserve(value_literal.size());
            for (const char c : value_literal) {
                if (c != '_') {
                    cleaned.push_back(c);
                }
            }
            res.normalized_literal = std::move(cleaned);
            return res;
        }
        case ParamType::ByteSize: {
            std::uint64_t bytes = 0ULL;
            std::string err;
            if (!parse_byte_size_strict(value_literal, bytes, err)) {
                return fail("invalid_byte_unit", err);
            }
            if (bytes > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
                return fail("invalid_byte_unit",
                            "byte size exceeds signed 64-bit representation for '" +
                            std::string(schema.canonical_key) + "'");
            }
            if (schema.has_byte_bounds && (bytes < schema.byte_min || bytes > schema.byte_max)) {
                return fail("invalid_value_type",
                            "byte size " + std::to_string(bytes) + " out of range [" +
                            std::to_string(schema.byte_min) + ", " + std::to_string(schema.byte_max) +
                            "] for '" + std::string(schema.canonical_key) + "'");
            }
            res.normalized_literal = std::to_string(bytes);
            return res;
        }
        case ParamType::AutoOrInt: {
            if (schema.allow_auto_keyword && value_literal == "auto") {
                if (is_strict_toml && !is_basic_double_quote) {
                    return fail("invalid_value_type",
                                "keyword \"auto\" for '" + std::string(schema.canonical_key) +
                                "' must use double quotes");
                }
                return res;
            }
            if (schema.allow_off_keyword && value_literal == "off") {
                if (is_strict_toml && !is_basic_double_quote) {
                    return fail("invalid_value_type",
                                "keyword \"off\" for '" + std::string(schema.canonical_key) +
                                "' must use double quotes");
                }
                return res;
            }
            std::int64_t val = 0;
            if (!parse_strict_i64(value_literal, val)) {
                return fail("invalid_value_type",
                            "expected integer or allowed keyword for '" +
                            std::string(schema.canonical_key) + "'");
            }
            if (schema.has_int_bounds && (val < schema.int_min || val > schema.int_max)) {
                return fail("invalid_value_type",
                            "integer " + std::to_string(val) + " out of range [" +
                            std::to_string(schema.int_min) + ", " + std::to_string(schema.int_max) +
                            "] for '" + std::string(schema.canonical_key) + "'");
            }
            res.normalized_literal = std::to_string(val);
            return res;
        }
        case ParamType::StringList: {
            if (value_literal.empty() && !schema.allow_empty_list) {
                return fail("invalid_value_type",
                            "empty list not allowed for '" + std::string(schema.canonical_key) + "'");
            }
            return res;
        }
        case ParamType::IntList: {
            if (value_literal.empty()) {
                if (!schema.allow_empty_list) {
                    return fail("invalid_value_type",
                                "empty list not allowed for '" + std::string(schema.canonical_key) + "'");
                }
                return res;
            }
            if (schema.canonical_key == "device" && value_literal == "auto") {
                return res;
            }
            std::vector<std::int64_t> parsed_ints;
            std::size_t pos = 0u;
            while (pos <= value_literal.size()) {
                const std::size_t comma = value_literal.find(',', pos);
                std::string_view item = (comma == std::string_view::npos)
                    ? value_literal.substr(pos)
                    : value_literal.substr(pos, comma - pos);
                while (!item.empty() && (item.front() == ' ' || item.front() == '\t')) item.remove_prefix(1u);
                while (!item.empty() && (item.back() == ' ' || item.back() == '\t')) item.remove_suffix(1u);
                std::int64_t v = 0;
                if (!parse_strict_i64(item, v)) {
                    return fail("invalid_value_type",
                                "invalid integer element '" + std::string(item) + "' in '" +
                                std::string(schema.canonical_key) + "'");
                }
                parsed_ints.push_back(v);
                if (comma == std::string_view::npos) break;
                pos = comma + 1u;
            }
            if (schema.canonical_key == "device") {
                if (parsed_ints.size() > 16u) {
                    return fail("invalid_value_type", "too many devices in 'device' (max 16)");
                }
                for (std::size_t i = 0u; i < parsed_ints.size(); ++i) {
                    if (parsed_ints[i] < 0 || parsed_ints[i] > 63) {
                        return fail("invalid_value_type", "device indices must be in [0, 63]");
                    }
                    for (std::size_t j = 0u; j < i; ++j) {
                        if (parsed_ints[j] == parsed_ints[i]) {
                            return fail("invalid_value_type", "duplicate device index in 'device'");
                        }
                    }
                }
            }
            return res;
        }
        case ParamType::FloatList: {
            if (value_literal.empty()) {
                if (!schema.allow_empty_list) {
                    return fail("invalid_value_type",
                                "empty list not allowed for '" + std::string(schema.canonical_key) + "'");
                }
                return res;
            }
            std::size_t count = 0u;
            std::size_t pos = 0u;
            while (pos <= value_literal.size()) {
                const std::size_t comma = value_literal.find(',', pos);
                std::string_view item = (comma == std::string_view::npos)
                    ? value_literal.substr(pos)
                    : value_literal.substr(pos, comma - pos);
                while (!item.empty() && (item.front() == ' ' || item.front() == '\t')) item.remove_prefix(1u);
                while (!item.empty() && (item.back() == ' ' || item.back() == '\t')) item.remove_suffix(1u);
                double dv = 0.0;
                if (!parse_strict_f64(item, dv) || !std::isfinite(dv) || dv <= 0.0 || dv > 1e6) {
                    return fail("invalid_value_type",
                                "invalid positive float element '" + std::string(item) + "' in '" +
                                std::string(schema.canonical_key) + "'");
                }
                ++count;
                if (comma == std::string_view::npos) break;
                pos = comma + 1u;
            }
            if (schema.canonical_key == "tensor_split" && count > 16u) {
                return fail("invalid_value_type", "too many entries in 'tensor_split' (max 16)");
            }
            return res;
        }
    }
    return res;
}

} // namespace ppr
